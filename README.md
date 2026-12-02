# RAG 知识库问答 Demo

这一版把资料从纯 txt 扩成 txt、PDF 和 DOCX。PDF 与 Word 先由 G 盘上的 MinerU 拆成按阅读顺序排列的内容块；图片、表格和公式再带上周围正文写成说明，然后和正文一起嵌入 Chroma。提问时仍先检索再回答。命中图片块时，把原图和文字一起交给视觉模型；没有图片时仍用对话模型。本地没有片段时，再走千帆网页搜索或模型自身知识。

嵌入、对话、视觉和重排序都走硅基流动，密钥放在 `RAG案例/.env` 的 `SILICONFLOW_API_KEY` 里。网页搜索的密钥是同一个文件里的 `QIANFAN_ACCESS_TOKEN`。MinerU 装在 `G:\MinerU`，不装进本案例的 Python 环境。

---

## 一、这一版做了什么

- **解析**：`parsers.py` 接收 txt、pdf、docx。txt 整篇成一块。pdf 和 docx 通过子进程调用 `mineru_export.py`，使用 MinerU basic 的 ONNX 模型，输出 Content List。ONNX 固定在 CPU 上跑，因为本机 RTX 2050 只有 4GB 显存。页眉页脚丢掉，表格转成 Markdown，图片落到 `data/assets/`。
- **上下文说明**：`modalities.py` 给图片、表格、公式写说明。取当前页及前后各一页的正文，最多 2000 字，写进块的 `text`。图片路径仍只记在图片块上，周围正文不带链接。
- **入库**：`knowledge.py` 先说明、再保存 `文件名.content_list.json`，再切块嵌入。正文按 300 字切开，表格、公式、图片整块保留。指纹按 content_list 的 JSON 计算。metadata 增加 `block_type`、`page_idx`、`img_path`。
- **回答**：`rag.py` 检索到仍存在的图片路径时，走 `Qwen3-VL-8B`；否则走 `DeepSeek-V3.2`。网页搜索和多轮改写也用这个对话模型。
- **资料**：`data/` 里除了原来的中文 txt，还有从 `RAG论文` 复制来的 11 份论文 PDF。旧向量没有说明和图片路径，这些 PDF 需要重新执行入库才会进入新链路。

还没有做知识图谱，也没有做视频转写。命中图片周围的正文时，不会自动把原图送给视觉模型。

---

## 二、它能做什么

- **网页上传资料**：左下角选 txt、pdf 或 docx，点「解析并入库」，然后在右侧提问。
- **带来源的回答**：资料里有答案时按资料回答，并在末尾给出 `参考资料：文件名`。
- **看图回答**：检索命中图片块，且图片文件还在时，视觉模型同时看到文字片段和原图。
- **多轮追问**：带「它」「呢」这类省略时，先补全成独立问题再检索。换话题的完整问题保持原句。
- **资料没有时再搜网页**：本地重排后没有任何相关片段，才调用千帆搜索；搜索也没有结果，才让模型用自身知识回答，且不标注来源。
- **多段历史对话**：左侧列表可新开、切换对话，记录存在 SQLite 里。
- **浅色 / 暗色**：右上角 Streamlit 菜单里切换，样式在 `.streamlit/config.toml`。
- **索引自动重建**：切块长度、分隔符、嵌入模型、向量维度或距离度量一变，自动清空旧向量重新入库。

---

## 三、数据流向

```mermaid
flowchart TD
    F["data 下的 txt / pdf / docx"] --> P{后缀}
    P -->|txt| T["parsers.parse_txt<br/>整篇一个 text 块"]
    P -->|pdf 或 docx| M["子进程 mineru_export.py<br/>MinerU basic"]
    M --> N["parsers._normalize_blocks<br/>text / table / equation / image"]
    T --> D["modalities.describe_blocks"]
    N --> D
    D --> C["附近正文：当前页 ± 1 页，最多 2000 字"]
    C --> VLM["图片：Qwen3-VL-8B<br/>表格和公式：DeepSeek-V3.2"]
    VLM --> JSON["文件名.content_list.json"]
    JSON --> SPLIT["knowledge.chunks_from_blocks<br/>正文 300 字重叠 40<br/>表格、公式、图片整块"]
    SPLIT --> EMB["Qwen3-Embedding-4B"]
    EMB --> CHROMA[("Chroma<br/>文字 + block_type / page_idx / img_path")]
    EMB --> DB[("SQLite documents<br/>content_list 的 MD5")]

    Q["问题 + 最近对话"] --> RW["rag._rewrite"]
    RW --> QEMB["问题向量"]
    QEMB --> TOP["向量召回 10 段"]
    CHROMA --> TOP
    TOP --> RERANK["bge-reranker 留下最多 3 段"]
    RERANK --> HAS{有片段?}
    HAS -->|没有| WEB{千帆有结果?}
    WEB -->|有| CHAT["DeepSeek-V3.2 按网页摘要回答"]
    WEB -->|没有| DIRECT["DeepSeek-V3.2 直接回答"]
    HAS -->|有| IMG{片段里有图片文件?}
    IMG -->|有| VISION["Qwen3-VL-8B 看文字和原图"]
    IMG -->|没有| TEXTANS["DeepSeek-V3.2 按文字片段回答"]
    VISION --> OUT["回答，并附参考资料文件名"]
    TEXTANS --> OUT
```

对应到代码：

| 环节 | 文件 | 关键函数 / 类 |
|---|---|---|
| 配置集中管理 | `config_data.py` | 模型、prompt、切块参数、检索数量 |
| MinerU 导出 | `mineru_export.py` | `parse`、`render`，只在 MinerU 的 Python 里运行 |
| 解析成内容块 | `parsers.py` | `parse_file`、`parse_with_mineru`、`embed_text` |
| 图片、表格、公式说明 | `modalities.py` | `describe_blocks`、`nearby_text` |
| 切块 + 向量化 + 入库 | `knowledge.py` | `upload_by_file`、`upload_blocks`、`sync_index` |
| 检索 + 重排序 | `vector_stores.py` | `similarity_search`、`rerank` |
| 问答编排 | `rag.py` | `ask`、`_image_paths`、`_ask_with_images` |
| 网页界面 | `app_file_upload.py` | 上传、历史对话、调用上面两个服务 |

---

## 四、技术栈

### 依赖组件

| 技术 | 本机版本 | 用途 |
|---|---|---|
| Python | 3.13 | 运行环境（Conda env `langgraph`） |
| Streamlit | 1.66 | 聊天式 Web 界面、文件上传、会话状态、浅色/暗色主题 |
| LangChain Core | 1.6 | `PromptTemplate`、`RunnableLambda`、LCEL 管道 |
| LangChain OpenAI | 1.1 | 用 OpenAI 兼容接口调用硅基流动的对话和嵌入模型 |
| LangChain Text Splitters | 1.1 | `RecursiveCharacterTextSplitter` 递归切块 |
| ChromaDB | 1.5 | 本地持久化向量库（HNSW + cosine） |
| 标准库 urllib | — | 调用硅基流动 `/v1/rerank` 和千帆网页搜索 |
| SQLite | 标准库 | 资料指纹表 + 对话记录（`knowledge.db`） |

> `streamlit` 需要较新版本（本机 1.66）：代码里用了 `width="stretch"`、`st.container(key=...)`、`st.columns(vertical_alignment=...)` 和 `st.html(..., unsafe_allow_javascript=True)` 这些较新的 API，老版本会直接报 `TypeError`。

### 用到的模型

| 角色 | 模型 | 运行方式 | 说明 |
|---|---|---|---|
| 嵌入 | `Qwen/Qwen3-Embedding-4B` | 硅基流动 `/v1/embeddings`，2560 维 | 查询侧加检索指令，文档按原文嵌入；换模型后必须重新入库 |
| 对话 | `deepseek-ai/DeepSeek-V3.2` | 硅基流动，`temperature=0`，上下文约 16 万 | 纯文本回答、多轮改写，以及表格、公式的说明 |
| 视觉 | `Qwen/Qwen3-VL-8B-Instruct` | 硅基流动，同一把密钥 | 给图片写说明；检索命中图片时看图回答 |
| 重排序 | `BAAI/bge-reranker-v2-m3` | 硅基流动 `/v1/rerank` | 返回 0 到 1 的相关性分数，低于 0.35 的片段丢掉 |
| 文档解析 | MinerU 4.2.3 basic / ONNX | `G:\MinerU`，Python 3.12 | 只解析 pdf 和 docx，不负责嵌入 |
| 网页搜索 | 千帆 `baidu_search_v2` | `https://qianfan.baidubce.com/v2/ai_search/web_search` | 只在本地检索为空时调用，密钥读 `QIANFAN_ACCESS_TOKEN` |

---

## 五、关键实现细节

### 1. 两层检索：先召回再精排

向量检索擅长快速缩小范围，但对语义相近的干扰项不够敏感。这里先取 10 段候选，再调用硅基流动重排序接口打分：

```python
candidates = self.similarity_search(query, config.retrieve_k)   # 10
return self.rerank(query, candidates, config.rerank_k)          # 3
```

重排后还会丢掉分数低于 `rerank_score_min = 0.35` 的片段。**这一步是「查不到就不硬答」的关键**——如果全被过滤掉，`ask()` 不会拿本地资料编答案，而是先尝试网页搜索。

### 2. 多轮对话先改写再检索

界面上的历史已经存在当前对话的 `messages` 里。提问时把当前这句话之前的记录传给 `ask(question, history)`。当前问题里有代词或省略（如「它」「呢」）时，`_rewrite()` 才把追问补全；已经完整或换了话题的句子保持原样，再拿去检索和网页搜索。改写结果如果只是上一句的重复，也退回当前问题。prompt 里还会带上最近 6 条消息（约 3 轮），没有历史时写成「无」。

### 3. 本地没有资料时才搜网页

搜索结果不写入 Chroma。千帆查询有长度限制，`_search_query()` 会把问题截到大约 72 个长度单位（一个汉字算 2）。搜到网页时走 `web_prompt`，回答依据标题和摘要，并引用网页标题。搜索为空，或没有配置 `QIANFAN_ACCESS_TOKEN`，则走 `direct_prompt`，由硅基流动对话模型直接回答。

改完 `rag.py` 或 `config_data.py` 后要重启 Streamlit。`@st.cache_resource` 会把 `RagService` 留在进程里，不重启的话界面仍在用旧链路。

### 4. 靠 prompt 标记区分「来自资料」还是「来自模型」

有资料、有网页、以及纯模型回答，都可能需要决定要不要附来源。做法是约定一个标记：

- 依据资料或网页回答时，prompt 要求**不写**「【模型回答】」，于是 `_own_answer()` 返回 `None`，资料命中时再附上来源；
- 模型决定不用这些材料时，prompt 要求**第一行只能写**「【模型回答】」，`_own_answer()` 剥掉标记后直接返回答案，跳过来源拼接。

### 5. 入库去重与幂等

- 每份文件把 content_list 序列化成 JSON 再算 MD5，与 `documents` 表里记录比对，相同就返回 `[已存在]`，不重复切块。说明一变，指纹也会变。
- 内容变了则先 `collection.delete(where={"source": filename})` 再写入，避免同一文件留下新旧两套片段。

### 6. 索引配置变更自动重建

`index_meta` 表存着当前的切块长度、重叠、分隔符、嵌入模型名、向量维度和距离度量。`sync_index()` 与当前配置比对，不一致就删 collection、清空登记表，再重新入库。**避免「老向量用旧模型生成、新向量用新模型生成」这种混在一起却查不出问题的情况。**

它的调用时机只有两处，都不是页面启动时：

- `python knowledge.py` 跑批量入库前；
- 网页里第一次点「解析并入库」，`get_knowledge_service()` 内部先调一次（`@st.cache_resource` 保证一个进程只跑一次）。

### 7. 会话状态与数据持久化

Streamlit 每次交互都会重跑整个脚本，所以：

- 对话列表放在 `st.session_state`，只在本次会话第一次进入时读库；
- 模型对象（`RagService`、`KnowledgeBaseService`）用 `@st.cache_resource` 缓存，整个进程只初始化一次；
- `rag` 采用函数内延迟导入，让页面先画出来，等第一次提问再加载模型。

对话表设计得很简单：`conversations` 一段对话一行，消息整体存成 JSON 文本；`chat_state` 只记当前选中的 id。这样切对话不需要改动任何消息行。

### 8. 聊天气泡和浅色 / 暗色

用户消息靠右、助手消息靠左。气泡背景画在 `[data-testid="stMarkdownContainer"]` 上，避免外层 flex 把框裁得比文字矮。颜色用 `light-dark()`，不用空的 `var(--primary-color)`。主题色、圆角和字体在 `.streamlit/config.toml` 的 `[theme.light]` / `[theme.dark]`，切换入口是页面右上角菜单。

### 9. 前端滚动控制

聊天页要的是「页面不滚、消息区自己滚、新消息自动贴底」。这靠注入一小段 JS 实现：定时器轮询，把消息容器 `scrollTop` 设为 `scrollHeight`；用户一旦向上滚轮就取消贴底标记，不再把视口强行拽回底部。

---

## 六、目录结构

```
RAG案例/
├── config_data.py          # 本案例的配置中心，密钥、模型、提示词、切块和检索参数都从这里读，其他文件不写死这些值。
├── parsers.py              # 把一个文件解析成按阅读顺序排列的 content_list，不做切块、不写向量、不调用视觉模型。
├── mineru_export.py        # MinerU 侧的导出脚本，只负责把 pdf 或 docx 变成 Content List JSON，不切块、不嵌入。
├── modalities.py           # 给 content_list 里的图片、表格、公式补一段可检索的文字说明，不切块，也不生成向量。
├── knowledge.py            # 知识库入库，把解析和说明之后的 content_list 切成片段、变成向量，写入 Chroma 和 SQLite。
├── vector_stores.py        # 向量检索与重排序，只读 Chroma，不解析文件，也不调用视觉模型。
├── rag.py                  # 问答编排，负责改写问题、检索、决定用哪个模型回答，以及在答案末尾附上文件名。
├── app_file_upload.py      # Streamlit 聊天页，只负责界面、上传和历史，解析与回答都调用别的模块。
├── boot.bat                # 双击后检查 Python、安装依赖并打开网页。
├── requirements.txt        # boot.bat 安装依赖时使用的版本。
├── .env.example            # 密钥模板，复制成 .env 后填写。
├── .streamlit/config.toml  # 浅色和暗色主题。
├── data/                   # 18 个中文 txt，以及 11 份 RAG 论文 PDF。
├── md5.text                # 单条 MD5 示例值。
├── .gitignore              # 忽略虚拟环境、向量库、密钥、解析图片和 content_list。
│
├── ../rag_chroma/          # 向量库。必须是纯英文路径，中文目录下 HNSW 索引会写坏。
├── .env                    # 硅基流动和千帆密钥，不入库。
└── knowledge.db            # SQLite：资料登记和对话记录，本地生成，不入库。
```

---

## 七、怎么跑起来

### 1. 准备密钥

这个案例不再需要本机 Ollama。在 `RAG案例/.env` 写入：

```bash
SILICONFLOW_API_KEY=sk-你的密钥
QIANFAN_ACCESS_TOKEN=bce-v3/你的千帆密钥
```

`QIANFAN_ACCESS_TOKEN` 可以留空，这时本地检索为空会直接走模型自身知识，不再搜网页。

默认对话模型是 `deepseek-ai/DeepSeek-V3.2`，要换模型改 `config_data.py` 里的 `chat_model_name`。重排序用硅基流动的 `BAAI/bge-reranker-v2-m3`，和对话、嵌入共用硅基流动密钥。

### 2. 装依赖

```bash
pip install -r requirements.txt
```

### 3. boot.bat

把整个 `RAG案例` 文件夹拷到另一台 Windows 电脑。那台电脑需要已安装 Python 3.11 或更高版本，并勾选 Add python.exe to PATH。`.env` 要一起拷走。已有向量库在上一级的 `rag_chroma`，想保留检索结果就把这个文件夹也拷走；若新位置的路径里有中文，向量库会自动改放到 `C:\rag_case_chroma`，需要把原来的 `rag_chroma` 内容放进去。

双击 `boot.bat`。第一次会在文件夹里创建 `.venv` 并按 `requirements.txt` 安装依赖，然后打开 http://localhost:8501。本机如果已经有 `E:\anaconda\envs\langgraph`，会直接用它，不再装一套。

MinerU 仍在 `G:\MinerU`。没有它时，已经入库的资料可以提问；新的 PDF 和 DOCX 解析会失败。

### 4. 命令行启动

**命令行批量入库**（把 `data/` 下的 txt、pdf、docx 写进向量库。PDF 会调用 MinerU，并请求硅基流动写说明和嵌入）：

```bash
python knowledge.py
```

**启动网页**（可上传、可提问、有历史对话）：

```bash
streamlit run app_file_upload.py
```

`data/` 里有 18 份中文 txt，以及 11 份 RAG 论文 PDF。**这一版改过解析和说明之后，旧向量对不上新的 content_list。** 需要重新跑 `python knowledge.py`，或在网页里把 PDF 再传一次。索引为空时提问不会报错，只是检索结果为空，接着尝试网页搜索或模型自身知识。

MinerU 依赖 `G:\MinerU\.venv` 和 `G:\MinerU\models`。换机器时改 `parsers.py` 里的 `MINERU_PYTHON`，或设置环境变量 `MINERU_PYTHON`。

### 5. 单独调试检索

```bash
python vector_stores.py   # 内部写死了问题：我的体重180斤，尺码推荐？
```

会打印 Top-3 片段及其来源文件名，用来确认切块和重排是否正常。

---

## 八、可调参数

全部集中在 `config_data.py`：

| 参数 | 当前值 | 作用 |
|---|---|---|
| `chunk_size` | 300 | 单段最大字符数 |
| `chunk_overlap` | 40 | 相邻段重叠字符数，防止答案被切断 |
| `separators` | 段落 → 换行 → 空格 → 句号问号叹号 | 递归切块的优先顺序 |
| `retrieve_k` | 10 | 向量检索召回的候选段数 |
| `rerank_k` | 3 | 重排后送给对话模型的段数 |
| `rerank_score_min` | 0.35 | 重排分数下限，低于此值视为不相关 |
| `chroma_space` | `cosine` | 向量距离度量 |
| `embedding_dimensions` | 2560 | 当前嵌入向量维度，变更会触发重建索引 |
| `vision_model_name` | `Qwen/Qwen3-VL-8B-Instruct` | 图片说明，以及命中图片时的回答 |
| `prompt_template` | 见源码 | 只有文字片段时的提示词，含 `【模型回答】` 约定 |
| `vision_prompt` | 见源码 | 同时有文字和图片时的提示词 |
| `direct_prompt` | 见源码 | 本地和网页都没有材料时的直答提示词 |
| `web_prompt` | 见源码 | 只有网页摘要时的提示词 |
| `rewrite_prompt` | 见源码 | 把带上下文的追问改写成独立问题 |

**调参直觉**：答案总被切断就加大 `chunk_size`；回答总在编造就提高 `rerank_score_min`；引用资料里混进无关内容就减小 `rerank_k`。

---

## 九、已知限制

- **网页搜索只在本地检索为空时触发**：资料里能搜到片段时，不会再去查实时网页。
- **千帆查询很短**：一个问题大约 72 个长度单位，超长会被截断。
- **txt 必须是 UTF-8**：非 UTF-8 编码会提示「不是 UTF-8 文本」，不会入库。pdf 和 docx 由 MinerU 解析。
- **图片路径不写进周围正文**：只有图片块的 metadata 带 `img_path`。上下文放在图片说明里。
- **扫描件取决于 MinerU basic**：没有文字层的页面要靠 OCR。这一版没有下载更大的 VLM 解析档位。
- **`max_split_char_number` 目前未被使用**：配置里保留了，但没有代码引用它。
- **还没有知识图谱和视频转写**。

---

## 十、可以继续做的事

- 建知识图谱：正文块和图片说明互相连接，从文字也能找回原图。
- 命中周围正文时，按 content_list 的顺序把相邻图片一并取出。
- 换对话或视觉模型：改 `config_data.py` 里的 `chat_model_name`、`vision_model_name`。
- 引用定位到页码：metadata 里已有 `page_idx`，回答末尾目前只写文件名。
- 加检索评测：准备一组问题-标准答案，比较不同 `retrieve_k` / `rerank_score_min` 的命中率。
