# RAG 知识库问答 Demo

一个检索增强生成（RAG）示例：把一批中文 txt 资料切块、向量化后存进 Chroma，提问时先检索再交给对话模型回答，并附上引用来源。带一个 Streamlit 聊天界面，支持多轮对话、网页上传资料，以及资料里没有答案时的网页搜索。

嵌入、对话和重排序都走硅基流动，密钥放在 `RAG案例/.env` 的 `SILICONFLOW_API_KEY` 里。资料检索为空时，用百度千帆做网页搜索，密钥是同一个文件里的 `QIANFAN_ACCESS_TOKEN`。

---

## 一、它能做什么

- **网页上传资料**：左下角选 txt 文件，点「解析并入库」，立刻可以在右侧提问。
- **带来源的回答**：资料里有答案时按资料回答，并在末尾给出 `参考资料：xxx.txt`。
- **多轮追问**：最近几轮对话会先改写成一个独立问题，再拿去检索。例如先问「怎么清理厨房」，再问「油烟机呢」，检索用的是改写后的完整问题。
- **资料没有时再搜网页**：本地重排后没有任何相关片段，才调用千帆搜索；搜索也没有结果，才让模型用自身知识回答，且不标注来源。
- **多段历史对话**：左侧列表可新开、切换对话，记录存在 SQLite 里，关掉页面再打开还在。
- **浅色 / 暗色**：右上角 Streamlit 菜单里切换，样式在 `.streamlit/config.toml`。
- **索引自动重建**：切块长度、分隔符、嵌入模型、向量维度或距离度量一变，自动清空旧向量重新入库。

---

## 二、整体流程

```mermaid
flowchart LR
    subgraph 入库
        A[data/*.txt] --> B[RecursiveCharacterTextSplitter<br/>300 字 / 重叠 40]
        B --> C[Qwen3-Embedding-4B<br/>逐段向量化]
        C --> D[(Chroma<br/>cosine)]
        B --> E[(SQLite documents<br/>文件 MD5 / 段数)]
    end

    subgraph 问答
        Q[用户提问 + 最近对话] --> W[改写成独立问题]
        W --> V[Qwen3-Embedding-4B]
        V --> R1[向量检索 Top-10]
        D --> R1
        R1 --> R2[硅基流动 bge-reranker-v2-m3<br/>阈值 0.35 → 留 Top-3]
        R2 --> P{有相关片段?}
        P -- 有 --> P1[prompt_template] --> L[硅基流动 Qwen2.5-7B]
        P -- 无 --> S{千帆网页搜索}
        S -- 有结果 --> P3[web_prompt] --> L
        S -- 无结果 --> P2[direct_prompt] --> L
        L --> O[回答，资料命中时附参考资料]
    end
```

对应到代码：

| 环节 | 文件 | 关键函数 / 类 |
|---|---|---|
| 配置集中管理 | `config_data.py` | 模型名、prompt、切块参数、检索数量 |
| 切块 + 向量化 + 入库 | `knowledge.py` | `KnowledgeBaseService`、`sync_index()` |
| 检索 + 重排序 | `vector_stores.py` | `VectorStores.similarity_search()` / `rerank()` |
| 问答编排 | `rag.py` | `RagService.ask()`、`_rewrite()`、`_web_search()` |
| 网页界面 | `app_file_upload.py` | Streamlit 聊天页 + 上传 + 历史对话 |

---

## 三、技术栈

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
| 对话 | `Qwen/Qwen2.5-7B-Instruct` | 硅基流动，`temperature=0` | `https://api.siliconflow.cn/v1`，密钥读 `SILICONFLOW_API_KEY` |
| 重排序 | `BAAI/bge-reranker-v2-m3` | 硅基流动 `/v1/rerank` | 返回 0 到 1 的相关性分数，低于 0.35 的片段丢掉 |
| 网页搜索 | 千帆 `baidu_search_v2` | `https://qianfan.baidubce.com/v2/ai_search/web_search` | 只在本地检索为空时调用，密钥读 `QIANFAN_ACCESS_TOKEN` |

---

## 四、关键实现细节

### 1. 两层检索：先召回再精排

向量检索擅长快速缩小范围，但对语义相近的干扰项不够敏感。这里先取 10 段候选，再调用硅基流动重排序接口打分：

```python
candidates = self.similarity_search(query, config.retrieve_k)   # 10
return self.rerank(query, candidates, config.rerank_k)          # 3
```

重排后还会丢掉分数低于 `rerank_score_min = 0.35` 的片段。**这一步是「查不到就不硬答」的关键**——如果全被过滤掉，`ask()` 不会拿本地资料编答案，而是先尝试网页搜索。

### 2. 多轮对话先改写再检索

界面上的历史已经存在当前对话的 `messages` 里。提问时把当前这句话之前的记录传给 `ask(question, history)`。有历史时，`_rewrite()` 用 `rewrite_prompt` 把追问改成独立问题，再用改写结果去做向量检索和网页搜索。prompt 里还会带上最近 6 条消息（约 3 轮），没有历史时写成「无」。

### 3. 本地没有资料时才搜网页

搜索结果不写入 Chroma。千帆查询有长度限制，`_search_query()` 会把问题截到大约 72 个长度单位（一个汉字算 2）。搜到网页时走 `web_prompt`，回答依据标题和摘要，并引用网页标题。搜索为空，或没有配置 `QIANFAN_ACCESS_TOKEN`，则走 `direct_prompt`，由硅基流动对话模型直接回答。

改完 `rag.py` 或 `config_data.py` 后要重启 Streamlit。`@st.cache_resource` 会把 `RagService` 留在进程里，不重启的话界面仍在用旧链路。

### 4. 靠 prompt 标记区分「来自资料」还是「来自模型」

有资料、有网页、以及纯模型回答，都可能需要决定要不要附来源。做法是约定一个标记：

- 依据资料或网页回答时，prompt 要求**不写**「【模型回答】」，于是 `_own_answer()` 返回 `None`，资料命中时再附上来源；
- 模型决定不用这些材料时，prompt 要求**第一行只能写**「【模型回答】」，`_own_answer()` 剥掉标记后直接返回答案，跳过来源拼接。

### 5. 入库去重与幂等

- 每份文件先算内容 MD5，与 `documents` 表里记录比对，相同就返回 `[已存在]`，不重复切块。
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

## 五、目录结构

```
RAG案例/
├── config_data.py          # 所有可调参数集中在这里
├── knowledge.py            # 切块、向量化、写 Chroma、MD5 去重、索引同步
├── vector_stores.py        # 向量检索 + 硅基流动重排序
├── rag.py                  # 问答编排：改写、检索、网页搜索、直答
├── app_file_upload.py      # Streamlit 界面：气泡聊天 / 历史 / 上传
├── .streamlit/config.toml  # 浅色和暗色主题
├── data/                   # 知识库原文，18 个中文 txt（咖啡冲煮、尺码推荐、绿植养护…）
├── md5.text                # 单条 MD5 示例值
├── .gitignore              # 忽略 chroma_db / models / knowledge.db / .env
│
├── chroma_db/              # 向量库（本地生成，不入库）
├── models/                 # 以前本机重排序模型的缓存（现在不再读取）
├── .env                    # 硅基流动和千帆密钥，不入库
└── knowledge.db            # SQLite：资料登记 + 对话记录（本地生成，不入库）
```

---

## 六、怎么跑起来

### 1. 准备密钥

这个案例不再需要本机 Ollama。在 `RAG案例/.env` 写入：

```bash
SILICONFLOW_API_KEY=sk-你的密钥
QIANFAN_ACCESS_TOKEN=bce-v3/你的千帆密钥
```

`QIANFAN_ACCESS_TOKEN` 可以留空，这时本地检索为空会直接走模型自身知识，不再搜网页。

默认对话模型是 `Qwen/Qwen2.5-7B-Instruct`，要换模型改 `config_data.py` 里的 `chat_model_name`。重排序用硅基流动的 `BAAI/bge-reranker-v2-m3`，和对话、嵌入共用硅基流动密钥。

### 2. 装依赖

```bash
pip install streamlit langchain-core langchain-openai langchain-text-splitters chromadb
```

### 3. 两种启动方式

**命令行批量入库**（把 `data/` 下所有 txt 写进向量库，带进度动画）：

```bash
python knowledge.py
```

**启动网页**（可上传、可提问、有历史对话）：

```bash
streamlit run app_file_upload.py
```

`data/` 下已经有 18 份示例资料。**第一次打开网页时向量库还是空的**，需要先在左下角选文件、点「解析并入库」，或者先跑一次 `python knowledge.py` 批量入库。索引为空时提问不会报错，只是检索结果为空，接着尝试网页搜索或模型自身知识。

### 4. 单独调试检索

```bash
python vector_stores.py   # 内部写死了问题：我的体重180斤，尺码推荐？
```

会打印 Top-3 片段及其来源文件名，用来确认切块和重排是否正常。

---

## 七、可调参数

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
| `prompt_template` | 见源码 | 有本地资料时的提示词，含 `【模型回答】` 约定 |
| `direct_prompt` | 见源码 | 本地和网页都没有材料时的直答提示词 |
| `web_prompt` | 见源码 | 只有网页摘要时的提示词 |
| `rewrite_prompt` | 见源码 | 把带上下文的追问改写成独立问题 |

**调参直觉**：答案总被切断就加大 `chunk_size`；回答总在编造就提高 `rerank_score_min`；引用资料里混进无关内容就减小 `rerank_k`。

---

## 八、已知限制

- **网页搜索只在本地检索为空时触发**：资料里能搜到片段时，不会再去查实时网页。
- **千帆查询很短**：一个问题大约 72 个长度单位，超长会被截断。
- **只接受 UTF-8 的 txt**：非 UTF-8 编码会提示「不是 UTF-8 文本」，不会入库。
- **`max_split_char_number` 目前未被使用**：配置里保留了，但没有代码引用它。
- **知识库是演示语料**：`data/` 里是咖啡冲煮、尺码推荐、绿植养护这类生活问答，不是真实业务数据。

---

## 九、可以继续做的事

- 支持 PDF / Word：加一层解析，`upload_by_str` 不用改。
- 换对话模型：把 `config_data.py` 里的 `chat_model_name` 改成硅基流动控制台里已开通的模型名。
- 引用定位到段落：现在只给文件名，可以进一步返回片段偏移或页码。
- 加检索评测：准备一组问题-标准答案，比较不同 `retrieve_k` / `rerank_score_min` 的命中率。
