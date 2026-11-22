# RAG 知识库问答 Demo

一个本地跑起来的检索增强生成（RAG）示例：把一批中文 txt 资料切块、向量化后存进 Chroma，提问时先检索再交给本地大模型回答，并附上引用来源。带一个 Streamlit 聊天界面，支持多段历史对话和网页上传资料。

所有模型都在本机运行（Ollama + 本地重排序模型），不依赖任何云端 API Key。

---

## 一、它能做什么

- **网页上传资料**：左下角选 txt 文件，点「解析并入库」，立刻可以在右侧提问。
- **带来源的回答**：资料里有答案时按资料回答，并在末尾给出 `参考资料：xxx.txt`。
- **资料不足时改用模型自身知识**：检索不到相关内容时直接让模型回答，且不胡乱标注来源。
- **多段历史对话**：左侧列表可新开、切换对话，记录存在 SQLite 里，关掉页面再打开还在。
- **索引自动重建**：切块长度、分隔符、嵌入模型或距离度量一变，自动清空旧向量重新入库。

---

## 二、整体流程

```mermaid
flowchart LR
    subgraph 入库
        A[data/*.txt] --> B[RecursiveCharacterTextSplitter<br/>300 字 / 重叠 40]
        B --> C[qwen3-embedding:0.6b<br/>逐段向量化]
        C --> D[(Chroma<br/>cosine)]
        B --> E[(SQLite documents<br/>文件 MD5 / 段数)]
    end

    subgraph 问答
        Q[用户提问] --> V[qwen3-embedding:0.6b]
        V --> R1[向量检索 Top-10]
        D --> R1
        R1 --> R2[bge-reranker-base 重排<br/>阈值 0.35 → 留 Top-3]
        R2 --> P{有相关片段?}
        P -- 有 --> P1[填 prompt_template] --> L[qwen2.5:3b]
        P -- 无 --> P2[填 direct_prompt] --> L
        L --> O[回答 + 参考资料]
    end
```

对应到代码：

| 环节 | 文件 | 关键函数 / 类 |
|---|---|---|
| 配置集中管理 | `config_data.py` | 模型名、prompt、切块参数、检索数量 |
| 切块 + 向量化 + 入库 | `konwledge.py` | `KnowledgeBaseService`、`sync_index()` |
| 检索 + 重排序 | `vector_stores.py` | `VectorStores.similarity_search()` / `rerank()` |
| 问答编排 | `rag.py` | `RagService.ask()` |
| 网页界面 | `app_file_upload.py` | Streamlit 聊天页 + 上传 + 历史对话 |

---

## 三、技术栈

### 依赖组件

| 技术 | 本机版本 | 用途 |
|---|---|---|
| Python | 3.13 | 运行环境（Conda env `langgraph`） |
| Streamlit | 1.66 | 聊天式 Web 界面、文件上传、会话状态 |
| LangChain Core | 1.6 | `PromptTemplate`、`RunnableLambda`、LCEL 管道 |
| LangChain Ollama | 1.1 | 连接本地 Ollama 的对话与嵌入模型 |
| LangChain Text Splitters | 1.1 | `RecursiveCharacterTextSplitter` 递归切块 |
| ChromaDB | 1.5 | 本地持久化向量库（HNSW + cosine） |
| sentence-transformers | 6.3 | `CrossEncoder` 加载 bge-reranker 做重排序 |
| PyTorch | 2.14 (CPU) | 重排序模型推理后端 |
| SQLite | 标准库 | 资料指纹表 + 对话记录（`knowledge.db`） |

> `streamlit` 需要较新版本（本机 1.66）：代码里用了 `width="stretch"`、`st.container(key=...)`、`st.columns(vertical_alignment=...)` 和 `st.html(..., unsafe_allow_javascript=True)` 这些较新的 API，老版本会直接报 `TypeError`。

### 用到的模型

| 角色 | 模型 | 运行方式 | 说明 |
|---|---|---|---|
| 嵌入 | `qwen3-embedding:0.6b` | Ollama | 体积小、中文效果够用，检索与入库必须是同一个模型 |
| 对话 | `qwen2.5:3b` | Ollama，`temperature=0` | 3B 参数，CPU 也能跑；温度 0 让回答稳定、便于对照 |
| 重排序 | `BAAI/bge-reranker-base` | 本地 snapshot + CrossEncoder | 对「问题-片段」成对打分，比纯向量相似度更准 |

---

## 四、关键实现细节

### 1. 两层检索：先召回再精排

向量检索擅长快速缩小范围，但对语义相近的干扰项不够敏感。这里先取 10 段候选，再用交叉编码器逐对打分：

```python
candidates = self.similarity_search(query, config.retrieve_k)   # 10
return self.rerank(query, candidates, config.rerank_k)          # 3
```

重排后还会丢掉分数低于 `rerank_score_min = 0.35` 的片段。**这一步是「查不到就不硬答」的关键**——如果全被过滤掉，`ask()` 会走另一条 prompt，让模型用自己的知识回答。

### 2. 靠 prompt 标记区分「来自资料」还是「来自模型」

两种回答来源需要区分对待（前者附来源，后者不能附），但模型只会输出一段文本。做法是约定一个标记：

- 有资料可依据时，prompt 要求**不写**「【模型回答】」，于是 `_own_answer()` 返回 `None`，正常附上来源；
- 没有资料时，prompt 要求**第一行只能写**「【模型回答】」，`_own_answer()` 剥掉标记后直接返回答案，跳过来源拼接。

这比在代码里另外维护一个布尔变量更可靠——因为是否真的用到了资料，最终由模型自己判断。

### 3. 入库去重与幂等

- 每份文件先算内容 MD5，与 `documents` 表里记录比对，相同就返回 `[已存在]`，不重复切块。
- 内容变了则先 `collection.delete(where={"source": filename})` 再写入，避免同一文件留下新旧两套片段。

### 4. 索引配置变更自动重建

`index_meta` 表存着当前的切块长度、重叠、分隔符、嵌入模型名和距离度量。`sync_index()` 与当前配置比对，不一致就删 collection、清空登记表，再重新入库。**避免「老向量用旧模型生成、新向量用新模型生成」这种混在一起却查不出问题的情况。**

它的调用时机只有两处，都不是页面启动时：

- `python konwledge.py` 跑批量入库前；
- 网页里第一次点「解析并入库」，`get_knowledge_service()` 内部先调一次（`@st.cache_resource` 保证一个进程只跑一次）。

### 5. 会话状态与数据持久化

Streamlit 每次交互都会重跑整个脚本，所以：

- 对话列表放在 `st.session_state`，只在本次会话第一次进入时读库；
- 模型对象（`RagService`、`KnowledgeBaseService`）用 `@st.cache_resource` 缓存，整个进程只初始化一次，否则每敲一句话都要重新加载重排序模型；
- `rag` 采用函数内延迟导入，让页面先画出来，等第一次提问再加载模型。

对话表设计得很简单：`conversations` 一段对话一行，消息整体存成 JSON 文本；`chat_state` 只记当前选中的 id。这样切对话不需要改动任何消息行。

### 6. 前端滚动控制

聊天页要的是「页面不滚、消息区自己滚、新消息自动贴底」。这靠注入一小段 JS 实现：定时器轮询，把消息容器 `scrollTop` 设为 `scrollHeight`；用户一旦向上滚轮就取消贴底标记，不再把视口强行拽回底部。

---

## 五、目录结构

```
RAG案例/
├── config_data.py          # 所有可调参数集中在这里
├── konwledge.py            # 切块、向量化、写 Chroma、MD5 去重、索引同步
├── vector_stores.py        # 向量检索 + 重排序（CrossEncoder）
├── rag.py                 # RAG 问答编排（单轮，不带历史）
├── app_file_upload.py      # Streamlit 界面：聊天 / 历史 / 上传
├── data/                   # 知识库原文，18 个中文 txt（咖啡冲煮、尺码推荐、绿植养护…）
├── md5.text                # 单条 MD5 示例值
├── .gitignore              # 忽略 chroma_db / models / knowledge.db / __pycache__
│
├── chroma_db/              # 向量库（本地生成，不入库）
├── models/                 # bge-reranker-base 的 HF snapshot（本地生成，不入库）
└── knowledge.db            # SQLite：资料登记 + 对话记录（本地生成，不入库）
```

---

## 六、怎么跑起来

### 1. 准备模型

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5:3b
```

重排序模型放在 `models/models--BAAI--bge-reranker-base/`（HF 缓存布局，需要 `refs/main` 和 `snapshots/<revision>/`）。用 `--cache-dir` 下载即可自动生成这个结构：

```bash
hf download BAAI/bge-reranker-base --cache-dir ./models
# 老版 CLI 写作：huggingface-cli download BAAI/bge-reranker-base --cache-dir ./models
```

> ⚠️ `config_data.py` 在 import 时就会读 `models/models--BAAI--bge-reranker-base/refs/main` 来定位 snapshot 目录。这个文件不存在会直接报错，所以**必须先放好重排序模型**，否则连页面都起不来。

### 2. 装依赖

```bash
pip install streamlit langchain-core langchain-ollama langchain-text-splitters \
            chromadb sentence-transformers torch
```

### 3. 两种启动方式

**命令行批量入库**（把 `data/` 下所有 txt 写进向量库，带进度动画）：

```bash
python konwledge.py
```

**启动网页**（可上传、可提问、有历史对话）：

```bash
streamlit run app_file_upload.py
```

`data/` 下已经有 18 份示例资料。**第一次打开网页时向量库还是空的**，需要先在左下角选文件、点「解析并入库」，或者先跑一次 `python konwledge.py` 批量入库。索引为空时提问不会报错，只是检索结果为空，答案会全部走「模型自己的知识」那条路径。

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
| `prompt_template` | 见源码 | 有资料时的提示词，含 `【模型回答】` 约定 |
| `direct_prompt` | 见源码 | 无资料时的直答提示词 |

**调参直觉**：答案总被切断就加大 `chunk_size`；回答总在编造就提高 `rerank_score_min`；引用资料里混进无关内容就减小 `rerank_k`。

---

## 八、已知限制

- **不支持多轮上下文**：每句话单独检索、单独回答，模型看不到前面的对话。历史记录只是界面层面的留存。
- **只接受 UTF-8 的 txt**：非 UTF-8 编码会提示「不是 UTF-8 文本」，不会入库。
- **`max_split_char_number` 目前未被使用**：配置里保留了，但没有代码引用它。
- **重排序模型路径在 import 时读取**，模型缺失会导致整个模块导入失败（见上文警告）。
- **知识库是演示语料**：`data/` 里是咖啡冲煮、尺码推荐、绿植养护这类生活问答，不是真实业务数据。

---

## 九、可以继续做的事

- 接入多轮对话：把最近几轮问答拼进 prompt，或做一次「问题改写」再检索。
- 支持 PDF / Word：加一层解析，`upload_by_str` 不用改。
- 换更大的对话模型：把 `chat_model_name` 改成 `qwen2.5:7b` 或接入云端 API，只需改 `config_data.py`。
- 引用定位到段落：现在只给文件名，可以进一步返回片段偏移或页码。
- 加检索评测：准备一组问题-标准答案，比较不同 `retrieve_k` / `rerank_score_min` 的命中率。
