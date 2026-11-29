'''
集中存放本案例的配置。
包括数据库路径、嵌入模型和对话模型、提示词、文本切块规则、向量库参数，以及检索和重排序数量。
'''
import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

_base_dir = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path):
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(_base_dir, ".env"))

sqlite_path = os.path.join(_base_dir, "knowledge.db")

# 硅基流动兼容 OpenAI 接口。模型名可换成控制台里已开通的其他模型。
siliconflow_base_url = "https://api.siliconflow.cn/v1"
siliconflow_api_key = os.environ.get("SILICONFLOW_API_KEY", "")
qianfan_api_key = os.environ.get("QIANFAN_ACCESS_TOKEN", "")
qianfan_search_url = "https://qianfan.baidubce.com/v2/ai_search/web_search"
chat_model_name = "Qwen/Qwen2.5-7B-Instruct"
embedding_model_name = "Qwen/Qwen3-Embedding-4B"
embedding_dimensions = 2560
if not siliconflow_api_key:
    raise RuntimeError("未找到 SILICONFLOW_API_KEY，请写在 RAG案例/.env 里")
chat_model = ChatOpenAI(
    model=chat_model_name,
    api_key=siliconflow_api_key,
    base_url=siliconflow_base_url,
    temperature=0,
)

# Qwen3-Embedding 的文档按原文嵌入；查询要加检索指令，否则召回会变差。
_QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"
_embeddings = OpenAIEmbeddings(
    model=embedding_model_name,
    api_key=siliconflow_api_key,
    base_url=siliconflow_base_url,
    dimensions=embedding_dimensions,
    check_embedding_ctx_length=False,
    tiktoken_enabled=False,
    chunk_size=32,
)


class _QueryInstructEmbeddings:
    def embed_documents(self, texts):
        return _embeddings.embed_documents(texts)

    def embed_query(self, text):
        instructed = f"Instruct: {_QUERY_TASK}\nQuery:{text}"
        return _embeddings.embed_query(instructed)


embedding_function = _QueryInstructEmbeddings()

prompt_template = """你是通用知识库助手。
下面的对话只用来理解代词和追问。事实优先根据参考资料回答。
资料里有多条相关内容时，逐条回答，不要漏掉。
参考资料里没有答案时，用你自己的知识回答。这时第一行只能写“【模型回答】”，从第二行开始写答案。
根据资料回答时，不要写“【模型回答】”，也不要写参考资料编号或文件名。

对话：
{history}

参考资料：
{context}

问题：{question}
"""

direct_prompt = """直接回答下面的问题,对话只用来理解代词和追问。

对话：{history}

问题：{question}
"""

rewrite_prompt = """根据对话，把当前问题改写成一个不看上文也能检索的完整问题。
只输出改写后的问题，不要回答。

对话：
{history}

当前问题：{question}
"""

web_prompt = """你是通用知识库助手。
下面的对话只用来理解代词和追问。事实只根据网络结果回答，不要编造结果里没有的内容。
回答末尾写上来源网页标题。
网络结果也没有答案时，用你自己的知识回答。这时第一行只能写“【模型回答】”，从第二行开始写答案。

对话：
{history}

网络结果：
{web}

问题：{question}
"""

chunk_size = 300
chunk_overlap = 40
separators = ["\n\n", "\n", " ","。","！","？","\n\n\n"]
max_split_char_number = 10000


chroma_path = os.path.join(_base_dir, "chroma_db")
chroma_collection = "knowledge"
chroma_space = "cosine"

retrieve_k = 10          # 向量检索先拿 10 段
rerank_k = 3             # 重排后只留 3 段给对话模型
rerank_score_min = 0.35  # 硅基流动返回 0 到 1 的相关性分数，低于此值视为不相关
rerank_model_name = "BAAI/bge-reranker-v2-m3"