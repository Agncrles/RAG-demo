'''
向量检索与重排序。
先按相似度从 Chroma 取出候选片段，再交给硅基流动的重排序模型留下最相关的几段。
分数低于配置门槛的片段直接丢掉，供问答使用。
'''
import json
import urllib.error
import urllib.request

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
import config_data as config
from knowledge import connect_db, get_collection

class VectorStores(object):
    def __init__(self, embedding):
        self.embedding = embedding
        conn = connect_db()
        conn.close()
        get_collection()

    def rerank(self, query, docs, k):
        if not docs:        #召回的文档为空，返回空列表
            return []       #返回空列表，不进行重排序
        payload = {       #构造重排序的请求数据
            "model": config.rerank_model_name,
            "query": query,
            "documents": [doc.page_content for doc in docs],
        }
        body = json.dumps(payload).encode("utf-8")    #将请求数据转换为JSON格式
        request = urllib.request.Request(
            config.siliconflow_base_url.rstrip("/") + "/rerank",
            data=body,
            headers={
                "Authorization": "Bearer " + config.siliconflow_api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"硅基流动重排序失败：HTTP {exc.code} {detail}") from exc
        ranked = []
        for item in data.get("results", []):
            score = float(item["relevance_score"])
            if score < config.rerank_score_min:
                continue
            ranked.append((docs[item["index"]], score))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return [doc for doc, _score in ranked[:k]]  #返回重排序后的文档列表

    def similarity_search(self, query, k):
        query_vector = self.embedding.embed_query(query)#把用户问题转换为向量
        collection = get_collection()#获取向量库
        count = collection.count()
        if count == 0:
            return []

        result = collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, count),
        )
        documents = result["documents"][0] or []#获取查询结果的文档内容
        metadatas = result["metadatas"][0] or []#获取查询结果的相关数据
        return [        #把文档内容和相关数据打包成Document对象返回
            Document(page_content=content, metadata=meta or {})
            for content, meta in zip(documents, metadatas)  #把文档内容和相关数据打包成Document对象返回
        ]

    def get_retriever(self):
        def retrieve(query):
            candidates=self.similarity_search(query,config.retrieve_k)#相似度检索
            return self.rerank(query,candidates,config.rerank_k)#重排序
        return RunnableLambda(retrieve)


if __name__ == "__main__":
    vector_stores = VectorStores(config.embedding_function)
    retriever = vector_stores.get_retriever()
    question = "我的体重180斤，尺码推荐？"
    docs = retriever.invoke(question)
    print(f"问题: {question}\n")
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "未知来源")
        print(f"[{index}] {source}")
        print(doc.page_content.strip())
        print("-" * 40)

