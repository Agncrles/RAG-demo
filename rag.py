'''
RAG 问答入口。
根据问题从向量库取出相关片段，填进提示词后交给对话模型回答。
资料里有答案时在末尾附上参考资料。
没有对应资料时先用千帆搜索网页，再用对话模型根据摘要回答；搜索也没有结果时才用模型自己的知识。
'''
import json
import urllib.error
import urllib.request

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

import config_data as config
import vector_stores as vs

_MODEL_MARK = "【模型回答】"


def _own_answer(answer):#如果答案以【模型回答】开头，则返回答案，否则返回None   
    text = answer.lstrip()
    if not text.startswith(_MODEL_MARK):
        return None
    return text[len(_MODEL_MARK):].lstrip(" ：:\n")


def _format_docs(docs):
    parts=[]
    for doc in docs:        #从文档里提取来源和内容
        source=doc.metadata.get("source","未知来源")     
        parts.append(f"来源：{source}\n{doc.page_content}")        # 将文档转换为字符串
    return "\n\n".join(parts)   #返回的文档字符串，每个文档占一行，每行包含来源和内容

def _format_history(history,max_messages=6):
    lines=[]
    for message in history[-max_messages:]:
        speaker="用户" if message["role"]=="user" else "助手"
        lines.append(f"{speaker}：{message['content']}")
    return "\n".join(lines)


def _search_query(text):
    # 千帆按「一个汉字算两个字符」截断，超长只取前面一段
    units = 0
    kept = []
    for char in text.strip():
        units += 2 if ord(char) > 127 else 1
        if units > 72:
            break
        kept.append(char)
    return "".join(kept)


def _web_search(query):
    if not config.qianfan_api_key:
        return ""
    short_query = _search_query(query)
    if not short_query:
        return ""
    payload = {
        "messages": [{"role": "user", "content": short_query}],
        "search_source": "baidu_search_v2",
        "edition": "standard",
        "resource_type_filter": [{"type": "web", "top_k": 5}],
    }
    request = urllib.request.Request(
        config.qianfan_search_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + config.qianfan_api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"千帆搜索失败：HTTP {exc.code} {detail}") from exc
    parts = []
    for item in data.get("references") or []:
        if item.get("type") not in (None, "web"):
            continue
        title = item.get("title") or "无标题"
        snippet = (item.get("snippet") or "").strip()
        url = item.get("url") or ""
        if not snippet:
            continue
        parts.append(f"标题：{title}\n摘要：{snippet}\n链接：{url}")
    return "\n\n".join(parts)

class RagService(object):           # 定义RAG服务
    def __init__(self):
        self.vector_service = vs.VectorStores(config.embedding_function)
        self.prompt_template = PromptTemplate.from_template(config.prompt_template)
        self.direct_template = PromptTemplate.from_template(config.direct_prompt)
        self.chat_model = config.chat_model
        self.chain = self._get_chain()
        self.direct_chain = self.direct_template | self.chat_model | StrOutputParser()
        self.rewrite_template = PromptTemplate.from_template(config.rewrite_prompt)
        self.rewrite_chain = self.rewrite_template | self.chat_model | StrOutputParser()
        self.web_template = PromptTemplate.from_template(config.web_prompt)
        self.web_chain = self.web_template | self.chat_model | StrOutputParser()

    def _get_chain(self):            # 获取链
        return (
            self.prompt_template   # 填好prompt模版，返回的是StringPromptValue类型
            | self.chat_model     #传给模型，模型返回AIMessage类型
            | StrOutputParser()   # 将模型输出转换为字符串
        )

    def _rewrite(self, question, history):
        if not history:
            return question
        rewritten = self.rewrite_chain.invoke({
            "history": _format_history(history),
            "question": question,
        }).strip()
        return rewritten or question

    def ask(self, question,history=None):
        history=history or []
        search_question=self._rewrite(question,history)
        docs = self.vector_service.get_retriever().invoke(search_question)#从向量库取出与问题相关片段
        history_text=_format_history(history) or "无"
        if not docs: #本地没有相关片段时，先搜网页，再交给对话模型
            web = _web_search(search_question)
            if not web:
                return self.direct_chain.invoke({
                    "question": question,
                    "history": history_text,
                })
            answer = self.web_chain.invoke({
                "history": history_text,
                "web": web,
                "question": question,
            })
            own_answer = _own_answer(answer)
            return own_answer if own_answer is not None else answer
        answer = self.chain.invoke(#填好prompt模版，传给模型，模型返回AIMessage类型
            {"context": _format_docs(docs), "question": question, "history":history_text}
        )
        own_answer = _own_answer(answer)#如果答案以【模型回答】开头，则返回答案，否则返回None
        if own_answer is not None:
            return own_answer
        sources = []
        for doc in docs: #遍历片段
            source = doc.metadata.get("source", "未知来源") #获取片段来源
            if source not in sources: #如果片段来源不在来源列表中，则添加到列表中
                sources.append(source)
        if not sources: #如果来源列表为空，直接返回模型回答
            return answer
        return answer.rstrip() + "\n参考资料：" + "、".join(sources)



if __name__ == "__main__":
    service = RagService()
    print(service.ask("怎么清理油烟机?"))
