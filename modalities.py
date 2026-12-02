'''
给 content_list 里的图片、表格、公式补一段可检索的文字说明。不切块，也不生成向量。

knowledge.upload_by_file 在解析之后调用 describe_blocks。正文块原样返回。
对图片、表格、公式，先用 nearby_text 从整份列表里取上下文：当前页以及前后各一页的正文，
合计不超过 2000 字，超长时先丢掉离当前块最远的段落。图注和表题另外传入，不重复计算。

describe_image 把图片文件和这段上下文交给 config.vision_model。
describe_table、describe_equation 把表格或 LaTeX 连同上下文交给 config.chat_model。
模型返回的说明写入该块的 text 字段。img_path、table_body、latex 和图注保持原样。
这样图片路径仍然只记在图片块上，但嵌入用的说明里已经包含周围正文在讲什么。
没有图片文件、空表或空公式时返回空字符串，这块随后不会进入向量库。
'''
import base64
import mimetypes

from langchain_core.messages import HumanMessage

import config_data as config

# 和 RAG-Anything 一样：当前页再向前后各扩一页，正文合计不超过 2000 字。
CONTEXT_WINDOW = 1
MAX_CONTEXT_CHARS = 2000


def describe_blocks(blocks):
    """按块类型补说明。正文块原样返回。"""
    described = []
    for index, block in enumerate(blocks):
        item = dict(block)
        kind = item.get("type")
        if kind not in {"image", "table", "equation"}:
            described.append(item)
            continue
        context = nearby_text(blocks, index)
        if kind == "image":
            item["text"] = describe_image(item, context)
        elif kind == "table":
            item["text"] = describe_table(item, context)
        else:
            item["text"] = describe_equation(item, context)
        described.append(item)
    return described


def nearby_text(blocks, index):
    """取出当前块所在页及前后各一页的正文，优先留下离它最近的段落。"""
    current_page = int(blocks[index].get("page_idx") or 0)
    pieces = []
    for position, block in enumerate(blocks):
        if position == index or block.get("type") != "text":
            continue
        page = int(block.get("page_idx") or 0)
        if abs(page - current_page) > CONTEXT_WINDOW:
            continue
        text = (block.get("text") or "").strip()
        if text:
            pieces.append((position, text))
    while sum(len(text) for _, text in pieces) > MAX_CONTEXT_CHARS and len(pieces) > 1:
        farthest = max(range(len(pieces)), key=lambda item: abs(pieces[item][0] - index))
        pieces.pop(farthest)
    context = "\n".join(text for _, text in pieces)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]
    return context


def describe_image(block, context=""):
    """结合图注和周围正文看图，返回一两句中文说明。没有图片文件时返回空串。"""
    image_path = block.get("img_path") or ""
    if not image_path:
        return ""
    captions = " ".join(block.get("image_caption") or [])
    prompt = (
        "用一两句中文说明这张图在文中的作用，供资料检索使用。"
        "结合周围正文，但不要编造图中没有的内容。\n"
        f"已有图注：{captions or '无'}\n"
        f"周围正文：\n{context or '无'}"
    )
    answer = config.vision_model.invoke([_image_message(prompt, image_path)])
    return _message_text(answer)


def describe_table(block, context=""):
    """结合周围正文，说明这张表在比较或列出什么。"""
    body = (block.get("table_body") or "").strip()
    if not body:
        return ""
    captions = " ".join(block.get("table_caption") or [])
    prompt = (
        "用一两句中文说明下面这张表在文中的作用，供资料检索使用。"
        "保留表里的关键数字和名称，并结合周围正文。\n"
        f"表题：{captions or '无'}\n"
        f"周围正文：\n{context or '无'}\n"
        f"{body}"
    )
    answer = config.chat_model.invoke(prompt)
    return _message_text(answer)


def describe_equation(block, context=""):
    """结合周围正文，把 LaTeX 公式说成一句人能读懂的话。没有公式时返回空串。"""
    latex = (block.get("latex") or "").strip()
    if not latex:
        return ""
    prompt = (
        "用一句中文说明这个公式在文中表示什么，供资料检索使用。"
        "结合周围正文，不要重复一大段 LaTeX。\n"
        f"周围正文：\n{context or '无'}\n"
        f"{latex}"
    )
    answer = config.chat_model.invoke(prompt)
    return _message_text(answer)


def _image_message(prompt, image_path):
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ])


def _message_text(message):
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text") or "")
        return "".join(parts).strip()
    return str(content).strip()
