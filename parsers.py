'''
把一个文件解析成按阅读顺序排列的 content_list，不做切块、不写向量、不调用视觉模型。

parse_file 按后缀分发。txt 用 parse_txt 整篇读成一个 text 块，页码记 0。
pdf 和 docx 用 parse_with_mineru：启动 G:\\MinerU 里的 Python 运行 mineru_export.py，
取回 MinerU 的 Content List，再由 _normalize_blocks 收成 text、table、equation、image。
页眉、页脚、页码丢掉。HTML 表格转成 Markdown。公式的 LaTeX 放进 latex。
图片文件由 MinerU 侧写到 data/assets/文件名/，块里的 img_path 是绝对路径。

parse_file 的结果交给 modalities.describe_blocks 补说明，再交给 knowledge 入库。
embed_text 把一块收成即将嵌入的字符串：正文用原文，图片用图注加说明，
表格用说明加 Markdown，公式用 LaTeX 加说明。没有图注也没有说明的图片返回空串，不会入库。
save_content_list 把列表写到源文件旁边的「文件名.content_list.json」，供以后多模态索引复用。
'''
import json
import os
import subprocess
import sys
from html.parser import HTMLParser

MINERU_PYTHON = os.environ.get("MINERU_PYTHON", r"G:\MinerU\.venv\Scripts\python.exe")
MINERU_EXPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mineru_export.py")
MINERU_ENV = {
    "MINERU_HOME": r"G:\MinerU\home",
    "MINERU_MODEL_BASE_DIR": r"G:\MinerU\models",
    "MINERU_MODEL_SOURCE": "local",
    "MINERU_MODEL_SMALL_BACKEND": "onnx",
    "MINERU_MODEL_ONNX_DEVICE": "cpu",
    "HF_HOME": r"G:\MinerU\cache\huggingface",
    "HUGGINGFACE_HUB_CACHE": r"G:\MinerU\cache\huggingface",
    "MODELSCOPE_CACHE": r"G:\MinerU\cache\modelscope",
}

# MinerU 会抽出页眉页脚。这些块不进入检索。
_SKIP_TYPES = {
    "header",
    "footer",
    "page_header",
    "page_footer",
    "page_number",
    "page_footnote",
    "aside_text",
}


def parse_file(file_path):
    """按后缀解析文件，返回 content_list。"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        return parse_txt(file_path)
    if ext in {".pdf", ".docx"}:
        return parse_with_mineru(file_path)
    raise ValueError(f"不支持的文件类型：{ext or '无后缀'}")


def parse_txt(file_path):
    """UTF-8 文本整篇作为一个 text 块。页码记 0。"""
    with open(file_path, "r", encoding="utf-8-sig") as f:
        text = f.read().strip()
    if not text:
        return []
    return [{"type": "text", "text": text, "page_idx": 0}]


def parse_pdf(file_path):
    """用 MinerU 解析 PDF。"""
    return parse_with_mineru(file_path)


def parse_docx(file_path):
    """用 MinerU 解析 DOCX。"""
    return parse_with_mineru(file_path)


def parse_with_mineru(file_path):
    """调用 MinerU 导出 Content List，再整理成当前入库用的块。"""
    if not os.path.isfile(MINERU_PYTHON):
        raise FileNotFoundError(f"找不到 MinerU 解释器：{MINERU_PYTHON}")
    asset_dir = _reset_asset_dir(file_path)
    raw_path = os.path.join(asset_dir, "content_list.raw.json")
    env = os.environ.copy()
    env.update(MINERU_ENV)
    completed = subprocess.run(
        [MINERU_PYTHON, MINERU_EXPORT, os.path.abspath(file_path), raw_path, asset_dir],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail or "MinerU 解析失败")
    with open(raw_path, "r", encoding="utf-8") as f:
        raw_blocks = json.load(f)
    return _normalize_blocks(raw_blocks)


def content_list_path(file_path):
    """解析结果放在源文件旁边，文件名带上原后缀，避免同名 pdf 和 docx 互相覆盖。"""
    folder = os.path.dirname(os.path.abspath(file_path))
    name = os.path.basename(file_path) + ".content_list.json"
    return os.path.join(folder, name)


def save_content_list(file_path, blocks):
    path = content_list_path(file_path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=2)
    return path


def load_content_list(file_path):
    with open(content_list_path(file_path), "r", encoding="utf-8") as f:
        return json.load(f)


def embed_text(block):
    """给当前文本向量库用的可读文本。图片和视频没有图注时返回空串，原文件仍留在块里。"""
    kind = block.get("type")
    if kind == "text":
        return block.get("text") or ""
    if kind == "table":
        parts = [
            block.get("text") or "",
            " ".join(block.get("table_caption") or []),
            block.get("table_body") or "",
            " ".join(block.get("table_footnote") or []),
        ]
        return "\n".join(part for part in parts if part)
    if kind == "equation":
        parts = [block.get("latex") or "", block.get("text") or ""]
        return "\n".join(part for part in parts if part)
    if kind == "image":
        parts = [
            " ".join(block.get("image_caption") or []),
            block.get("text") or "",
        ]
        return "\n".join(part for part in parts if part)
    if kind == "video":
        return "\n".join(block.get("video_caption") or [])
    if kind == "audio":
        return "\n".join(block.get("audio_caption") or [])
    return block.get("content") or block.get("text") or ""


def _normalize_blocks(blocks):
    """把 MinerU 的 Content List 收成 text、table、equation、image。"""
    normalized = []
    for block in blocks:
        kind = block.get("type")
        if kind in _SKIP_TYPES:
            continue
        page_idx = int(block.get("page_idx") or 0)
        if kind == "text":
            text = (block.get("text") or "").strip()
            if not text:
                continue
            item = {"type": "text", "text": text, "page_idx": page_idx}
            if block.get("text_level"):
                item["text_level"] = block["text_level"]
            normalized.append(item)
        elif kind == "table":
            body = _table_body(block.get("table_body") or "")
            if body:
                normalized.append({
                    "type": "table",
                    "table_body": body,
                    "table_caption": block.get("table_caption") or [],
                    "table_footnote": block.get("table_footnote") or [],
                    "page_idx": page_idx,
                })
            elif block.get("img_path"):
                normalized.append(_image_block(block, page_idx, "table_caption"))
        elif kind == "equation":
            latex, description = _equation_text(block)
            if latex or description:
                normalized.append({
                    "type": "equation",
                    "latex": latex,
                    "text": description,
                    "page_idx": page_idx,
                })
            elif block.get("img_path"):
                normalized.append(_image_block(block, page_idx, "image_caption"))
        elif kind in {"image", "chart"}:
            caption_key = "chart_caption" if kind == "chart" else "image_caption"
            normalized.append(_image_block(block, page_idx, caption_key))
        elif kind == "list":
            text = "\n".join(item for item in (block.get("list_items") or []) if item).strip()
            if text:
                normalized.append({"type": "text", "text": text, "page_idx": page_idx})
        elif kind == "code":
            parts = [
                " ".join(block.get("code_caption") or []),
                block.get("code_body") or "",
            ]
            text = "\n".join(part for part in parts if part).strip()
            if text:
                normalized.append({"type": "text", "text": text, "page_idx": page_idx})
        else:
            text = block.get("text") or block.get("content") or ""
            if isinstance(text, str) and text.strip():
                normalized.append({"type": "text", "text": text.strip(), "page_idx": page_idx})
    return normalized


def _table_body(raw):
    """MinerU 的表格是 HTML。转成 Markdown，转不出时保留原文。"""
    text = (raw or "").strip()
    if not text.lower().startswith("<table"):
        return text
    parser = _HtmlTableParser()
    parser.feed(text)
    markdown = _rows_to_markdown(parser.rows)
    return markdown or text


class _HtmlTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self._row is not None and self._cell is not None:
            self._row.append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _rows_to_markdown(rows):
    cleaned = []
    for row in rows:
        cells = [cell.replace("\n", " ").replace("|", "\\|").strip() for cell in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    lines = [
        "| " + " | ".join(cleaned[0]) + " |",
        "| " + " | ".join("---" for _ in cleaned[0]) + " |",
    ]
    for row in cleaned[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _equation_text(block):
    """MinerU 把 LaTeX 放在 text 里，并用 text_format 标明。"""
    if block.get("text_format") == "latex":
        return (block.get("text") or block.get("latex") or "").strip(), ""
    return (block.get("latex") or "").strip(), (block.get("text") or "").strip()


def _image_block(block, page_idx, caption_key):
    captions = block.get(caption_key) or block.get("image_caption") or []
    footnotes = block.get("image_footnote") or block.get("chart_footnote") or block.get("table_footnote") or []
    return {
        "type": "image",
        "img_path": block.get("img_path") or "",
        "image_caption": list(captions),
        "image_footnote": list(footnotes),
        "page_idx": page_idx,
    }


def _asset_dir(file_path):
    folder = os.path.dirname(os.path.abspath(file_path))
    stem = os.path.splitext(os.path.basename(file_path))[0]
    return os.path.join(folder, "assets", stem)


def _reset_asset_dir(file_path):
    directory = _asset_dir(file_path)
    os.makedirs(directory, exist_ok=True)
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            os.remove(path)
    return directory


if __name__ == "__main__":
    target = sys.argv[1]
    blocks = parse_file(target)
    print(json.dumps(blocks, ensure_ascii=False, indent=2))
