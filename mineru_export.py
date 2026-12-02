'''
MinerU 侧的导出脚本。只负责把 pdf 或 docx 变成 Content List JSON，不切块、不嵌入。

必须用 G:\\MinerU\\.venv 的 Python 3.12 运行。RAG 案例的 langgraph 环境是 3.13，
不安装 MinerU，由 parsers.parse_with_mineru 以子进程调用本文件。
环境变量把模型、配置和缓存都指到 G:\\MinerU，避免写进 C 盘用户目录。

用法：python mineru_export.py 源文件 输出json 图片目录
内部调用 mineru.parser.parse，档位是 basic，对应已下载的 ONNX 版面、OCR 和公式模型。
ONNX 固定用 CPU。本机是 4GB 的 RTX 2050，MinerU 要求独显至少约 6GB，放上 GPU 会把显存占满。
再用 RenderFormat.CONTENT_LIST 得到扁平块列表。图片若是 data URI，会写成图片目录里的文件，
并把 img_path 改成绝对路径。页眉页脚的过滤和表格转 Markdown 留在 parsers._normalize_blocks。
'''
import base64
import json
import os
import sys

os.environ.setdefault("MINERU_HOME", r"G:\MinerU\home")
os.environ.setdefault("MINERU_MODEL_BASE_DIR", r"G:\MinerU\models")
os.environ.setdefault("MINERU_MODEL_SOURCE", "local")
os.environ.setdefault("MINERU_MODEL_SMALL_BACKEND", "onnx")
os.environ.setdefault("MINERU_MODEL_ONNX_DEVICE", "cpu")
os.environ.setdefault("HF_HOME", r"G:\MinerU\cache\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"G:\MinerU\cache\huggingface")
os.environ.setdefault("MODELSCOPE_CACHE", r"G:\MinerU\cache\modelscope")

from mineru.parser import parse  # pyright: ignore[reportMissingImports]
from mineru.render import RenderFormat, render  # pyright: ignore[reportMissingImports]


def main():
    source, dest, asset_dir = sys.argv[1:]
    os.makedirs(asset_dir, exist_ok=True)
    result = parse(source, tier="basic")
    blocks = render(result.middle_json, RenderFormat.CONTENT_LIST)
    seq = 0
    for block in blocks:
        path = block.get("img_path")
        if not path:
            continue
        seq += 1
        block["img_path"] = _materialize_image(path, asset_dir, seq)
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False)
    print(dest)


def _materialize_image(source, asset_dir, seq):
    """data URI 落成文件。已经存在的路径改成绝对路径。"""
    if source.startswith("data:"):
        header, encoded = source.split(",", 1)
        ext = ".jpg" if "jpeg" in header else ".png"
        path = os.path.abspath(os.path.join(asset_dir, f"{seq}{ext}"))
        with open(path, "wb") as f:
            f.write(base64.b64decode(encoded))
        return path
    if os.path.isfile(source):
        return os.path.abspath(source)
    return source


if __name__ == "__main__":
    main()
