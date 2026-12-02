'''
知识库入库。把解析和说明之后的 content_list 切成片段、变成向量，写入 Chroma 和 SQLite。

upload_by_file 的顺序是：parsers.parse_file、modalities.describe_blocks、
save_content_list、upload_blocks。旁边已有 content_list 时直接复用，不再跑 MinerU。
upload_by_str 只把一段纯文本包成一个 text 块再入库。
chunks_from_blocks 用 embed_text 得到待嵌入字符串。type 为 text 的块按 config 的
300 字、重叠 40 再切；表格、公式、图片整块保留。每段带上 page_idx、block_type 和 img_path。
没有可嵌入文字的块在这里丢掉。

upload_blocks 把 content_list 的 JSON 做 MD5，和 documents 表里的 content_md5 比较。
相同则返回「已存在」。不同则调用 config.embedding_function.embed_documents，
模型是 Qwen3-Embedding-4B，然后写入 Chroma。metadata 含 source、时间、操作者、
block_type、page_idx、img_path。同一文件先按 source 删掉旧片段再写入。

sync_index 比较切块长度、重叠、分隔符、嵌入模型和距离度量。配置变了或向量库不存在时，
删除 Chroma collection 和 documents 登记，避免新旧向量混在一起。
命令行 python knowledge.py 会扫描 data/ 下的 txt、pdf、docx 并逐个入库。
'''
import hashlib
import json
import os
import sqlite3
from datetime import datetime

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config_data as config
from modalities import describe_blocks
from parsers import content_list_path, embed_text, load_content_list, parse_file, save_content_list
import itertools
import sys
import threading

def connect_db():           #连接数据库
    conn = sqlite3.connect(config.sqlite_path)    #连接数据库文件，数据库文件的路径写在config_data.py文件中
    conn.row_factory = sqlite3.Row    #把数据库里的数据按照行进行处理，可以按列名进行访问
    conn.execute(       #执行sql语句，创建documents表，如果表不存在则创建，表结构如下：
        """
        CREATE TABLE IF NOT EXISTS documents (    
            source TEXT PRIMARY KEY,    
            content_md5 TEXT NOT NULL,    
            chunk_count INTEGER NOT NULL,    
            create_time TEXT NOT NULL,    
            operator TEXT NOT NULL   
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS index_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.commit()       #提交事务
    return conn


def get_collection():
    client = chromadb.PersistentClient(path=config.chroma_path)
    return client.get_or_create_collection(
        name=config.chroma_collection,
        metadata={"hnsw:space": config.chroma_space},
    )


def current_index_settings():
    return {
        "chunk_size": str(config.chunk_size),
        "chunk_overlap": str(config.chunk_overlap),
        "separators": json.dumps(config.separators, ensure_ascii=False),
        "embedding_model": config.embedding_model_name,
        "embedding_dimensions": str(config.embedding_dimensions),
        "hnsw_space": config.chroma_space,
    }


def sync_index():
    """切块、重叠、分隔符、嵌入模型或距离变了，就清掉旧向量再入库。"""
    conn = connect_db()
    try:
        stored = {
            row["key"]: row["value"]
            for row in conn.execute("SELECT key, value FROM index_meta")
        }
        current = current_index_settings()
        client = chromadb.PersistentClient(path=config.chroma_path)
        names = []
        for item in client.list_collections():
            names.append(item if isinstance(item, str) else item.name)
        collection_missing = config.chroma_collection not in names
        settings_changed = stored != current
        if not settings_changed and not collection_missing:
            return

        if not collection_missing:
            client.delete_collection(config.chroma_collection)
        conn.execute("DELETE FROM documents")
        conn.execute("DELETE FROM index_meta")
        conn.executemany(
            "INSERT INTO index_meta (key, value) VALUES (?, ?)",
            list(current.items()),
        )
        conn.commit()
        if settings_changed:
            print("索引配置已变化，已清空旧向量，开始重新入库")
        else:
            print("向量库不存在，开始重新入库")
    finally:
        conn.close()


def get_string_md5(input_str: str, encoding="utf-8") -> str:
    str_bytes = input_str.encode(encoding=encoding)     #将输入的字符串转为字节数组
    md5_obj = hashlib.md5()    #创建一个md5对象
    md5_obj.update(str_bytes)    #更新md5对象
    return md5_obj.hexdigest() #返回一个md5值，用来校验文件


class KnowledgeBaseService(object):
    def __init__(self):
        self.spliter = RecursiveCharacterTextSplitter(   #创建一个RecursiveCharacterTextSplitter对象，用来分割文本
            chunk_size=config.chunk_size,    #设置分割的块大小
            chunk_overlap=config.chunk_overlap,    #设置分割的块重叠大小
            separators=config.separators,    #设置分割的分割符
            length_function=len,    #设置分割的长度函数
        )
        conn = connect_db()   #连接数据库
        conn.close()   #关闭数据库连接

    def upload_by_str(self, data, filename):   #纯文本走和文件一样的入库
        text = data.strip()
        blocks = [{"type": "text", "text": text, "page_idx": 0}] if text else []
        return self.upload_blocks(blocks, filename)

    def upload_by_file(self, file_path):
        if os.path.isfile(content_list_path(file_path)):
            blocks = load_content_list(file_path)   #已经解析过的文件直接复用，不再跑 MinerU
        else:
            blocks = parse_file(file_path)   #txt / pdf / docx 都变成 content_list
            blocks = describe_blocks(blocks)   #图片、表格、公式补上可检索的说明
            save_content_list(file_path, blocks)   #原样留下，后面多模态索引还用这份
        filename = os.path.basename(file_path)
        return self.upload_blocks(blocks, filename)

    def chunks_from_blocks(self, blocks):
        """正文才按 chunk_size 切开。表格、公式、带图注的图片各自保留一整块。"""
        pieces = []
        for block in blocks:
            text = embed_text(block).strip()
            if not text:
                continue
            page_idx = int(block.get("page_idx") or 0)
            block_type = block.get("type") or "text"
            img_path = block.get("img_path") or ""
            if block_type == "text":
                for chunk in self.spliter.split_text(text):
                    chunk = chunk.strip()
                    if chunk:
                        pieces.append({
                            "text": chunk,
                            "type": "text",
                            "page_idx": page_idx,
                            "img_path": img_path,
                        })
            else:
                pieces.append({
                    "text": text,
                    "type": block_type,
                    "page_idx": page_idx,
                    "img_path": img_path,
                })
        return pieces

    def upload_blocks(self, blocks, filename):
        payload = json.dumps(blocks, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        md5_hex = get_string_md5(payload)   #指纹按 content_list 算，不按展平后的纯文本
        conn = connect_db()
        try:
            row = conn.execute(
                "SELECT content_md5 FROM documents WHERE source = ?",
                (filename,),
            ).fetchone()
            if row and row["content_md5"] == md5_hex:
                return "[已存在]"

            pieces = self.chunks_from_blocks(blocks)
            if not pieces:
                return "[成功] 0段"

            documents = [piece["text"] for piece in pieces]
            vectors = config.embedding_function.embed_documents(documents)
            create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            operator = "admin"
            collection = get_collection()
            collection.delete(where={"source": filename})
            collection.add(
                ids=[f"{filename}-{i}" for i in range(len(pieces))],
                documents=documents,
                embeddings=vectors,
                metadatas=[
                    {
                        "source": filename,
                        "create_time": create_time,
                        "operator": operator,
                        "block_type": piece["type"],
                        "page_idx": piece["page_idx"],
                        "img_path": piece.get("img_path") or "",
                    }
                    for piece in pieces
                ],
            )
            with conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        source, content_md5, chunk_count, create_time, operator
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source) DO UPDATE SET
                        content_md5 = excluded.content_md5,
                        chunk_count = excluded.chunk_count,
                        create_time = excluded.create_time,
                        operator = excluded.operator
                    """,
                    (filename, md5_hex, len(pieces), create_time, operator),
                )
            return f"[成功] {len(pieces)}段"
        finally:
            conn.close()

def _spin(stop_event, label):   #定义一个旋转动画函数，label是前面的文字，用来显示进度
    frames = itertools.cycle("|/-\\")    #循环动画，|/-\\四个符号循环显示
    while not stop_event.is_set():   #如果停止事件没有被设置，则继续显示
        sys.stdout.write(f"\r{label} {next(frames)}")   #显示进度，frames是循环帧，next(frames)是获取下一个帧
        sys.stdout.flush()   #刷新缓冲区，确保显示的内容立即显示
        stop_event.wait(0.1)   #等待0.1秒，确保动画不会太快
    sys.stdout.write("\r" + " " * (len(label) + 2) + "\r")   #清空进度，确保动画不会残留
    sys.stdout.flush()   #刷新缓冲区，确保清空的内容立即显示


if __name__ == "__main__":
    sync_index()
    knowledge_base_service = KnowledgeBaseService()
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    allowed = {".txt", ".pdf", ".docx"}
    names = [
        name for name in sorted(os.listdir(data_dir))
        if os.path.isfile(os.path.join(data_dir, name))
        and os.path.splitext(name)[1].lower() in allowed
    ]
    total = len(names)
    for index, name in enumerate(names, start=1):
        file_path = os.path.join(data_dir, name)
        stop_event = threading.Event()
        label = f"[{index}/{total}] 正在入库 {name}"
        worker = threading.Thread(target=_spin, args=(stop_event, label), daemon=True)
        worker.start()
        try:
            result = knowledge_base_service.upload_by_file(file_path)
        except Exception as exc:
            result = f"[失败] {exc}"
        finally:
            stop_event.set()
            worker.join()
        print(f"[{index}/{total}] {file_path} {result}")

