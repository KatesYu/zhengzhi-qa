"""
思政论文入库脚本
功能:读取 /docs 下所有 PDF,切分、向量化,存入 Qdrant
"""

import os
import re
import sys
import time
import hashlib
import requests
from pathlib import Path
from typing import List, Dict

import pdfplumber
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

# ========== 配置区 ==========
DOCS_DIR = "/docs"  # 容器内路径,对应宿主机 /volume1/zhengzhi-qa/docs
QDRANT_HOST = "zhengzhi-qdrant"  # 容器互访用容器名
QDRANT_PORT = 6333
COLLECTION_NAME = "zhengzhi"
VECTOR_SIZE = 1024  # bge-m3 的维度

# 硅基流动 API
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
EMBEDDING_API_URL = "https://api.siliconflow.cn/v1/embeddings"
EMBEDDING_MODEL = "BAAI/bge-m3"

# 切分参数
CHUNK_SIZE = 500  # 每块字符数
CHUNK_OVERLAP = 80  # 块间重叠

# ========== PDF 文本提取 ==========
def extract_pdf_text(pdf_path: str) -> str:
    """提取PDF全文文本"""
    text_parts = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as e:
        print(f"  ⚠️  PDF读取失败 {pdf_path}: {e}")
        return ""
    return "\n".join(text_parts)

def clean_text(text: str) -> str:
    """清洗文本"""
    # 合并多余空白
    text = re.sub(r'\s+', ' ', text)
    # 去掉页码、参考文献编号等噪声(简单版)
    text = re.sub(r'-\s*\d+\s*-', '', text)
    return text.strip()

# ========== 文本切分 ==========
def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """按字符数切分,带重叠;尽量在句号/换行处切断"""
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        if end >= text_len:
            chunks.append(text[start:].strip())
            break
        
        # 尝试在句号、问号、感叹号处切断
        cut_pos = -1
        for punct in ['。', '！', '？', '.', '\n']:
            pos = text.rfind(punct, start + chunk_size // 2, end)
            if pos > cut_pos:
                cut_pos = pos
        
        if cut_pos > 0:
            end = cut_pos + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
    
    return [c for c in chunks if len(c) > 30]  # 过滤太短的块

# ========== Embedding ==========
def get_embedding(text: str, retries: int = 3) -> List[float]:
    """调用硅基流动 API 获取 embedding"""
    headers = {
        "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": text,
        "encoding_format": "float"
    }
    
    for attempt in range(retries):
        try:
            resp = requests.post(EMBEDDING_API_URL, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["data"][0]["embedding"]
        except Exception as e:
            if attempt == retries - 1:
                print(f"  ⚠️  embedding失败: {e}")
                return []
            time.sleep(2 ** attempt)
    return []

def get_embeddings_batch(texts: List[str], batch_size: int = 16) -> List[List[float]]:
    """批量获取 embedding"""
    all_embeddings = []
    headers = {
        "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
        "Content-Type": "application/json"
    }
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        payload = {
            "model": EMBEDDING_MODEL,
            "input": batch,
            "encoding_format": "float"
        }
        try:
            resp = requests.post(EMBEDDING_API_URL, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            embs = [item["embedding"] for item in data["data"]]
            all_embeddings.extend(embs)
        except Exception as e:
            print(f"  ⚠️  批次{i}失败,逐条重试: {e}")
            for t in batch:
                emb = get_embedding(t)
                all_embeddings.append(emb if emb else [0.0] * VECTOR_SIZE)
        time.sleep(0.3)  # 限速保护
    
    return all_embeddings

# ========== Qdrant 操作 ==========
def init_collection(client: QdrantClient):
    """初始化集合(已存在则不重建)"""
    collections = client.get_collections().collections
    names = [c.name for c in collections]
    
    if COLLECTION_NAME in names:
        print(f"✓ Collection '{COLLECTION_NAME}' 已存在,跳过创建")
        return
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )
    print(f"✓ 创建 collection '{COLLECTION_NAME}' 成功")

def make_point_id(filename: str, chunk_idx: int) -> int:
    """根据文件名和chunk序号生成稳定的整数ID"""
    h = hashlib.md5(f"{filename}_{chunk_idx}".encode()).hexdigest()
    return int(h[:15], 16)

# ========== 主流程 ==========
def main():
    if not SILICONFLOW_API_KEY:
        print("❌ 请设置环境变量 SILICONFLOW_API_KEY")
        sys.exit(1)
    
    # 连接 Qdrant
    print(f"连接 Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    init_collection(client)
    
    # 找所有PDF
    docs_path = Path(DOCS_DIR)
    pdf_files = sorted(docs_path.glob("*.pdf"))
    
    if not pdf_files:
        print(f"❌ 在 {DOCS_DIR} 没找到PDF文件")
        sys.exit(1)
    
    print(f"\n找到 {len(pdf_files)} 个PDF文件\n")
    
    total_chunks = 0
    
    for pdf_path in pdf_files:
        filename = pdf_path.name
        print(f"📄 处理: {filename}")
        
        # 1. 提取文本
        raw_text = extract_pdf_text(str(pdf_path))
        if not raw_text:
            print(f"  ⚠️  跳过(无文本)")
            continue
        
        cleaned = clean_text(raw_text)
        print(f"  文本长度: {len(cleaned)} 字符")
        
        # 2. 切分
        chunks = split_text(cleaned)
        print(f"  切分为 {len(chunks)} 个 chunk")
        
        if not chunks:
            continue
        
        # 3. 向量化
        print(f"  向量化中...")
        embeddings = get_embeddings_batch(chunks)
        
        # 4. 入库
        points = []
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            if not emb or len(emb) != VECTOR_SIZE:
                continue
            points.append(PointStruct(
                id=make_point_id(filename, idx),
                vector=emb,
                payload={
                    "filename": filename,
                    "chunk_index": idx,
                    "text": chunk,
                    "char_count": len(chunk)
                }
            ))
        
        if points:
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            print(f"  ✓ 入库 {len(points)} 条")
            total_chunks += len(points)
        
        print()
    
    # 总结
    info = client.get_collection(COLLECTION_NAME)
    print(f"{'='*50}")
    print(f"✅ 完成!本次入库 {total_chunks} 个 chunk")
    print(f"   集合中现有总向量数: {info.points_count}")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()