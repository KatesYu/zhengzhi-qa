"""
思政领域知识图谱抽取脚本
功能:从 Qdrant 读取 chunk -> DeepSeek 抽取三元组 -> 写入 Neo4j
"""
import os
import sys
import time
import json
import argparse
from typing import List, Dict, Optional

import requests
from tqdm import tqdm
from qdrant_client import QdrantClient
from neo4j import GraphDatabase

# ========== 配置 ==========
QDRANT_HOST = "zhengzhi-qdrant"
QDRANT_PORT = 6333
COLLECTION_NAME = "zhengzhi"

NEO4J_URI = "bolt://zhengzhi-neo4j:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "Zhengzhi2026"  # 如果你改过密码记得改这里

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"

# 允许的实体类型和关系类型(约束 LLM 输出,防止图谱混乱)
ENTITY_TYPES = ["理论", "人物", "著作", "概念", "事件", "政策", "组织", "方法"]
RELATION_TYPES = ["提出", "包含", "影响", "引用", "批判", "属于", "发生于", "主张", "应用于", "源于"]

# ========== Prompt 模板 ==========
EXTRACT_PROMPT = """你是思政领域的知识抽取专家。请从下面给定的文本中抽取知识三元组。

【抽取规则】
1. 实体类型必须是以下之一:{entity_types}
2. 关系类型必须是以下之一:{relation_types}
3. 实体名称要规范化、简洁(如"马克思主义中国化"不写成"中国化的马克思主义思想体系")
4. 只抽取文本中明确表述的关系,不要推测或编造
5. 跳过过于宽泛的关系(如"事物-属于-范畴")
6. 一个文本片段最多抽取 8 个高质量三元组,宁缺毋滥
7. 实体名称不要包含书名号、引号等符号

【输出格式】
严格输出 JSON,不要任何解释文字、markdown 标记。格式如下:
{{
  "triples": [
    {{"head": "实体1", "head_type": "类型", "relation": "关系", "tail": "实体2", "tail_type": "类型"}}
  ]
}}

如果文本中没有可抽取的有效三元组,返回 {{"triples": []}}

【待抽取文本】
{text}

【输出】
"""

# ========== DeepSeek 调用 ==========
def call_deepseek(text: str, retries: int = 3) -> Optional[List[Dict]]:
    prompt = EXTRACT_PROMPT.format(
        entity_types="/".join(ENTITY_TYPES),
        relation_types="/".join(RELATION_TYPES),
        text=text
    )
    
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "max_tokens": 2000,
    }
    
    for attempt in range(retries):
        try:
            resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
            return data.get("triples", [])
        except json.JSONDecodeError as e:
            print(f"  ⚠️ JSON 解析失败 (尝试 {attempt+1}/{retries})")
        except Exception as e:
            print(f"  ⚠️ API 调用失败 (尝试 {attempt+1}/{retries}): {e}")
            time.sleep(2 ** attempt)
    return None

# ========== Neo4j 写入 ==========
class Neo4jWriter:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def init_constraints(self):
        """创建唯一约束,加速 MERGE"""
        with self.driver.session() as session:
            session.run("""
                CREATE CONSTRAINT entity_name IF NOT EXISTS
                FOR (n:Entity) REQUIRE n.name IS UNIQUE
            """)
    
    def write_triples(self, triples: List[Dict], source_file: str, chunk_id: int):
        """写入三元组到 Neo4j"""
        valid_count = 0
        with self.driver.session() as session:
            for t in triples:
                # 数据校验
                head = str(t.get("head", "")).strip()
                tail = str(t.get("tail", "")).strip()
                relation = str(t.get("relation", "")).strip()
                head_type = str(t.get("head_type", "概念")).strip()
                tail_type = str(t.get("tail_type", "概念")).strip()
                
                if not (head and tail and relation):
                    continue
                if head_type not in ENTITY_TYPES or tail_type not in ENTITY_TYPES:
                    continue
                if relation not in RELATION_TYPES:
                    continue
                if head == tail:
                    continue
                
                # 写入(MERGE 自动去重)
                cypher = """
                MERGE (h:Entity {name: $head})
                  ON CREATE SET h.type = $head_type, h.created_at = timestamp()
                MERGE (t:Entity {name: $tail})
                  ON CREATE SET t.type = $tail_type, t.created_at = timestamp()
                MERGE (h)-[r:RELATION {type: $relation}]->(t)
                  ON CREATE SET r.sources = [$source]
                  ON MATCH SET r.sources = 
                    CASE WHEN $source IN r.sources 
                         THEN r.sources 
                         ELSE r.sources + $source END
                """
                session.run(cypher, head=head, tail=tail, head_type=head_type,
                           tail_type=tail_type, relation=relation,
                           source=f"{source_file}#chunk{chunk_id}")
                valid_count += 1
        return valid_count

# ========== 主流程 ==========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, 
                        help="只处理前N个chunk(0=全部),用于测试")
    parser.add_argument("--offset", type=int, default=0,
                        help="跳过前N个chunk")
    args = parser.parse_args()
    
    if not DEEPSEEK_API_KEY:
        print("❌ 请设置 DEEPSEEK_API_KEY")
        sys.exit(1)
    
    # 1. 连接 Qdrant 读 chunks
    print(f"连接 Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    qclient = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    info = qclient.get_collection(COLLECTION_NAME)
    total = info.points_count
    print(f"集合点数: {total}")
    
    # 2. 连接 Neo4j
    print(f"连接 Neo4j: {NEO4J_URI}")
    writer = Neo4jWriter(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    writer.init_constraints()
    
    # 3. 滚动读取 chunks
    all_chunks = []
    offset = None
    while True:
        points, offset = qclient.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        all_chunks.extend(points)
        if offset is None:
            break
    print(f"读取到 {len(all_chunks)} 个 chunk")
    
    # 应用 offset/limit
    chunks_to_process = all_chunks[args.offset:]
    if args.limit > 0:
        chunks_to_process = chunks_to_process[:args.limit]
    print(f"本次处理 {len(chunks_to_process)} 个 chunk\n")
    
    # 4. 逐个抽取
    total_triples = 0
    success = 0
    failed = 0
    
    pbar = tqdm(chunks_to_process, desc="抽取中")
    for point in pbar:
        text = point.payload.get("text", "")
        filename = point.payload.get("filename", "unknown")
        chunk_idx = point.payload.get("chunk_index", 0)
        
        if len(text) < 50:
            continue
        
        triples = call_deepseek(text)
        if triples is None:
            failed += 1
            continue
        
        if triples:
            n = writer.write_triples(triples, filename, chunk_idx)
            total_triples += n
            success += 1
        
        pbar.set_postfix({
            "三元组": total_triples, 
            "成功": success, 
            "失败": failed
        })
        time.sleep(0.3)  # 防限流
    
    writer.close()
    print(f"\n{'='*50}")
    print(f"✅ 完成!")
    print(f"   成功 chunk: {success}")
    print(f"   失败 chunk: {failed}")
    print(f"   写入三元组: {total_triples}")
    print(f"{'='*50}")
    print(f"\n👉 Neo4j 浏览器查看: http://192.168.31.66:7474")
    print(f"   登录后执行: MATCH (n) RETURN n LIMIT 100")

if __name__ == "__main__":
    main()