
import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer
import numpy as np

PG = dict(host="localhost", dbname="mofa_chatbot3", user="postgres", password="3864")
MODEL = "ko-sbert-finetuned3"

CATEGORY_MAPPING = {
    "해외 기본 정보": ["기본정보"],
    "해외 경제 정보": ["경제"],
    "해외 정치 정보": ["정치"],
    "해외 안전 정보": ["해외안전 FAQ", "현지연락처"],
    "국제면허증": ["운전면허"],
    "여권": ["여권수수료", "여권민원서식", "입국", "여권사무대행기관"],
}

def vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in v.tolist()) + "]"

def fetch(sql, params=None):
    with psycopg2.connect(**PG) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, params or [])
        return cur.fetchall()

# ===== 테스트 입력 =====
question = "헝가리에서 한국은 운전면허 상호인정체결했나요?"
ui_selected = ["국제면허증"]  # 정확 일치

cats = sorted(set(sum((CATEGORY_MAPPING[c] for c in ui_selected), [])))  # ['운전면허']

# 쿼리 임베딩 → 리터럴
model = SentenceTransformer(MODEL)
qvec = model.encode([question], normalize_embeddings=True)[0]
qvec_lit = vec_literal(qvec)

# (선택) 진단
diag = fetch("""
    SELECT COUNT(*) AS n
    FROM doc_chunks c JOIN embeddings e ON e.chunk_id = c.chunk_id
    WHERE c.category = ANY(%s) AND e.model_name = %s
""", [cats, MODEL])[0]["n"]
print(f"[Diagnostics] candidates in cat+model = {diag}")

# == 핵심: 먼저 카테고리로 후보를 좁힌 서브쿼리 ==
sql = f"""
    SELECT
      t.chunk_id, t.doc_id, t.chunk_index, t.category, t.chunk_text,
      (t.embedding <=> '{qvec_lit}') AS distance
    FROM (
        SELECT c.chunk_id, c.doc_id, c.chunk_index, c.category, c.chunk_text, e.embedding
        FROM doc_chunks c
        JOIN embeddings e ON e.chunk_id = c.chunk_id
        WHERE c.category = ANY(%s)
          AND e.model_name = %s
    ) AS t
    ORDER BY t.embedding <=> '{qvec_lit}'
    LIMIT 3
"""
rows = fetch(sql, [cats, MODEL])
print("len(rows) =", len(rows))

for i, r in enumerate(rows, 1):
    sim = 1.0 - float(r["distance"])
    print(f"\n[{i}] cat={r['category']}  sim={sim:.4f}  (doc={r['doc_id']}, chunk={r['chunk_id']}, idx={r['chunk_index']})")
    print((r["chunk_text"] or "").encode("utf-8","replace").decode())
