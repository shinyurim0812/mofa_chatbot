import psycopg2
from sentence_transformers import SentenceTransformer
from datetime import datetime
import numpy as np

# 1. PostgreSQL 연결
conn = psycopg2.connect(
    host="localhost",
    port="5432",
    dbname="mofa_chatbot",
    user="postgres",
    password="3864"  
)
cur = conn.cursor()

# 2. 모델 로딩
model = SentenceTransformer('jhgan/ko-sbert-sts')

# 3. 아직 임베딩 안된 청크 가져오기
cur.execute("""
    SELECT chunk_id, chunk_text
    FROM doc_chunks
    WHERE chunk_id NOT IN (
        SELECT chunk_id FROM embeddings
    )
""")
rows = cur.fetchall()

# 4. 임베딩 및 저장
for chunk_id, text in rows:
    embedding = model.encode(text).tolist()  # numpy 배열 → list로 변환
    cur.execute("""
        INSERT INTO embeddings (chunk_id, embedding, model_name, created_at)
        VALUES (%s, %s, %s, %s)
    """, (
        chunk_id,
        embedding,
        'jhgan/ko-sbert-sts',
        datetime.now()
    ))

conn.commit()
cur.close()
conn.close()

print(" 임베딩 → DB 저장 완료")
