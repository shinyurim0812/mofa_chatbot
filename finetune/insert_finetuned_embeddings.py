from sentence_transformers import SentenceTransformer
import psycopg2
import datetime

#  1. 파인튜닝된 모델 경로 & 이름
model_path = "C:/Users/ols11/mofa_chatbot/ko-sbert-finetuned3"
model = SentenceTransformer(model_path)
model_name = "ko-sbert-finetuned3"

#  2. PostgreSQL 연결
conn = psycopg2.connect(
    dbname="mofa_chatbot3",
    user="postgres",
    password="3864",  # 실제 비밀번호
    host="localhost",
    port="5432"
)
cursor = conn.cursor()

#  3. 전체 청크 가져오기 (카테고리 제한 없음)
cursor.execute("""
SELECT chunk_id, chunk_text
FROM doc_chunks;
""")
chunks = cursor.fetchall()

#  4. 각 청크 임베딩 생성 후 저장
for chunk_id, chunk_text in chunks:
    embedding_vector = model.encode(chunk_text).tolist()
    created_at = datetime.datetime.now()

    # 벡터를 PostgreSQL vector 타입으로 저장
    embedding_str = "[" + ",".join(str(x) for x in embedding_vector) + "]"

    cursor.execute("""
        INSERT INTO embeddings (chunk_id, embedding, model_name, created_at)
        VALUES (%s, %s::vector, %s, %s)
    """, (chunk_id, embedding_str, model_name, created_at))

#  5. 커밋 및 종료
conn.commit()
cursor.close()
conn.close()

print(f" 총 {len(chunks)}개의 청크 임베딩을 '{model_name}' 모델로 저장 완료!")
