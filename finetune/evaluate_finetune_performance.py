import numpy as np
import psycopg2
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# ===== 설정 =====
test_path = "C:/Users/ols11/mofa_chatbot/test_data.jsonl"

# 파인튜닝 전 모델
base_model_path = "jhgan/ko-sbert-sts"       # 허깅페이스 기본 모델 경로
base_model_name = "jhgan/ko-sbert-sts"             # embeddings 테이블에 저장된 model_name 값
db_info_base = dict(                         # 전 모델 DB 연결
    dbname="mofa_chatbot",
    user="postgres",
    password="3864",
    host="localhost",
    port="5432"
)

# 파인튜닝 후 모델
ft_model_path = "C:/Users/ols11/mofa_chatbot/ko-sbert-finetuned3"   # 파인튜닝된 모델 경로
ft_model_name = "ko-sbert-finetuned3"                               # embeddings 테이블 model_name 값
db_info_ft = dict(                                                 # 후 모델 DB 연결
    dbname="mofa_chatbot3",
    user="postgres",
    password="3864",
    host="localhost",
    port="5432"
)

# ===== DB 임베딩 불러오기 함수 =====
def load_db_embeddings(db_info, model_name):
    conn = psycopg2.connect(**db_info)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT e.chunk_id, e.embedding, d.chunk_text
    FROM embeddings e
    JOIN doc_chunks d ON e.chunk_id = d.chunk_id
    WHERE e.model_name = %s;
    """, (model_name,))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    chunk_ids, chunk_texts, chunk_embeddings = [], [], []
    for cid, emb_str, text in rows:
        emb = np.fromstring(emb_str.strip("[]"), sep=",")
        chunk_ids.append(cid)
        chunk_texts.append(text)
        chunk_embeddings.append(emb)
    return chunk_ids, chunk_texts, np.vstack(chunk_embeddings)

# ===== test 데이터 로드 =====
test_data = []
with open(test_path, encoding="utf-8") as f:
    for line in f:
        test_data.append(json.loads(line))

# ===== 전략1 평가 함수 =====
def evaluate_model(model_path, db_info, model_name, test_data, k=3):
    model = SentenceTransformer(model_path)
    chunk_ids, chunk_texts, chunk_embeddings = load_db_embeddings(db_info, model_name)

    recall_at_1, recall_at_k, mrr_total = 0, 0, 0

    for row in test_data:
        query = row["query"]
        gold_passage = row["passage"]

        # 1. Query로 검색
        query_emb = model.encode([query])
        sims = cosine_similarity(query_emb, chunk_embeddings)[0]
        top_k_idx = sims.argsort()[::-1][:k]

        # 2. Top-k chunk 각각과 gold_passage 유사도 비교
        gold_emb = model.encode([gold_passage])
        passage_sims = cosine_similarity(gold_emb, chunk_embeddings[top_k_idx])[0]

        # 3. Top-k 내에서 gold_passage와 가장 유사한 chunk 순위
        best_rank_in_k = passage_sims.argsort()[::-1][0] + 1  # 1-based index

        # 4. 지표 계산
        if best_rank_in_k == 1:
            recall_at_1 += 1
        if best_rank_in_k <= k:
            recall_at_k += 1
        mrr_total += 1 / best_rank_in_k

    n = len(test_data)
    return {
        "Recall@1": recall_at_1 / n,
        f"Recall@{k}": recall_at_k / n,
        "MRR": mrr_total / n
    }

# ===== 두 모델 평가 =====
results = []
results.append({
    "Model": base_model_name,
    **evaluate_model(base_model_path, db_info_base, base_model_name, test_data, k=3)
})
results.append({
    "Model": ft_model_name,
    **evaluate_model(ft_model_path, db_info_ft, ft_model_name, test_data, k=3)
})

# ===== 결과 표 출력 =====
df = pd.DataFrame(results)
print("\n=== 성능 비교 (전략1) ===")
print(df.to_string(index=False))
