# rag_pipeline.py
from sentence_transformers import SentenceTransformer
import psycopg2
from openai import OpenAI
import os
import json

# 🔸 추가: 임계값 체크용
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ========== 설정 ==========
OPENAI_MODEL = "gpt-3.5-turbo"  # 필요 시 gpt-4o(-mini) 등으로 교체

PG_DSN = {
    "host": "localhost",
    "dbname": "mofa_chatbot3",
    "user": "postgres",
    "password": "3864",
}

#  추가: 코사인 유사도 임계값 (원하면 조절)
SIM_THRESHOLD = 0.25


MODEL_PATH = "ko-sbert-finetuned3"
model = SentenceTransformer(MODEL_PATH)

client = OpenAI(api_key="")    # 자신의 키를 입력하세요.


def _fetch_top3_chunks(query_embedding):
    conn = psycopg2.connect(**PG_DSN)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT dc.chunk_text, dc.chunk_metadata
        FROM embeddings e
        JOIN doc_chunks dc ON e.chunk_id = dc.chunk_id
        WHERE dc.chunk_metadata->>'카테고리' != '공지사항'
        ORDER BY e.embedding <#> %s::vector
        LIMIT 3
        """,
        (query_embedding,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def generate_answer(user_query, category=None):

    if category == ["공지사항"]:
        conn = psycopg2.connect(
            host="localhost", dbname="mofa_chatbot3", user="postgres", password="3864"
        )
        cur = conn.cursor()

        cur.execute(
            """
            SELECT 
                chunk_metadata->'기타'->>'제목' AS 제목,
                chunk_metadata->'기타'->>'작성일' AS 작성일,
                chunk_metadata->'기타'->>'첨부파일' AS url
            FROM doc_chunks
            WHERE category = '공지사항'
              AND chunk_index = 0
            ORDER BY (chunk_metadata->'기타'->>'작성일')::date DESC
            LIMIT 5
            """
        )

        rows = cur.fetchall()
        cur.close()
        conn.close()

        if rows:
            notices = []
            for 제목, 작성일, url in rows:
                notices.append({"제목": 제목, "작성일": 작성일, "url": url or "#"})
            return notices
        else:
            return []

    # 2) 쿼리 임베딩
    query_embedding = model.encode(user_query).tolist()

    # 3) 동일 조건으로 Top-3 청크 조회
    rows = _fetch_top3_chunks(query_embedding)

    #  추가: 로컬 코사인 재검증(임계값 적용)
    if not rows:
        return "죄송합니다. 해당 DB에 관련 정보를 찾을 수 없습니다.(찾은 행이 아예 없습니다.)"
    top_texts = [t for (t, _m) in rows]
    qvec = np.array(query_embedding).reshape(1, -1)
    cvecs = model.encode(top_texts)
    sims = cosine_similarity(qvec, cvecs)[0]
    if float(np.max(sims)) < SIM_THRESHOLD:
        return "죄송합니다. 해당 DB에 관련 정보를 찾을 수 없습니다."

    # 5) 컨텍스트 구성 (그대로 전달)
    context_items = []
    for i, (text, meta) in enumerate(rows, 1):
        meta_str = json.dumps(meta, ensure_ascii=False) if not isinstance(meta, str) else meta
        context_items.append(f"-----\n본문:\n{text}\n메타데이터:\n{meta_str}")
    context = "\n".join(context_items)

    # 6) LLM 호출 (문서에 없으면 미답)
    system = (

    """
    당신은 외교부 RAG 챗봇입니다. 반드시 다음을 지켜서 정중히 말하세요.

    오직 CONTEXT의 내용만 사용합니다. 외부 지식·추정·상상 금지.
    

    """
    )
    user = f"{context}\n\n질문: {user_query}\n\n정답:"

    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"❗GPT 응답 중 오류가 발생했습니다: {str(e)}"
