import psycopg2
import json
from datetime import datetime

# ------------------ 위에서 만든 함수들 ------------------

def build_text_from_row(row_data):
    return f"""국가명: {row_data.get('한글국가명', '없음')} ({row_data.get('영문국가명', '없음')})
수도: {row_data.get('수도', '없음')}
인구: {row_data.get('인구', '없음')} {row_data.get('인구설명', '')}
면적: {row_data.get('면적', '없음')} {row_data.get('면적설명', '')}
언어: {row_data.get('언어', '없음')}
종교: {row_data.get('종교', '없음')}
민족: {row_data.get('민족', '없음')}
기후: {row_data.get('기후', '없음')}
건국: {row_data.get('건국', '없음')}
국가코드: {row_data.get('국가코드(ISO 2자리) ', '없음')}
""".strip()

def build_metadata_from_row(row_data, source_type="일반현황"):
    return {
        "국가명": row_data.get("한글국가명", None),
        "출처": source_type,
        "카테고리": "기본정보",
        "기타": {
            "영문국가명": row_data.get("영문국가명", None),
            "수도": row_data.get("수도", None),
            "인구": row_data.get("인구", None),
            "언어": row_data.get("언어", None),
            "종교": row_data.get("종교", None)
        }
    }

def split_into_chunks(text, max_tokens=500):
    if len(text) <= max_tokens:
        return [text]
    sentences = text.split('\n')
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_tokens:
            current += s + '\n'
        else:
            chunks.append(current.strip())
            current = s + '\n'
    if current:
        chunks.append(current.strip())
    return chunks

# ------------------ DB 연결 및 실행 ------------------

conn = psycopg2.connect(
    host="localhost",
    port="5432",
    dbname="mofa_chatbot",
    user="postgres",
    password="3864"  # 너 비밀번호로 바꿔!
)
cur = conn.cursor()

# raw_doc에서 전체 가져오기 (필요하면 WHERE절로 제한 가능)
cur.execute("SELECT doc_id, row_data FROM raw_doc")
rows = cur.fetchall()

for doc_id, row_data in rows:
    row_data = row_data if isinstance(row_data, dict) else json.loads(row_data)
    text = build_text_from_row(row_data)
    metadata = build_metadata_from_row(row_data)
    chunks = split_into_chunks(text)

    for i, chunk_text in enumerate(chunks):
        cur.execute(
            """
            INSERT INTO doc_chunks (doc_id, chunk_index, chunk_text, chunk_metadata)
            VALUES (%s, %s, %s, %s)
            """,
            (doc_id, i, chunk_text, json.dumps(metadata, ensure_ascii=False))
        )

    # 상태 테이블 업데이트
    cur.execute(
        """
        INSERT INTO doc_status (doc_id, is_chunked, chunked_at)
        VALUES (%s, TRUE, %s)
        ON CONFLICT (doc_id) DO UPDATE
        SET is_chunked = TRUE, chunked_at = EXCLUDED.chunked_at
        """,
        (doc_id, datetime.now())
    )

conn.commit()
cur.close()
conn.close()

print(" 청크 작업 완료 → doc_chunks에 저장됨")
