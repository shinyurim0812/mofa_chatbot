import pandas as pd 
import psycopg2
import json
from datetime import datetime

# PostgreSQL 연결
conn = psycopg2.connect(
    host="localhost",
    port="5432",
    dbname="mofa_chatbot",  # 네가 만든 DB 이름
    user="postgres",        # 기본 사용자
    password="3864"         # 실제 비밀번호 입력
)
cur = conn.cursor()

# CSV 파일 경로 및 출처 구분
csv_path = "C:/Users/ols11/Downloads/외교부_국가별 운전면허 상호인정 현황_20220228 (2).csv"
source_type = "운전면허상호인정"

# CSV 파일 읽기
df = pd.read_csv(csv_path, encoding="utf-8-sig")

# 행 단위로 삽입
for _, row in df.iterrows():
    row_clean = row.where(pd.notnull(row), None).to_dict()  # NaN → None (JSON null)
    cur.execute(
        """
        INSERT INTO raw_doc (source_type, source_file, row_data, raw_created_at)
        VALUES (%s, %s, %s::jsonb, %s)
        """,
        (
            source_type,
            csv_path,
            json.dumps(row_clean, ensure_ascii=False),
            datetime.now()
        )
    )

# 커밋 및 종료
conn.commit()
cur.close()
conn.close()

print(" CSV → raw_doc 저장 완료 (NaN → null)")
