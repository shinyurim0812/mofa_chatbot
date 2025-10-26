import json
import random
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# ==============================================
# 1. JSONL 파일 경로 설정 (10개 파일)
# ==============================================
jsonl_files = [
    "파인튜닝용_질문답변_경제.jsonl",
    "파인튜닝용_질문답변_기본정보.jsonl",
    "파인튜닝용_질문답변_여권민원서식.jsonl",
    "파인튜닝용_질문답변_여권사무대행기관.jsonl",
    "파인튜닝용_질문답변_여권수수료.jsonl",
    "파인튜닝용_질문답변_운전면허.jsonl",
    "파인튜닝용_질문답변_입국.jsonl",
    "파인튜닝용_질문답변_정치.jsonl",
    "파인튜닝용_질문답변_해외안전 FAQ.jsonl",
    "파인튜닝용_질문답변_현지연락처.jsonl"
]

# ==============================================
# 2. 모든 JSONL 로드 & 합치기
# ==============================================
all_data = []
for file in jsonl_files:
    with open(file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue  # 빈 줄 무시
            try:
                data = json.loads(line)  # 한 줄씩 안전하게 읽기
                all_data.append(data)
            except json.JSONDecodeError as e:
                print(f"[경고] {file}에서 JSON 파싱 실패: {e}")
                continue

print(f"총 데이터 개수: {len(all_data)}")

# ==============================================
# 3. 랜덤 셔플 & train/test 분리
# ==============================================
random.shuffle(all_data)  # false negative 방지 & 데이터 골고루 섞기
train_ratio = 0.9
train_size = int(len(all_data) * train_ratio)
train_data = all_data[:train_size]
test_data = all_data[train_size:]

print(f"Train: {len(train_data)}, Test: {len(test_data)})")

# ==============================================
# 4. Sentence-BERT 학습 데이터 변환
# ==============================================
train_examples = []
for row in train_data:
    if "query" in row and "passage" in row:
        train_examples.append(InputExample(texts=[row["query"], row["passage"]]))
    else:
        print(f"[경고] 데이터에 query 또는 passage 없음 → 건너뜀: {row}")

# ==============================================
# 5. 모델 로딩
# ==============================================
model = SentenceTransformer("jhgan/ko-sbert-sts")

# ==============================================
# 6. DataLoader 생성
# ==============================================
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)

# ==============================================
# 7. 손실 함수: MultipleNegativesRankingLoss
# ==============================================
train_loss = losses.MultipleNegativesRankingLoss(model)

# ==============================================
# 8. 파인튜닝 실행
# ==============================================
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=3,                 # 데이터 양에 맞게 조절
    warmup_steps=100,         # 학습 안정화를 위한 워밍업
    output_path="./ko-sbert-finetuned3"
)

print("파인튜닝 완료! 모델이 './ko-sbert-finetuned3'에 저장되었습니다.")

# ==============================================
# 9. 테스트 예시 (학습 후 임베딩 확인)
# ==============================================
query = "우루과이의 정부 형태는 어떻게 되나요?"
query_emb = model.encode(query)
print(f"Query 임베딩 차원: {len(query_emb)}")
