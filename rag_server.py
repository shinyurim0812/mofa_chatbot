from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List
from fastapi.middleware.cors import CORSMiddleware
from rag_pipeline import (
    generate_answer,
)  

app = FastAPI()

#  CORS 허용 (Streamlit에서 요청 가능하도록)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


#  요청 바디 정의
class QueryRequest(BaseModel):
    query: str
    category: Optional[List[str]] = None


#  일반 RAG용 엔드포인트
@app.post("/rag")
def rag_handler(req: QueryRequest):
    result = generate_answer(req.query, req.category)
    return {"answer": result}


#  공지사항 전용 엔드포인트 (Streamlit용)
@app.get("/notice")
def notice_handler():
    result = generate_answer("공지사항 요청", category=["공지사항"])
    return {"answer": result}



