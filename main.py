# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from qa_service import get_llm_chain  # function trả về chain, không load model trực tiếp

app = FastAPI(title="Local LLaMA Chatbot")

llm_chain = None

@app.on_event("startup")
def startup_event():
    global llm_chain
    print("Đang load LLM chain, có thể mất vài phút...")
    llm_chain = get_llm_chain()
    print("LLM chain đã load xong!")

class QARequest(BaseModel):
    question: str
    
class Product(BaseModel):
    name: str
    price: str
    category: str


class QAResponse(BaseModel):
    answer: str
    products: List[Product] = []

@app.post("/ask", response_model=QAResponse)
def ask_question(req: QARequest):
    response = llm_chain.invoke({"query": req.question})

    # Xử lý câu trả lời
    answer = response.get("result", "")
    answer = answer.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()

    # Lấy TOP 3 sản phẩm
    products = []
    for doc in response.get("source_documents", []):
        meta = doc.metadata
        products.append(
            Product(
                name=meta.get("name", "Unknown"),
                price=str(meta.get("price", "N/A")),
                category=meta.get("category", "N/A")
            )
        )

    return QAResponse(answer=answer, products=products)
