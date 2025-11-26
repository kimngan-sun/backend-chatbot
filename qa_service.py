# qa_services.py
from langchain_classic.prompts import PromptTemplate
from langchain_community.llms import CTransformers
from langchain_classic.chains import RetrievalQA
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

MODEL_FILE = r"F:\DA\model\vinallama-7b-chat_q5_0.gguf"
VECTOR_DB_PATH = "vectorstore/db_faiss_hf"

def get_llm_chain():
    # Load vector DB
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={'device': 'cpu'}
    )
    db = FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)

    # Load LLaMA model
    llm = CTransformers(
        model=MODEL_FILE,
        model_type='llama',
        config={
            "max_new_tokens": 512,
            "temperature": 0.01,
            "context_length": 4096,
            "stop": ["<|im_end|>", "<|im_start|>", "Hỏi:", "\n\n\n"],
        },
    )

    # Tạo prompt
    template = """<|im_start|>system
Bạn là trợ lý tư vấn thời trang chuyên nghiệp...
<|im_end|>
<|im_start|>user
THÔNG TIN SẢN PHẨM:
{context}

CÂU HỎI CỦA KHÁCH HÀNG: {question}
<|im_end|>
<|im_start|>assistant
"""
    prompt = PromptTemplate(template=template, input_variables=['context', 'question'])

    # Tạo QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',
        retriever=db.as_retriever(search_kwargs={'k': 3}),
        return_source_documents=True,
        chain_type_kwargs={'prompt': prompt}
    )
    return qa_chain

# Hàm trả lời câu hỏi
def answer_question(question):
    chain = get_llm_chain()
    response = chain.invoke({'query': question})

    # Câu trả lời
    result = response.get('result', '')
    result = (
        result.replace('<|im_end|>', '')
              .replace('<|im_start|>', '')
              .strip()
    )

    # Lấy danh sách 3 sản phẩm giống nhất
    products = []
    for doc in response.get("source_documents", []):
        meta = doc.metadata
        products.append({
            "name": meta.get("name", "Unknown"),
            "price": meta.get("price", "N/A"),
            "category": meta.get("category", "N/A")
        })

    return {
        "answer": result,
        "products": products 
    }

