# prepare_vector.py
import json
import os
import sys
import io
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

vector_db_path = "vectorstore/db_faiss_hf"

def create_db_from_json(json_path="products.json"):
    try:
        # 1. Load JSON
        if not os.path.exists(json_path):
            print(f"Không tìm thấy file: {json_path}")
            return None
        
        with open(json_path, "r", encoding="utf-8") as f:
            products = json.load(f)
        
        print(f"Đã load {len(products)} sản phẩm từ JSON")

        # 2. Tạo Documents
        docs = []
        for item in products:
            content = (
                f"Danh mục: {item.get('category','')}\n"
                f"Tên sản phẩm: {item.get('name','')}\n"
                f"Mô tả: {item.get('description','')}\n"
                f"Màu sắc: {item.get('color','')}\n"
                f"Size: {', '.join(item.get('sized',[]))}\n"
                f"Giá: {item.get('price','')}\n"
                f"Discount: {item.get('discount','')}"
            )
            
            doc = Document(
                page_content=content,
                metadata={
                    "id": item.get("id",""),
                    "name": item.get("name",""),
                    "category": item.get("category",""),
                    "price": item.get("price",""),
                    "discount": item.get("discount","")
                }
            )
            docs.append(doc)
        
        print(f"Đã tạo {len(docs)} documents")

        # 3. Tạo HuggingFace Embeddings
        print("Đang tải embedding model...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={'device': 'cpu'}
        )
        print("Đã tải embedding model")

        # 4. Tạo FAISS DB
        print("Đang xây dựng FAISS vector database...")
        db = FAISS.from_documents(docs, embeddings)

        # 5. Lưu DB
        os.makedirs(os.path.dirname(vector_db_path), exist_ok=True)
        db.save_local(vector_db_path)
        print(f"Đã lưu vector database vào: {vector_db_path}")
        
        # 6. Test query nhanh
        print("\nTest query: 'Quần dài nữ'")
        results = db.similarity_search("Quần dài nữ", k=3)
        for i, doc in enumerate(results, 1):
            print(f"\n--- Kết quả {i} ---")
            print(f"Tên: {doc.metadata.get('name')}")
            print(f"Giá: {doc.metadata.get('price')}")
            print(f"Category: {doc.metadata.get('category')}")
        
        return db
    
    except Exception as e:
        print(f"Lỗi: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    print("=" * 50)
    print("TẠO VECTOR DATABASE VỚI HUGGINGFACE EMBEDDINGS")
    print("=" * 50)
    create_db_from_json()
