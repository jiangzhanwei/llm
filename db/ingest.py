import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. 配置路径
DOC_PATH = "school_policy.txt"
DB_PATH = "./my_vector_db"

def create_vector_db():
    print("🚀 开始处理文档...")
    # 加载文档
    loader = TextLoader(DOC_PATH, encoding="utf-8")
    docs = loader.load()

    # 切片
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    splits = text_splitter.split_documents(docs)

    # 计算向量并持久化存储到磁盘
    print(f"🧬 正在计算向量并存储至 {DB_PATH}...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 如果已存在旧数据库，Chroma 会自动合并或你可以先手动删除该文件夹
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    print("✅ 向量库构建完成！")

if __name__ == "__main__":
    create_vector_db()