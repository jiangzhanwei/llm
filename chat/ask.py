from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import os
import logging

# 1. 禁用 Hugging Face 联网和 Tokenizers 并行警告
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 2. 屏蔽冗余的日志输出
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)

# 配置路径（必须与 ingest.py 一致）
DB_PATH = "./my_vector_db"

def main():
    # 1. 直接加载本地已有的向量库 (秒开)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 2. 设定极简提示词
    template = """你是一个严格的文档助手。仅根据背景资料回答。
资料未提及则回复“文档未提及”。

背景资料:
{context}

问题: {question}
答案:"""
    prompt = ChatPromptTemplate.from_template(template)

    # 3. 初始化本地模型
    llm = ChatOllama(model="llama3.1", temperature=0, num_predict=50)

    # 4. 构建 RAG 链
    rag_chain = (
        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)), 
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 5. 循环提问模式
    print("✨ 已连接本地知识库！(输入 'exit' 退出)")
    while True:
        query = input("\n👤 提问: ")
        if query.lower() in ['exit', 'quit', '退出']:
            break
        
        print("🤖 AI: ", end="")
        for chunk in rag_chain.stream(query):
            print(chunk, end="", flush=True)
        print()

if __name__ == "__main__":
    main()