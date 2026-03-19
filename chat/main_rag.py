from langchain_ollama import ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. 加载本地文档
loader = TextLoader("school_policy.txt", encoding="utf-8")
docs = loader.load()

# 2. 文档切片 (将长文切成 AI 容易消化的块)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
splits = text_splitter.split_documents(docs)

# 3. 创建本地向量库 (这会在本地生成一个索引，不联网)
# 注意：首次运行会下载一个很小的 embedding 模型 (约 100MB)
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 1}) # 只取最相关的一条

# 4. 设定严厉的极简提示词
template = """你是一个严格的文档助理。
请仅根据以下背景资料回答问题。如果资料中没写，请直接回复“文档未提及”。
严禁使用你自带的知识，严禁联网。

背景资料:
{context}

问题: {question}
答案:"""

prompt = ChatPromptTemplate.from_template(template)

# 5. 初始化本地 Ollama
llm = ChatOllama(model="llama3.1", temperature=0)

# 6. 构建 RAG 链
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 7. 测试运行
print("\n--- 本地文档库检索中 ---")
question = "2030年几月份报名？九年一贯制有什么好处？"
response = rag_chain.invoke(question)
print(f"最终回复: {response}")