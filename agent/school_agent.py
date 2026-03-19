import os
from dotenv import load_dotenv

# ✅ LangChain 1.x 核心
from langchain.agents import create_agent
from langchain_core.tools import tool

# ✅ LLM
from langchain_openai import ChatOpenAI

# ✅ 向量库
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ✅ Python REPL（可能在 experimental 或 community）
try:
    from langchain_experimental.utilities import PythonREPL
except ImportError:
    from langchain_community.utilities import PythonREPL


load_dotenv()

# =========================
# 1️⃣ 向量数据库（本地知识库）
# =========================
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="./my_vector_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever()

# ✅ 替代 create_retriever_tool（手动封装）
@tool
def school_policy_search(query: str) -> str:
    """用于查询天津小学入学政策、报名时间、学区要求等信息"""
    docs = retriever.invoke(query)

    if not docs:
        return "未找到相关政策信息"

    return "\n\n".join([doc.page_content[:500] for doc in docs])


# =========================
# 2️⃣ Python 计算工具
# =========================
@tool
def python_calculator(query: str):
    """用于数学计算，输入必须是 Python 代码"""
    return PythonREPL().run(query)


tools = [school_policy_search, python_calculator]

# =========================
# 3️⃣ LLM（DeepSeek）
# =========================
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0
)

# =========================
# 4️⃣ 创建 Agent（LangChain 1.x）
# =========================
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "你是一个智能助手：\n"
        "- 涉及【学校政策】必须使用 school_policy_search\n"
        "- 涉及【数学计算】必须使用 python_calculator\n"
        "- 必须优先使用工具，不要自己编造答案\n"
    ),
)

# =========================
# 5️⃣ 运行
# =========================
if __name__ == "__main__":
    print("🚀 Agent 启动成功\n")

    query = "2030年天津小学几月份报名？再计算一下从2026年3月到那时有多少个月？"

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": query}
        ]
    })

    print("\n🧠 Agent 回复：\n")
    print(response)