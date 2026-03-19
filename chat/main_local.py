from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 初始化本地模型 (确保你已经执行过 ollama pull llama3.1)
llm = ChatOllama(
    model="llama3.1",
    temperature=0,      # 设为 0 确保回复最直接、不发散
    num_predict=10      # 这是 Ollama 对应 max_tokens 的参数，强制限制输出长度
)

# 2. 设定极简行为边界
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个极简助手。只回答核心答案，严禁任何解释、标点或礼貌用语。"),
    ("user", "{input}")
])

# 3. 构建链
chain = prompt | llm | StrOutputParser()

print("--- 本地极简模式运行中 ---")
try:
    # 即使问题很长，AI 也只会吐出核心答案
    question = "请问一加一等于几？"
    print(question)
    # 本地模型建议使用 invoke 拿到最终结果，或者 stream 查看流式输出
    response = chain.invoke({"input": question})
    
    print(f"结果: {response.strip()}") # strip() 用于去除可能存在的换行符
except Exception as e:
    print(f"❌ 错误: {e}\n请确保 Ollama 已启动且模型已拉取。")