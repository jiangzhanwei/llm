import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. 增加 max_tokens 硬件级限制（比如只允许返回 10 个 token）
llm = ChatOpenAI(
    model='deepseek-chat', 
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"), 
    openai_api_base='https://api.deepseek.com',
    max_tokens=10,  # 强制硬限制，防止 AI 话痨
    temperature=0   # 设置为 0，让 AI 更加死板、直接，减少发散
)

# 2. 使用 System Prompt 设定行为边界
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个极简助手。只回答核心答案，严禁任何解释、标点或礼貌用语。"),
    ("user", "{input}")
])

chain = prompt | llm | StrOutputParser()

print("--- 极简模式运行中 ---")
try:
    # 测试：即使问得很啰嗦，AI 也会被约束在最简回复
    question = "请问一加一等于几？"
    print(question)
    response = chain.invoke({"input": question})
    print(f"结果: {response}") # 预期输出: 2
except Exception as e:
    print(f"❌ 错误: {e}")