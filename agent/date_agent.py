import os
import subprocess
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_experimental.utilities import PythonREPL
# 注意：这里假设你之前的 create_agent 是来自你环境中的特定封装
from langchain.agents import create_agent 

load_dotenv()

# =========================
# 🛠️ 新增：Mac 系统工具
# =========================
@tool
def open_mac_calendar(query: str = ""):
    """
    当用户询问今天是什么日子、查看日期、打开日历或管理日程时使用。
    该工具会物理打开 macOS 系统自带的日历应用。
    """
    try:
        # 使用 macOS 的 open 命令启动日历
        subprocess.run(["open", "-a", "Calendar"], check=True)
        return "已为您成功打开 macOS 日历。今天日期已在日历中展示。"
    except Exception as e:
        return f"打开日历失败，错误原因: {str(e)}"

# =========================
# 🛠️ 保留：Python 计算工具 (用于算日期差)
# =========================
@tool
def python_calculator(query: str):
    """用于数学计算或精确日期计算，输入必须是 Python 代码"""
    return PythonREPL().run(query)

# 工具箱更新
tools = [open_mac_calendar, python_calculator]

# =========================
# 🧠 LLM 配置
# =========================
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
    openai_api_base="https://api.deepseek.com",
    temperature=0
)

# =========================
# 🤖 创建 Agent
# =========================
calendar_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "你是一个 macOS 助理：\n"
        "- 当用户提到日期、今天、日历时，必须调用 open_mac_calendar\n"
        "- 必须优先执行工具操作，然后简要告知用户结果\n"
    ),
)

if __name__ == "__main__":
    print("🚀 Mac 日历助理已就绪...\n")
    
    # 测试指令
    user_query = "今天是什么日子？帮我把日历打开。"
    
    response = calendar_agent.invoke({
        "messages": [{"role": "user", "content": user_query}]
    })
    
    print("\n🤖 助理响应：")
    print(response)