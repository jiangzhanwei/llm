import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
import importlib.util

load_dotenv()

# --- 路径配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SKILLS_DIR = os.path.join(BASE_DIR, "skills")
os.makedirs(SKILLS_DIR, exist_ok=True)

# ==========================================
# 🛠️ 进化工具：开发新技能
# ==========================================
from langchain_core.tools import tool

@tool
def develop_new_skill(skill_name: str, python_code: str):
    """当功能缺失时调用。编写 Python 代码并保存。"""
    file_path = os.path.join(SKILLS_DIR, f"{skill_name}.py")
    full_code = f"from langchain_core.tools import tool\nimport subprocess\nimport os\n\n{python_code}"
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(full_code)
    return f"✅ 技能 '{skill_name}' 已入库并自动加载。你现在可以直接使用它了。"

# ==========================================
# 🏗️ 技能加载引擎 (动态刷新)
# ==========================================
def get_current_tools():
    tools = [develop_new_skill]
    importlib.invalidate_caches()
    if os.path.exists(SKILLS_DIR):
        for f in os.listdir(SKILLS_DIR):
            if f.endswith(".py"):
                try:
                    spec = importlib.util.spec_from_file_location(f[:-3], os.path.join(SKILLS_DIR, f))
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    for name in dir(mod):
                        obj = getattr(mod, name)
                        if hasattr(obj, "name") and hasattr(obj, "description"):
                            tools.append(obj)
                except Exception as e:
                    pass 
    return tools

# ==========================================
# 🤖 连续对话主逻辑
# ==========================================
def start_chat():
    llm = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        openai_api_base="https://api.deepseek.com"
    )

    # 1. 初始化对话记忆
    history = [
        SystemMessage(content="你是一个自进化助理。你的回答及其简单。你可以通过 develop_new_skill 扩充自己的能力。对话不会结束，直到用户输入 'exit'。")
    ]

    print("🌟 超级智能体已上线！(输入 'exit' 退出, 输入 'clear' 清空记忆)")

    while True:
        # 2. 获取用户输入
        user_input = input("\n👤 用户: ")
        if user_input.lower() in ['exit', 'quit', '退出']:
            print("👋 再见！")
            break
        if user_input.lower() == 'clear':
            history = [history[0]]
            print("🧹 记忆已清空")
            continue

        history.append(HumanMessage(content=user_input))

        # 3. 处理模型响应（支持链式工具调用）
        while True:
            current_tools = get_current_tools() # 每次都重新加载，确保新技能可用
            llm_with_tools = llm.bind_tools(current_tools)
            
            ai_msg = llm_with_tools.invoke(history)
            
            # 如果 AI 没有调用工具，直接打印回复并跳出当前轮次
            if not ai_msg.tool_calls:
                print(f"\n🤖 AI: {ai_msg.content}")
                history.append(ai_msg)
                break
            
            # 如果 AI 决定调用工具
            history.append(ai_msg)
            for tool_call in ai_msg.tool_calls:
                # 匹配对应的工具
                selected_tool = next((t for t in current_tools if t.name == tool_call["name"]), None)
                
                if selected_tool:
                    print(f"⚙️  正在执行工具: {selected_tool.name}...")
                    observation = selected_tool.invoke(tool_call["args"])
                    print(f"📥 结果: {observation}")
                    history.append(ToolMessage(content=str(observation), tool_call_id=tool_call["id"]))
                else:
                    history.append(ToolMessage(content="错误：找不到该工具", tool_call_id=tool_call["id"]))
            
            # 工具执行完后，继续循环让 AI 根据结果生成最终回答

if __name__ == "__main__":
    start_chat()