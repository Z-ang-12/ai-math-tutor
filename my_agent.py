import os
from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool

# 1. 把你的API Key填在这里
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：未找到API Key！请检查 .env 文件。")

@tool
def calculator(expression: str) -> str:
    """计算数学表达式，输入如 25*0.85"""
    try:
        return str(eval(expression))
    except:
        return "计算错误"

# 2. 初始化DeepSeek模型
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0
)

# 3. 创建Agent，给它装上计算器工具
agent = create_agent(
    model=llm,
    tools=[calculator],
    system_prompt="你是一个数学助手。用户用中文提问时，用中文回答。"
)

# 4. 向Agent提问
result = agent.invoke({"messages": [{"role": "user", "content": "帮我算一下，25乘以0.85等于多少？"}]})

# 5. 打印结果
print(result["messages"][-1].content)