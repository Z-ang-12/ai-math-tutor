import os
from dotenv import load_dotenv
load_dotenv()
import requests
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool

# 1. 配置你的 DeepSeek API Key
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：未找到API Key！请检查 .env 文件。")

# 2. 城市坐标字典 (和之前一样)
CITY_COORDS = {
    "北京": (39.9042, 116.4074),
    "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644),
    "深圳": (22.5431, 114.0579),
    "杭州": (30.2741, 120.1551),
    "成都": (30.5728, 104.0668),
    "武汉": (30.5928, 114.3055),
    "南京": (32.0603, 118.7969),
    "西安": (34.3416, 108.9398),
    "重庆": (29.4316, 106.9123),
}

# 3. 定义天气查询工具 (和之前一样)
@tool
def get_weather(city: str) -> str:
    """
    查询指定城市的实时天气。
    输入应为城市中文名称，例如：'北京'、'上海'、'广州'。
    返回该城市的温度、风速和天气状况。
    """
    coords = CITY_COORDS.get(city)
    if coords is None:
        return f"抱歉，暂不支持查询 '{city}' 的天气。目前支持的城市有：{', '.join(CITY_COORDS.keys())}"

    lat, lon = coords

    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "current_weather": True,
        }
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        weather = data["current_weather"]
        temperature = weather["temperature"]
        windspeed = weather["windspeed"]
        weathercode = weather["weathercode"]

        weather_desc = {
            0: "晴天", 1: "少云", 2: "多云", 3: "阴天",
            45: "有雾", 61: "小雨", 63: "中雨", 80: "阵雨",
        }
        desc = weather_desc.get(weathercode, f"天气代码{weathercode}")

        return f"{city}当前天气：{desc}，温度 {temperature}°C，风速 {windspeed} km/h"

    except Exception as e:
        return f"查询天气失败：{str(e)}"

# 4. 创建 Agent
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0,
)

agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="你是一个天气助手，请用中文回答。",
)

# 5. 这就是我们的“记忆库”——一个存放所有对话消息的列表
chat_history = []

print("🧠 有记忆的天气Agent已启动！输入 '退出' 来结束对话。")
print("支持的城市：", ", ".join(CITY_COORDS.keys()))

# 6. 一个无限循环，让你可以一直和Agent聊天
while True:
    # 获取用户输入
    user_input = input("\n👤 你：")
    
    # 如果用户输入“退出”，就结束对话
    if user_input.lower() == "退出":
        print("👋 再见！")
        break
    
    # 把用户的消息添加到“记忆库”中
    chat_history.append({"role": "user", "content": user_input})

    # 调用Agent，传入包含所有历史的对话
    result = agent.invoke({"messages": chat_history})

    # 从结果中取出Agent的最后一条回复
    agent_response = result["messages"][-1].content

    # 把Agent的回复也添加到“记忆库”中
    chat_history.append({"role": "assistant", "content": agent_response})

    print(f"🤖 天气助手：{agent_response}")