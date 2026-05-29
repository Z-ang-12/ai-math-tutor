import os
from dotenv import load_dotenv
load_dotenv()
import requests
import json
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool

# ==================== 1. 配置你的 DeepSeek API Key ====================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：未找到API Key！请检查 .env 文件。")

# ==================== 2. 城市字典 ====================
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

CITY_FOOD = {
    "北京": "烤鸭",
    "上海": "小笼包",
    "广州": "肠粉",
}

# ==================== 3. 定义天气查询工具 ====================
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气"""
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
    


@tool
def get_food_recommendation(city: str) -> str:
    """查询指定城市的美食。输入应为城市中文名称，例如：'北京'、'上海'。"""
    food = CITY_FOOD.get(city)
    if food is None:
        return f"抱歉，暂不支持查询 '{city}' 的美食。目前支持的城市有：{', '.join(CITY_FOOD.keys())}"
    return f"{city}的特色美食是：{food}。"

# ==================== 4. 创建 Agent ====================
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0,
)

agent = create_agent(
    model=llm,
    tools=[get_weather, get_food_recommendation],
    system_prompt="你是一个生活助手，可以查询天气和美食，请用中文回答。",
)

# ==================== 5. 带文件存储的记忆功能 ====================
HISTORY_FILE = "chat_history.json"

# 从文件加载历史记录
def load_history():
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        # 第一次运行时没有文件，返回空列表
        return []

# 把历史记录保存到文件
def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# 程序启动时，加载之前的对话历史
chat_history = load_history()
print(f"📂 已加载 {len(chat_history) // 2} 轮历史对话")

print("🧠 永久记忆天气Agent已启动！输入 '退出' 来结束对话。")
print("支持的城市：", ", ".join(CITY_COORDS.keys()))

# ==================== 6. 主循环 ====================
while True:
    user_input = input("\n👤 你：")

    if user_input.lower() == "退出":
        # 退出前把当前对话保存到文件
        save_history(chat_history)
        print(f"💾 对话已保存。再见！")
        break

    # 添加用户消息到历史
    chat_history.append({"role": "user", "content": user_input})

    # 调用 Agent
    result = agent.invoke({"messages": chat_history})
    agent_response = result["messages"][-1].content

    # 添加 Agent 回复到历史
    chat_history.append({"role": "assistant", "content": agent_response})

    print(f"🤖 天气助手：{agent_response}")