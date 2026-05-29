import os
from dotenv import load_dotenv
load_dotenv()
import requests
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool

# ==================== 1. 配置你的 DeepSeek API Key ====================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：未找到API Key！请检查 .env 文件。")

# ==================== 2. 城市坐标字典 ====================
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

# ==================== 3. 定义天气查询工具 ====================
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
            0: "晴天",
            1: "少云",
            2: "多云",
            3: "阴天",
            45: "有雾",
            61: "小雨",
            63: "中雨",
            80: "阵雨",
        }
        desc = weather_desc.get(weathercode, f"天气代码{weathercode}")

        return f"{city}当前天气：{desc}，温度 {temperature}°C，风速 {windspeed} km/h"

    except Exception as e:
        return f"查询天气失败：{str(e)}"

# ==================== 4. 创建 Agent ====================
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0,
)

agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="你是一个天气助手。当用户询问天气时，使用 get_weather 工具查询。如果用户问的城市不在支持列表中，请友好地告知用户。回答请用中文。",
)

# ==================== 5. 运行测试 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("🌤️  天气查询 Agent 已启动！")
    print("支持的城市：", ", ".join(CITY_COORDS.keys()))
    print("=" * 50)

    test_questions = [
        "今天北京天气怎么样？",
        "上海呢？",
    ]

    for question in test_questions:
        print(f"\n👤 用户：{question}")
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print(f"🤖 Agent：{result['messages'][-1].content}")
        print("-" * 50)