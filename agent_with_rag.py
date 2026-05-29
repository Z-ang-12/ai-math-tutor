import os
from dotenv import load_dotenv
load_dotenv()
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import requests
import json
import csv
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ==================== 1. 配置你的 DeepSeek API Key ====================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：未找到API Key！请检查 .env 文件。")

# ==================== 2. 天气工具 ====================
CITY_COORDS = {
    "北京": (39.9042, 116.4074), "上海": (31.2304, 121.4737), "广州": (23.1291, 113.2644),
    "深圳": (22.5431, 114.0579), "杭州": (30.2741, 120.1551), "成都": (30.5728, 104.0668),
    "武汉": (30.5928, 114.3055), "南京": (32.0603, 118.7969), "西安": (34.3416, 108.9398),
    "重庆": (29.4316, 106.9123),
}

@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。输入应为城市中文名称，例如：'北京'、'上海'。"""
    coords = CITY_COORDS.get(city)
    if coords is None:
        return f"抱歉，暂不支持查询 '{city}' 的天气。目前支持的城市有：{', '.join(CITY_COORDS.keys())}"
    lat, lon = coords
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {"latitude": lat, "longitude": lon, "current_weather": True}
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        weather = data["current_weather"]
        temperature = weather["temperature"]
        windspeed = weather["windspeed"]
        weathercode = weather["weathercode"]
        weather_desc = {0: "晴天", 1: "少云", 2: "多云", 3: "阴天", 45: "有雾", 61: "小雨", 63: "中雨", 80: "阵雨"}
        desc = weather_desc.get(weathercode, f"天气代码{weathercode}")
        return f"{city}当前天气：{desc}，温度 {temperature}°C，风速 {windspeed} km/h"
    except Exception as e:
        return f"查询天气失败：{str(e)}"

# ==================== 3. 美食推荐工具（CSV精确匹配） ====================
@tool
def get_food_recommendation(city: str) -> str:
    """查询指定城市的特色美食。输入应为城市中文名称，例如：'北京'、'上海'。"""
    try:
        with open("food_knowledge.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["city"] == city:
                    return f"{city}的特色美食是：{row['food']}。{row['description']}。"
            return f"抱歉，暂不支持查询 '{city}' 的美食。目前支持的城市有：北京, 上海, 广州"
    except Exception as e:
        return f"查询美食失败：{str(e)}"

# ==================== 4. RAG知识库检索工具（新增） ====================
# 初始化向量数据库（程序启动时加载一次）
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

@tool
def search_knowledge_base(query: str) -> str:
    """搜索上海美食知识库，获取与问题相关的详细资料。输入应该是自然语言问题，例如：'上海早餐吃什么'、'有什么特色点心'。"""
    try:
        docs = retriever.invoke(query)
        if not docs:
            return "知识库中未找到相关信息。"
        # 把所有检索结果拼接成一段文字
        results = []
        for i, doc in enumerate(docs):
            results.append(f"[来源{i+1}] {doc.page_content}")
        return "\n\n".join(results)
    except Exception as e:
        return f"知识库搜索失败：{str(e)}"

# ==================== 5. 创建 Agent ====================
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0,
)

agent = create_agent(
    model=llm,
    tools=[get_weather, get_food_recommendation, search_knowledge_base],
    system_prompt="你是一个生活助手。查询天气使用 get_weather，查询具体城市特色美食使用 get_food_recommendation，用户问关于上海美食的详细介绍、做法、吃法等模糊问题时使用 search_knowledge_base。基于工具返回的内容回答，用中文。",
)

# ==================== 6. 带文件存储的记忆功能 ====================
HISTORY_FILE = "chat_history.json"

def load_history():
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

chat_history = load_history()
print(f"📂 已加载 {len(chat_history) // 2} 轮历史对话")
print("🧠 RAG增强型生活助手已启动！输入 '退出' 来结束对话。")

# ==================== 7. 主循环 ====================
while True:
    user_input = input("\n👤 你：")

    if user_input.lower() == "退出":
        save_history(chat_history)
        print(f"💾 对话已保存。再见！")
        break

    chat_history.append({"role": "user", "content": user_input})
    result = agent.invoke({"messages": chat_history})
    agent_response = result["messages"][-1].content
    chat_history.append({"role": "assistant", "content": agent_response})

    print(f"🤖 生活助手：{agent_response}")