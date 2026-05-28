from dotenv import load_dotenv
load_dotenv()
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import json
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==================== 1. 配置 ====================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("❌ 错误：未找到API Key！请检查 .env 文件。")

# ==================== 2. 初始化知识库 ====================
print("📚 正在加载教学知识库...")

# 加载文档
loader = TextLoader("math_knowledge.txt", encoding="utf-8")
documents = loader.load()
print(f"✅ 加载完成，共 {len(documents)} 篇")

# 切分文档
text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)
print(f"✅ 切分完成，共 {len(chunks)} 个文本块")

# 向量化
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./math_db"
)
print(f"✅ 向量数据库已创建")

# 创建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ==================== 3. 知识库检索工具 ====================
@tool
def search_math_knowledge(query: str) -> str:
    """
    搜索数学教学知识库，获取与问题相关的知识点和易错点讲解。
    当学生问关于数学学习、错题解析、知识点理解等问题时使用。
    输入应为自然语言问题，例如：'空集为什么容易被遗漏'、'怎么区分否命题和命题的否定'。
    """
    try:
        docs = retriever.invoke(query)
        if not docs:
            return "知识库中未找到相关信息。建议查阅教材或问老师。"
        results = []
        for i, doc in enumerate(docs):
            results.append(f"[来源{i+1}] {doc.page_content}")
        return "\n\n".join(results)
    except Exception as e:
        return f"知识库搜索失败：{str(e)}"

# ==================== 4. 创建数学助教Agent ====================
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    temperature=0,
)

agent = create_agent(
    model=llm,
    tools=[search_math_knowledge],
    system_prompt="""你是一个高中数学助教，专门帮学生理解易错知识点。

工作方式：
1. 当学生提问时，使用 search_math_knowledge 工具搜索你的教学知识库。
2. 基于检索到的内容来回答，先指出常见错误是什么，再讲清楚正确的知识点。
3. 如果知识库里没有相关内容，诚实告诉学生，并建议他们去问老师或查教材。
4. 回答要像一位耐心的家教老师，用学生能听懂的语言。不要堆砌术语。

用中文回答。""",
)

# ==================== 5. 主程序 ====================
print("\n🎓 高中数学助教已就绪！")
print("你可以问的问题示例：")
print("  - 为什么空集在集合题里容易被遗漏？")
print("  - 怎么判断一个函数是奇函数还是偶函数？")
print("  - 基本不等式的三个条件是什么？")
print("输入 '退出' 结束对话。")

while True:
    user_input = input("\n👤 学生：")

    if user_input.lower() == "退出":
        print("👋 再见！继续加油学习数学！")
        break

    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    response = result["messages"][-1].content
    print(f"🎓 助教：{response}")