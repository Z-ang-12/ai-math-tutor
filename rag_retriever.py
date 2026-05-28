# 设置使用国内镜像
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# 1. 加载文档
loader = TextLoader("shanghai_food.txt", encoding="utf-8")
documents = loader.load()
print(f"✅ 加载文档完成，共 {len(documents)} 篇")

# 2. 切分文档
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,      # 每块最多200字
    chunk_overlap=50,    # 块之间重叠50字，保持上下文连贯
)
chunks = text_splitter.split_documents(documents)
print(f"✅ 文档切分完成，共 {len(chunks)} 块")
for i, chunk in enumerate(chunks):
    print(f"  块{i+1}: {chunk.page_content[:50]}...")

# 3. 向量化并存储
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True},
    cache_folder="./model_cache",  # 模型缓存到本地
)


vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  # 向量数据库保存路径
)
print(f"✅ 向量数据库已创建并保存到 ./chroma_db")

# 4. 测试检索
query = "上海有什么好吃的"
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})  # 返回最相关的2块
results = retriever.invoke(query)

print(f"\n🔍 检索问题：{query}")
for i, doc in enumerate(results):
    print(f"  结果{i+1}: {doc.page_content[:100]}...")