"""
共享配置 — API 客户端、环境变量、常量
"""
import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── API 密钥 ──
DEEPSEEK_KEY = os.getenv("DEEPSEEK_KEY")
if not DEEPSEEK_KEY:
    raise RuntimeError("请在 .env 中设置 DEEPSEEK_KEY")

# ── Embedding ──
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_BASE_URL = os.getenv(
    "EMBEDDING_BASE_URL",
    os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
)
EMBEDDING_KEY = os.getenv("EMBEDDING_KEY", DEEPSEEK_KEY)

# ── LLM ──
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# ── 文本分块 ──
CHUNK_SIZE = 500       # 每块字数
CHUNK_OVERLAP = 50     # 块间重叠字数
TOP_K = 5              # 检索返回数

# ── 客户端（单例） ──
EMBEDDING_CLIENT = OpenAI(api_key=EMBEDDING_KEY, base_url=EMBEDDING_BASE_URL)
LLM_CLIENT = OpenAI(api_key=DEEPSEEK_KEY, base_url=LLM_BASE_URL)
CHROMA_CLIENT = chromadb.PersistentClient(path="./storage")
