# RAG 知识库问答系统

基于 RAG（检索增强生成）架构的个人知识库问答系统。上传 PDF/TXT 文档，即可向文档内容提问。

## 技术栈

- **后端**: Python FastAPI
- **向量库**: ChromaDB
- **LLM**: DeepSeek Chat API
- **Embedding**: Jina AI Embeddings API
- **前端**: TailwindCSS + HTMX

## 功能

- 📄 拖拽上传 PDF / TXT 文档
- 🧩 自动文本分块 + 向量化入库
- 🔍 语义检索，从知识库找到相关内容
- 🤖 大模型生成回答，流式输出
- 📋 文档管理（查看已入库文档、删除）

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
# 编辑 .env 文件，填入你的 API Key

# 3. 启动服务
python main.py

# 4. 浏览器打开
# http://localhost:8000
```

## 环境变量 (.env)

```env
DEEPSEEK_KEY=sk-你的DeepSeek密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat

EMBEDDING_BASE_URL=https://api.jina.ai/v1
EMBEDDING_MODEL=jina-embeddings-v3
EMBEDDING_KEY=jina_你的Jina密钥
```

## 架构

```
rag-knowledge/
├── main.py              # FastAPI 入口 + 路由
├── app/
│   ├── config.py        # 环境变量 & API 客户端
│   ├── ingest.py        # 文档入库（PDF/TXT → 分块 → 向量化）
│   ├── retrieve.py      # 语义检索
│   └── generate.py      # 大模型生成回答
├── templates/
│   └── index.html       # 前端页面
├── docs/                # 上传文档存储
├── storage/             # ChromaDB 数据
└── .env                 # API Key 配置
```
