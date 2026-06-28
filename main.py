"""
FastAPI 入口 — 路由 + 启动
"""
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, TemplateNotFound
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.generate import generate_answer, sse
from app.ingest import delete_document, list_documents, process_document

# 确保运行时目录存在
Path("./docs").mkdir(exist_ok=True)
Path("./storage").mkdir(exist_ok=True)

app = FastAPI(title="RAG 知识库问答系统", version="1.0.0")

jinja_env = Environment(loader=FileSystemLoader("templates"), cache_size=0)

# ── 页面 ──


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    template = jinja_env.get_template("index.html")
    content = template.render({"request": request})
    return HTMLResponse(content)

# ── 文档管理 ──


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """上传 PDF / TXT 文档并入库"""
    if not file.filename:
        return {"ok": False, "error": "文件名为空"}

    ext = Path(file.filename).suffix.lower()
    if ext not in (".pdf", ".txt"):
        return {"ok": False, "error": f"不支持的文件格式: {ext}（仅支持 PDF / TXT）"}

    save_path = Path("./docs") / file.filename
    content = await file.read()
    save_path.write_bytes(content)

    try:
        n = process_document(str(save_path), file.filename)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    return {"ok": True, "filename": file.filename, "chunks": n}


@app.get("/documents")
async def docs_list():
    """返回已入库文档列表"""
    return {"ok": True, "documents": list_documents()}


@app.delete("/documents/{doc_id}")
async def docs_delete(doc_id: str):
    """删除文档及其向量"""
    try:
        delete_document(doc_id)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "deleted": doc_id}

# ── 问答 ──


class ChatRequest(BaseModel):
    question: str


@app.post("/chat")
async def chat(req: ChatRequest):
    """提问 → SSE 流式返回回答"""
    question = req.question.strip()
    if not question:
        def _err():
            yield sse({"type": "error", "message": "问题不能为空"})
            yield sse({"type": "done"})
        return EventSourceResponse(_err())

    return EventSourceResponse(generate_answer(question))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
