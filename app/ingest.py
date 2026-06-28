"""
文档入库模块：提取文本 → 分块 → 向量化 → 存入 ChromaDB
支持 PDF 文字提取 + 图片 OCR（DeepSeek 视觉模型）
"""
import base64
import hashlib
from pathlib import Path

import fitz  # PyMuPDF

from app.config import (
    CHROMA_CLIENT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_CLIENT,
    EMBEDDING_MODEL,
    LLM_CLIENT,
)

# ── OCR（图片文字识别）──


def _ocr_image_with_llm(image_bytes: bytes) -> str:
    """使用 DeepSeek 视觉模型提取图片中的文字"""
    b64 = base64.b64encode(image_bytes).decode()
    resp = LLM_CLIENT.chat.completions.create(
        model="deepseek-chat",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "请提取并输出这张图片中的所有文字内容，按原文顺序输出。"}
            ]
        }]
    )
    return resp.choices[0].message.content or ""


# ── 文本提取 ──


def _extract_pdf(file_path: str) -> str:
    """提取 PDF 文本，对无文字页面用 OCR"""
    doc = fitz.open(file_path)
    parts: list[str] = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            parts.append(f"[第 {i + 1} 页]\n{text}")
        else:
            images = page.get_images()
            for img_idx, img in enumerate(images):
                try:
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n < 5:
                        data = pix.pil_tobytes("PNG")
                    else:
                        pix2 = fitz.Pixmap(fitz.csRGB, pix)
                        data = pix2.pil_tobytes("PNG")
                        pix2 = None
                    ocr_text = _ocr_image_with_llm(data)
                    if ocr_text.strip():
                        parts.append(f"[第 {i + 1} 页 图片{img_idx + 1}]\n{ocr_text}")
                    pix = None
                except Exception:
                    pass
    doc.close()
    return "\n\n".join(parts) if parts else ""


def _extract_txt(file_path: str) -> str:
    """读取纯文本文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def extract_text(file_path: str) -> str:
    """根据扩展名选择提取方式"""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(file_path)
    if ext == ".txt":
        return _extract_txt(file_path)
    raise ValueError(f"不支持的文件格式: {ext}（仅支持 PDF / TXT）")

# ── 文本分块 ──


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """将文本按固定字数分块，块间有重叠"""
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = end - overlap
    return chunks

# ── 向量化 ──


def _embed(text: str) -> list[float]:
    resp = EMBEDDING_CLIENT.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding

# ── ChromaDB 操作 ──


def _collection():
    return CHROMA_CLIENT.get_or_create_collection(name="knowledge_base")

# ── 公开 API ──


def process_document(file_path: str, original_filename: str) -> int:
    """处理一个文档的完整入库流程，返回 chunk 数量"""
    text = extract_text(file_path)
    if not text.strip():
        raise ValueError("文档中未提取到任何文本")

    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("文本分块后为空")

    doc_id = hashlib.md5(original_filename.encode()).hexdigest()[:12]

    col = _collection()

    try:
        col.delete(where={"doc_id": doc_id})
    except Exception:
        pass

    for i, chunk in enumerate(chunks):
        vec = _embed(chunk)
        col.add(
            ids=[f"{doc_id}_chunk_{i}"],
            embeddings=[vec],
            documents=[chunk],
            metadatas=[{
                "source": original_filename,
                "chunk_index": i,
                "doc_id": doc_id,
            }],
        )

    return len(chunks)


def list_documents() -> list[dict]:
    """列出所有已入库文档"""
    col = _collection()
    try:
        result = col.get()
    except Exception:
        return []

    metadatas = result.get("metadatas") or []
    docs: dict[str, dict] = {}
    for meta in metadatas:
        if not meta:
            continue
        did = meta.get("doc_id", "")
        if did not in docs:
            docs[did] = {"id": did, "filename": meta.get("source", "unknown"), "chunks": 0}
        docs[did]["chunks"] += 1

    return list(docs.values())


def delete_document(doc_id: str) -> None:
    """删除文档及其所有 chunk"""
    col = _collection()
    col.delete(where={"doc_id": doc_id})
