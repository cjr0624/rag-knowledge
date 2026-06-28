"""
生成模块：构建 Prompt → 调用 LLM → SSE 流式返回
"""
import json

from app.config import LLM_CLIENT, LLM_MODEL
from app.retrieve import retrieve

PROMPT_TEMPLATE = """你是一个知识库助手，根据以下内容回答问题。
如果内容不足以回答，请说"知识库中没有相关信息"。
不要编造信息。

相关内容：
{context}

问题：{question}"""


def generate_answer(question: str):
    """
    异步生成器，产出 SSE 事件字符串。
    先发 sources，再逐 token 发 LLM 回答。
    """
    # 1. 检索
    chunks = retrieve(question)

    # 2. 构建上下文
    if chunks:
        parts = [
            f"[{i + 1}] (来源: {c['source']})\n{c['content']}"
            for i, c in enumerate(chunks)
        ]
        context = "\n\n".join(parts)
    else:
        context = "知识库中暂无相关内容。"

    # 3. 先发送检索来源
    sources_data = [
        {"content": c["content"][:300], "source": c["source"], "score": c["score"]}
        for c in chunks
    ]
    yield sse({"type": "sources", "chunks": sources_data})

    # 4. 调用 LLM 流式生成
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    try:
        stream = LLM_CLIENT.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的知识库助手，回答准确、简洁、有条理。",
                },
                {"role": "user", "content": prompt},
            ],
            stream=True,
            temperature=0.3,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield sse({"type": "token", "content": delta.content})

        yield sse({"type": "done"})

    except Exception as e:
        yield sse({"type": "error", "message": f"LLM 调用失败: {str(e)}"})


def sse(data: dict) -> str:
    """封装为 SSE data 行"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
