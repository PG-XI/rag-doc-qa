"""RAG 核心：检索 → 组装 Prompt → 流式生成，带引用与拒答。"""

from collections.abc import Generator

from src import config
from src.embedder import embed_texts
from src.llm import chat_stream, complete
from src.store import VectorIndex

SYSTEM_PROMPT = """你是一个严谨的文档问答助手。规则：
1. 只能依据用户提供的资料片段回答，不得使用资料之外的知识，不得编造。
2. 每条关键结论后用 [编号] 标注依据，例如 [1]、[2][3]，编号对应资料片段。
3. 若资料不足以回答，直接回答“根据当前文档，无法回答这个问题”，并简要说明缺少什么信息。
4. 用简体中文回答，条理清晰，避免冗长。"""

REWRITE_SYSTEM = """你是查询改写助手。把用户最新的问题改写成一个不依赖聊天历史的独立问句：
- 补全指代（如“它”“这个方案”）；
- 保留时间、数字、专有名词等限定条件；
- 若最新问题本身已完整独立，原样返回；
- 只输出改写后的问句，不要任何解释。"""

REFUSAL_TEXT = "根据当前文档，无法回答这个问题。"


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{i}] 来源：{chunk['file']} 第 {chunk['page']} 页\n{chunk['text']}")
    return "\n\n".join(blocks)


def rewrite_question(question: str, history: list[dict]) -> str:
    if not history:
        return question
    messages = [{"role": "system", "content": REWRITE_SYSTEM}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content": f"最新问题：{question}"})
    try:
        rewritten = complete(messages, max_tokens=120)
    except Exception:
        return question
    return rewritten or question


def answer_stream(
    question: str,
    index: VectorIndex,
    history: list[dict] | None = None,
    k: int = config.TOP_K,
    threshold: float = config.SCORE_THRESHOLD,
) -> dict:
    """返回 {"stream", "citations", "rewritten", "refused"}，stream 为文本生成器。"""
    history = history or []
    rewritten = rewrite_question(question, history)
    query_vec = embed_texts([rewritten])[0]
    hits = index.search(query_vec, k=k, threshold=threshold)

    if not hits:

        def _refuse() -> Generator[str, None, None]:
            yield REFUSAL_TEXT

        return {"stream": _refuse(), "citations": [], "rewritten": rewritten, "refused": True}

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [
        {"role": m["role"], "content": m["content"]}
        for m in history[-config.HISTORY_TURNS:]
    ]
    messages.append(
        {
            "role": "user",
            "content": f"资料片段：\n{format_context(hits)}\n\n问题：{question}",
        }
    )
    return {
        "stream": chat_stream(messages),
        "citations": hits,
        "rewritten": rewritten,
        "refused": False,
    }
