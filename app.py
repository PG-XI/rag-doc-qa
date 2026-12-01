"""Streamlit 界面：文档上传、建索引、多轮问答与引用溯源。"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config
from src.chunker import chunk_pages
from src.embedder import embed_texts
from src.loader import load_pages
from src.rag import answer_stream
from src.store import VectorIndex

DEMO_INDEX = ROOT / "data" / "index" / "demo"
DEMO_LABEL = "示例知识库（个人信息保护法 + 青禾笔记手册）"

st.set_page_config(page_title="文档问答助手 · RAG Demo", page_icon="📚", layout="wide")


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index" not in st.session_state:
        st.session_state.index = None
    if "index_label" not in st.session_state:
        st.session_state.index_label = ""
    if "question_count" not in st.session_state:
        st.session_state.question_count = 0
    if "demo_checked" not in st.session_state:
        st.session_state.demo_checked = True
        if (DEMO_INDEX / "vectors.npz").exists():
            try:
                st.session_state.index = VectorIndex.load(DEMO_INDEX)
                st.session_state.index_label = DEMO_LABEL
            except Exception:
                pass


def load_demo_index() -> bool:
    if not (DEMO_INDEX / "vectors.npz").exists():
        return False
    try:
        st.session_state.index = VectorIndex.load(DEMO_INDEX)
        st.session_state.index_label = DEMO_LABEL
        return True
    except Exception as e:
        st.error(f"示例索引加载失败：{e}")
        return False


def build_index_from_uploads(uploaded, size: int, overlap: int) -> None:
    total_mb = sum(len(f.getvalue()) for f in uploaded) / 1024 / 1024
    if total_mb > config.MAX_UPLOAD_MB:
        st.error(f"文件总大小 {total_mb:.1f} MB 超过上限 {config.MAX_UPLOAD_MB} MB。")
        return

    pages: list[dict] = []
    for f in uploaded:
        try:
            pages += load_pages(f.name, f.getvalue())
        except ValueError as e:
            st.warning(str(e))
    if not pages:
        st.error("没有解析出任何文字，未构建索引。")
        return

    with st.spinner(f"正在解析 {len(pages)} 页并向量化，请稍候……"):
        chunks = chunk_pages(pages, size=size, overlap=overlap)
        st.session_state.index = VectorIndex.build(chunks, embed_texts)
    names = sorted({p["file"] for p in pages})
    st.session_state.index_label = "、".join(names)
    st.session_state.messages = []
    st.session_state.question_count = 0
    st.success(f"索引构建完成：{len(names)} 个文档，{len(chunks)} 个文本块。")


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"引用来源（{len(citations)} 条）"):
        for i, hit in enumerate(citations, start=1):
            st.markdown(
                f"**[{i}] {hit['file']} · 第 {hit['page']} 页 · 相似度 {hit['score']:.3f}**"
            )
            snippet = hit["text"][:400].replace("\n", " ")
            if len(hit["text"]) > 400:
                snippet += "……"
            st.caption(snippet)


init_state()

with st.sidebar:
    st.title("📚 知识库设置")
    st.caption("上传 PDF / Markdown / TXT，构建自己的知识库。")

    uploaded = st.file_uploader(
        "上传文档",
        type=["pdf", "md", "markdown", "txt"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("块大小（字）", 300, 1000, config.CHUNK_SIZE, 50)
    chunk_overlap = st.slider("块间重叠（字）", 0, 200, config.CHUNK_OVERLAP, 10)
    if uploaded and st.button("构建索引", type="primary"):
        build_index_from_uploads(uploaded, chunk_size, chunk_overlap)

    if st.button("加载示例知识库"):
        if load_demo_index():
            st.success("示例知识库已加载。")

    st.divider()
    if st.session_state.index:
        st.success(f"已加载：{st.session_state.index_label}")
        st.metric("文本块数", len(st.session_state.index.chunks))
    else:
        st.warning("尚未加载知识库")
    st.caption(f"本会话已提问 {st.session_state.question_count} / {config.MAX_QUESTIONS_PER_SESSION} 次")

    with st.expander("检索参数"):
        top_k = st.slider("召回块数 TOP_K", 1, 10, config.TOP_K)
        threshold = st.slider("相似度阈值", 0.0, 0.95, config.SCORE_THRESHOLD, 0.05)
        st.caption("相似度低于阈值直接拒答，不调用大模型。")

    if st.button("清空对话"):
        st.session_state.messages = []
        st.session_state.question_count = 0
        st.rerun()

st.title("📚 文档问答助手")
st.caption("RAG 全链路演示：文档解析 → 切块 → 向量检索 → 大模型生成 → 引用溯源")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            render_citations(message["citations"])

prompt = st.chat_input("输入关于文档的问题，例如：高级版支持多少存储空间？")
if prompt:
    if st.session_state.index is None:
        st.warning("请先在左侧加载示例知识库或上传文档。")
        st.stop()
    if len(prompt) > config.MAX_QUESTION_CHARS:
        st.warning(f"问题长度请控制在 {config.MAX_QUESTION_CHARS} 字以内。")
        st.stop()
    if st.session_state.question_count >= config.MAX_QUESTIONS_PER_SESSION:
        st.warning("本会话提问次数已达演示上限，刷新页面可重新开始。")
        st.stop()

    st.session_state.question_count += 1
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ][-config.HISTORY_TURNS:]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            result = answer_stream(
                prompt,
                st.session_state.index,
                history=history,
                k=top_k,
                threshold=threshold,
            )
            answer = st.write_stream(result["stream"])
            if isinstance(answer, list):
                answer = "".join(map(str, answer))
            if result["rewritten"] and result["rewritten"] != prompt:
                st.caption(f"检索用问题：{result['rewritten']}")
            if result["refused"]:
                st.info("知识库中没有找到足够相关的依据，已直接拒答（未调用大模型）。")
            if result["citations"]:
                render_citations(result["citations"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": result["citations"],
                    "refused": result["refused"],
                    "rewritten": result["rewritten"],
                }
            )
        except Exception as e:
            st.error(f"生成失败：{e}")
            st.session_state.messages.append(
                {"role": "assistant", "content": "（生成失败，请稍后重试）"}
            )
