"""密钥与参数集中配置：本地读 .env，线上读 Streamlit secrets。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _secret(name: str, default: str = "") -> str:
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


DEEPSEEK_API_KEY = _secret("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = _secret("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = _secret("DEEPSEEK_MODEL")

SILICONFLOW_API_KEY = _secret("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = _secret("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
EMBED_MODEL = _secret("EMBED_MODEL", "BAAI/bge-m3")

# RAG 参数（可在界面里临时调整，这里是对照组默认值）
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 5
SCORE_THRESHOLD = 0.40
TEMPERATURE = 0.2
MAX_TOKENS = 800
HISTORY_TURNS = 6

# 防滥用上限
MAX_QUESTION_CHARS = 500
MAX_UPLOAD_MB = 20
MAX_PDF_PAGES = 50
MAX_QUESTIONS_PER_SESSION = 20
