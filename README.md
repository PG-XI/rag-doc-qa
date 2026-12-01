# 文档问答助手（RAG）

一个完整可部署的中文 RAG 文档问答系统：上传 PDF / Markdown / TXT，系统自动解析、切块、向量化并建立索引，基于检索到的资料回答提问，并给出**文件名 + 页码 + 原文片段**的引用溯源；资料不足时直接拒答。

- 在线体验：https://rag-doc-app-hrdckf8rdwyqsqmqwqxwal.streamlit.app/
- 技术栈：Python · Streamlit · DeepSeek · 硅基流动 BGE-M3 · numpy

## 功能特性

- 文档解析：PDF（pypdf，保留页码）、Markdown、TXT；扫描版 PDF 检测后提示不支持
- 切块与索引：按字符切块（默认 500 字、重叠 80 字），块内保留来源元数据
- 向量检索：BGE-M3 语义向量 + numpy 余弦相似度 Top-K，索引保存为 npz + json
- 流式生成：DeepSeek 逐 token 输出，回答中的 `[1] [2]` 对应可展开查看的引用片段
- 抑制幻觉：相似度低于阈值直接拒答（不调用大模型）；Prompt 约束只依据资料回答
- 多轮对话：最近 3 轮历史；追问先用大模型改写为独立问题再检索
- 防滥用：每会话提问上限、上传大小/页数限制、输出 token 限制
- 自建评测：20 题（15 可答 + 5 超范围），统计检索命中率、拒答准确率与延迟

## 系统架构

```mermaid
flowchart LR
    A[上传 PDF / MD / TXT] --> B[解析与清洗<br>保留文件名和页码]
    B --> C[切块<br>500 字 / 重叠 80]
    C --> D[硅基流动 BGE-M3<br>批量向量化]
    D --> E[(numpy 向量索引<br>npz + json)]

    Q[用户提问] --> R{有对话历史?}
    R -- 是 --> S[LLM 改写为独立问题]
    R -- 否 --> T[问题向量化]
    S --> T
    T --> U[余弦相似度 Top-5]
    E --> U
    U --> V{最高分 ≥ 阈值?}
    V -- 否 --> W[直接拒答]
    V -- 是 --> X[组装带编号的资料 Prompt]
    X --> Y[DeepSeek 流式生成]
    Y --> Z[答案 + 引用溯源]
```

## RAG 原理速览

1. **解析**：把文档转成纯文本；PDF 按页提取，记录每段的来源页码。
2. **切块**：大模型上下文有限，且检索粒度越细越准。按固定长度切分并保留重叠，避免关键信息被切断。
3. **向量化**：用 Embedding 模型把每个文本块映射为 1024 维向量，语义相近的文本在向量空间中距离更近。
4. **检索**：用户问题同样向量化，计算与所有块向量的余弦相似度，取分数最高的 Top-K。
5. **生成**：把命中的块按 `[编号] 来源 + 原文` 拼进 Prompt，要求模型只依据资料回答并标注编号。
6. **拒答**：最高相似度低于阈值时直接返回固定话术，避免模型在无依据时编造。
7. **多轮**：把“那它的价格呢？”这类指代型追问先改写成完整问题，再执行检索。

选择手写 numpy 余弦检索而非 FAISS/Chroma：本项目的块规模在万级以内，一次检索为毫秒级；依赖更少，部署更稳，也便于理解向量检索的本质。

## 项目结构

```
rag-doc-qa/
├── app.py                  # Streamlit 界面
├── src/
│   ├── config.py           # 密钥与参数集中配置
│   ├── loader.py           # PDF / MD / TXT → 带来源的文本页
│   ├── chunker.py          # 切块（含重叠）
│   ├── embedder.py         # BGE-M3 向量化（批量 + 429 退避）
│   ├── store.py            # numpy 向量索引：建库 / 检索 / 持久化
│   ├── llm.py              # DeepSeek 流式与一次性调用
│   └── rag.py              # 检索 → Prompt → 生成，含拒答与追问改写
├── scripts/
│   ├── smoke_test.py       # 双 API 连通性测试，探测可用模型名
│   ├── preview_chunks.py   # 解析与切块效果预览
│   ├── build_index.py      # 批量建索引
│   ├── search.py           # 命令行检索测试
│   ├── ask.py              # 命令行 RAG 问答
│   └── eval.py             # 20 题评测
├── tests/                  # 离线单元测试
├── data/
│   ├── docs/               # 示例文档
│   ├── index/demo/         # 示例知识库索引（随仓库发布）
│   └── eval/               # 评测题目与结果
├── .streamlit/             # 主题与 Secrets 模板
└── requirements.txt
```

## 快速开始

```bash
git clone <repo-url>
cd rag-doc-qa
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 复制并填写两个 API Key
copy .env.example .env

python scripts/smoke_test.py    # 确认 Key 可用、读取可用模型名
python scripts/build_index.py   # 用 data/docs 下的示例文档建索引
streamlit run app.py            # 浏览器打开 http://localhost:8501
```

需要两个服务：

- **DeepSeek**（对话）：https://platform.deepseek.com
- **硅基流动**（Embedding，BGE-M3 免费）：https://cloud.siliconflow.cn

> DeepSeek 官方未提供 Embedding 接口，因此向量化使用硅基流动的 `BAAI/bge-m3`。模型名以 `scripts/smoke_test.py` 的探测结果为准，填入 `.env` 的 `DEEPSEEK_MODEL`。

## 评测

评测集共 20 题：15 道可答题（覆盖两份示例文档，含一道跨块综合题）+ 5 道超范围题。

| 指标 | 定义 | 实测（2026-12，20 题） |
| --- | --- | --- |
| 检索命中率@5 | Top-5 结果中包含期望文档，且覆盖全部答案关键词 | **15/15（100%）** |
| 拒答准确率 | 5 道超范围题中被正确拒答的比例 | **5/5（100%）** |
| 回答率 | 15 道可答题中未误拒的比例 | **15/15（100%）** |
| 端到端延迟 | 检索 + 生成 | **P50 1.46 s / P95 3.13 s** |

运行：`python scripts/eval.py`（`--no-llm` 只测检索）。结果写入 `data/eval/report.json`。

> 说明：评测集为 20 题人工标注小样本，指标用于纵向对比调参效果，不代表开放域泛化能力。

## 部署（Streamlit Community Cloud）

1. 推送到 GitHub 公开仓库
2. https://share.streamlit.io 新建应用，选择仓库与 `app.py`
3. **Advanced settings 选择 Python 3.12**（避开云端 Python 3.14 的构建问题）
4. 在应用 Secrets 中填入 `.streamlit/secrets.toml.example` 里的内容
5. 部署完成后用手机流量验证公网访问

## 局限与后续方向

- 仅支持文本型 PDF，扫描件需接入 OCR
- 固定长度切块可能切断语义段落，可尝试按标题/段落切分
- 中文向量检索可加 BM25 混合召回与 Rerank
- 索引在内存中检索，数据量增大后应迁移到 FAISS / 向量数据库
- 文档内容可能包含提示注入，公开场景需要更严格的输入过滤

## 示例文档

- `data/docs/个人信息保护法.pdf`：官方全文，法律文本不受著作权保护
- `data/docs/青禾笔记用户手册.md`：原创虚构示例，仅用于演示

用户可上传自己的 PDF / Markdown / TXT 构建私有知识库。
