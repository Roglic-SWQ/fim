"""
RAGAnything FIM 可视化界面
整合 config.py / prompt.py / lightrag_profiles.py / test.py 的功能
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import networkx as nx
import streamlit as st
from pyvis.network import Network

# ── 路径修复，使 raganything 包可以被正确导入 ──
_ROOT = Path(__file__).resolve().parent
# 开发模式下项目并未安装到 site-packages；真正的包位于
# ``raganything/raganything``，因此需要把外层项目目录加入导入路径。
# 同时保留仓库根目录，便于导入 app_evidence 等应用级模块。
# Add only the project root.  Adding the inner ``raganything`` package
# directory would make raganything.py resolve as a top-level module and break
# imports such as ``raganything.config``.
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── 持久后台事件循环（解决 asyncio.run 每次销毁 loop 导致 LightRAG 状态失效的问题）──
_BG_LOOP = asyncio.new_event_loop()
_BG_THREAD = threading.Thread(target=_BG_LOOP.run_forever, daemon=True)
_BG_THREAD.start()

def run_async(coro, timeout: int = 300):
    """将协程提交到持久后台事件循环，同步等待结果。"""
    future = asyncio.run_coroutine_threadsafe(coro, _BG_LOOP)
    return future.result(timeout=timeout)

from dotenv import load_dotenv
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc
import lightrag.prompt as lightrag_prompt

from app_evidence import (
    match_graph_nodes_from_text,
    try_graph_fast_answer,
    try_text_fault_code_answer,
)
from app_i18n import initialize_language, render_language_selector, translated_options, translate as _t
from app_videos import extract_fault_codes, render_video_references, search_video_references
from app_library import list_knowledge_bases, safe_name, save_document_upload
from app_management import render_knowledge_catalog, render_video_management
from scripts.seed_chapter71_graph_qa import seed_chapter71_flows
from scripts.seed_chapter25_graph_qa import SOURCE_MARKDOWN as CHAPTER25_SOURCE, seed_chapter25_faults
from lightrag import LightRAG
from raganything import RAGAnything, RAGAnythingConfig
from raganything.lightrag_profiles import PROFILE_FIM, PROFILE_DEFAULT, apply_extraction_profile
from raganything.prompt import PROMPTS as RAGANYTHING_PROMPTS

_FIM_REQUIRED_PROMPTS = (
    "fim_entity_extraction",
    "fim_entity_continue_extraction",
    "fim_entity_extraction_examples",
    "fim_rag_response",
)
_FIM_PROFILE_SUPPORTED = all(key in RAGANYTHING_PROMPTS for key in _FIM_REQUIRED_PROMPTS)

load_dotenv(dotenv_path=str(_ROOT / ".env"), override=False)

# ════════════════════════════════════════════════
# 页面配置
# ════════════════════════════════════════════════
initialize_language()

st.set_page_config(
    page_title=_t("FIM维修手册助手"),
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════
# 页面样式与侧边栏
# ════════════════════════════════════════════════
st.markdown(
    """
    <style>
    :root {
        --fim-ink: #17212b;
        --fim-muted: #66736f;
        --fim-teal: #0f817d;
        --fim-teal-dark: #096963;
        --fim-line: #dfe5e2;
        --fim-surface: #ffffff;
        --fim-sidebar: #f5f5f1;
        --fim-canvas: #f8faf8;
    }

    .stApp {
        background:
            radial-gradient(circle at 19% 7%, rgba(15, 129, 125, 0.055), transparent 28rem),
            var(--fim-canvas);
        color: var(--fim-ink);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stAppDeployButton"],
    #MainMenu {
        display: none;
    }

    [data-testid="stSidebar"] {
        background: var(--fim-sidebar);
        border-right: 1px solid var(--fim-line);
        min-width: 250px;
        max-width: 250px;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 1.35rem 1rem 1rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        margin-bottom: 0;
    }

    .fim-brand-kicker,
    .fim-page-kicker {
        color: var(--fim-teal);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
    }

    .fim-brand-title {
        margin-top: 0.35rem;
        color: var(--fim-ink);
        font-size: 1.16rem;
        font-weight: 750;
        line-height: 1.35;
    }

    .fim-brand-copy {
        margin-top: 0.45rem;
        color: var(--fim-muted);
        font-size: 0.76rem;
        line-height: 1.65;
    }

    .fim-sidebar-label {
        margin: 1.35rem 0 0.4rem;
        color: #8a9490;
        font-size: 0.66rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.18rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        min-height: 2.35rem;
        padding: 0.55rem 0.72rem;
        border-radius: 6px;
        transition: background 120ms ease, color 120ms ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(15, 129, 125, 0.08);
    }

    [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
        background: #e3efec;
        color: var(--fim-teal-dark);
        font-weight: 700;
    }

    [data-testid="stSidebar"] label[data-testid="stRadioOption"]
    div:has(> [data-testid="stMarkdownContainer"]) > div:first-child {
        display: none !important;
    }

    [data-testid="stSidebar"] label[data-testid="stRadioOption"]
    [data-testid="stMarkdownContainer"] p {
        color: inherit;
        font-size: 0.86rem;
    }

    [data-testid="stSidebar"] details {
        margin-top: 1.1rem;
        border: 0;
        background: transparent;
    }

    [data-testid="stSidebar"] details summary {
        color: var(--fim-muted);
        font-size: 0.78rem;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    .fim-page-heading {
        margin-bottom: 1.25rem;
    }

    .fim-page-title {
        margin: 0.25rem 0 0;
        color: var(--fim-ink);
        font-size: 1.72rem;
        font-weight: 760;
        line-height: 1.3;
    }

    .fim-page-copy {
        margin-top: 0.35rem;
        color: var(--fim-muted);
        font-size: 0.9rem;
    }

    .stButton > button[kind="primary"] {
        border-color: var(--fim-teal);
        background: var(--fim-teal);
        color: white;
    }

    .stButton > button[kind="primary"] p {
        color: white;
    }

    .stButton > button[kind="primary"]:hover {
        border-color: var(--fim-teal-dark);
        background: var(--fim-teal-dark);
        color: white;
    }

    .stButton > button {
        border-radius: 6px;
        letter-spacing: 0;
    }

    [data-testid="stMetric"] {
        padding: 0.85rem 1rem;
        border: 1px solid var(--fim-line);
        border-radius: 6px;
        background: rgba(255,255,255,0.78);
    }

    [data-testid="stChatInput"] {
        border-color: var(--fim-line);
        border-radius: 7px;
        background: #f0f3f2;
    }

    .st-key-qa_input_area {
        max-width: 880px;
        margin-top: -0.35rem;
        margin-bottom: 1.15rem;
    }

    .st-key-qa_document_switcher {
        max-width: 880px;
        margin-top: -0.45rem;
        margin-bottom: 0.65rem;
    }

    .st-key-qa_document_switcher [data-testid="stPopover"] > button {
        border-color: #cbd7d3;
        background: rgba(255, 255, 255, 0.78);
        color: var(--fim-teal-dark);
        font-weight: 650;
    }

    .st-key-qa_document_switcher [data-testid="stPopover"] > button:hover {
        border-color: var(--fim-teal);
        background: #edf6f4;
        color: var(--fim-teal-dark);
    }

    .st-key-qa_input_area [data-testid="stChatInput"] {
        min-height: 2.8rem;
    }

    .st-key-qa_input_area textarea {
        min-height: 2.8rem !important;
        padding-top: 0.72rem;
        padding-bottom: 0.65rem;
    }

    [data-testid="stFileUploaderDropzone"] {
        border-color: #cbd7d3;
        border-radius: 7px;
        background: rgba(255,255,255,0.72);
    }

    @media (max-width: 900px) {
        [data-testid="stSidebar"] {
            min-width: 230px;
            max-width: 230px;
        }
        .block-container {
            padding-top: 1.25rem;
        }
        .st-key-qa_input_area {
            max-width: none;
        }
        .st-key-qa_document_switcher {
            max-width: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def _select_workspace(workspace: str | None = None) -> None:
    st.query_params.pop("role", None)
    if workspace is None:
        st.query_params.pop("workspace", None)
    else:
        st.query_params["workspace"] = workspace
        st.session_state["active_page"] = "智能问答"


# Retire role-specific URLs while preserving links to either workspace.
st.query_params.pop("role", None)
workspace = st.query_params.get("workspace")
if workspace in {"user", "maintenance"}:
    workspace = "graph"
    st.query_params["workspace"] = workspace
if workspace not in {"graph", "chunks"}:
    workspace = None
    st.query_params.pop("workspace", None)

if workspace != "graph":
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none;
        }
        .block-container {
            max-width: 980px;
            padding-top: clamp(4rem, 16vh, 10rem);
        }
        .st-key-language_switcher {
            position: fixed;
            top: 3.5rem;
            right: max(1.5rem, calc((100vw - 980px) / 2));
            width: auto;
            z-index: 50;
        }
        .st-key-language_switcher button {
            border-color: var(--fim-line);
            color: var(--fim-teal-dark);
            border-radius: 8px;
        }
        .fim-entry-title {
            margin: 0.65rem 0 0;
            color: var(--fim-ink);
            font-size: clamp(1.8rem, 3.6vw, 2.5rem);
            font-weight: 750;
            line-height: 1.35;
            letter-spacing: -0.035em;
        }
        .fim-entry-copy {
            margin: 0.9rem 0 2.4rem;
            color: var(--fim-muted);
            font-size: 0.95rem;
            line-height: 1.8;
        }
        .st-key-workspace_home .stButton > button {
            display: flex;
            flex-direction: column;
            gap: 1rem;
            min-height: 180px;
            border: 1px solid var(--fim-line);
            border-radius: 14px;
            background: rgba(255, 255, 255, 0.86);
            color: var(--fim-ink);
            box-shadow: 0 4px 18px rgba(23, 33, 43, 0.025);
            transition: border-color 150ms ease, background 150ms ease,
                        box-shadow 150ms ease, transform 150ms ease;
        }
        .st-key-workspace_home .stButton > button p {
            font-size: 1.25rem;
            font-weight: 650;
        }
        .st-key-workspace_home .stButton > button [data-testid="stIconMaterial"] {
            color: var(--fim-teal);
            font-size: 2.25rem;
        }
        .st-key-workspace_home .stButton > button:hover {
            border-color: var(--fim-teal);
            background: #f0f8f6;
            box-shadow: 0 8px 24px rgba(15, 129, 125, 0.09);
            transform: translateY(-2px);
        }
        .st-key-workspace_home .stButton > button:focus-visible {
            outline: 3px solid rgba(15, 129, 125, 0.35);
            outline-offset: 3px;
        }
        .st-key-workspace_home [data-testid="stCaptionContainer"] {
            text-align: center;
            line-height: 1.7;
        }
        @media (max-width: 640px) {
            .block-container {
                padding-top: 7rem;
            }
            .st-key-workspace_home .stButton > button {
                min-height: 140px;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .st-key-workspace_home .stButton > button {
                transition: none;
            }
            .st-key-workspace_home .stButton > button:hover {
                transform: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    render_language_selector()
    if workspace is None:
        with st.container(key="workspace_home"):
            st.markdown(
                _t("""
                <div class="fim-page-kicker">FIM Workspace</div>
                <h1 class="fim-entry-title">FIM维修手册助手</h1>
                <p class="fim-entry-copy">选择工作空间，开始探索维修手册。</p>
                """),
                unsafe_allow_html=True,
            )
            graph_entry, chunks_entry = st.columns(2, gap="large")
            with graph_entry:
                st.button(_t("知识图谱"), icon=":material/hub:", key="enter_graph_workspace",
                          width="stretch", on_click=_select_workspace, args=("graph",))
                st.caption(_t("智能问答、知识图谱、知识库与视频参考管理"))
            with chunks_entry:
                st.button(_t("文本chunk"), icon=":material/description:", key="enter_chunk_workspace",
                          width="stretch", on_click=_select_workspace, args=("chunks",))
                st.caption(_t("文本chunk工作空间"))
    else:
        st.button(_t("返回工作空间"), icon=":material/arrow_back:",
                  key="chunks_back_to_home", on_click=_select_workspace)
        st.markdown(
            _t("""
            <div class="fim-page-kicker">Text Chunks</div>
            <h1 class="fim-entry-title">文本chunk</h1>
            <p class="fim-entry-copy">文本片段工作空间</p>
            """), unsafe_allow_html=True,
        )
        st.info(_t("文本chunk功能待接入。你可以返回工作空间，进入知识图谱。"))
    st.stop()


output_base = _ROOT / "output"


def _document_dirs() -> dict[str, str]:
    return {item["name"]: item["storage"] for item in list_knowledge_bases(output_base, ready_only=True)}


NAV_PAGES = ["智能问答", "知识图谱", "知识库管理", "视频参考管理", "配置信息"]
if st.session_state.get("active_page") not in NAV_PAGES:
    st.session_state.active_page = NAV_PAGES[0]

document_dirs = _document_dirs()
document_names = list(document_dirs)
selected_document = st.session_state.get("selected_document")
if selected_document not in document_dirs:
    selected_document = document_names[0] if document_names else None
st.session_state["selected_document"] = selected_document
st.session_state["sidebar_document_selector"] = selected_document
st.session_state["qa_document_selector"] = selected_document


def _sync_selected_document(source_key: str) -> None:
    selected = st.session_state.get(source_key)
    if selected not in document_dirs:
        return
    st.session_state["selected_document"] = selected
    target_key = "qa_document_selector" if source_key == "sidebar_document_selector" else "sidebar_document_selector"
    st.session_state[target_key] = selected


model_settings = st.session_state.get("model_settings", {
    "base_url": os.getenv("CUSTOM_API_BASE_URL", os.getenv("LLM_BINDING_HOST", "http://127.0.0.1:8100/v1")),
    "api_key": os.getenv("CUSTOM_API_KEY", "local"),
    "llm_model": "qwen2-vl-2b",
    "embed_base_url": os.getenv("CUSTOM_EMBEDDING_API_BASE_URL", os.getenv("EMBEDDING_BINDING_HOST", "http://127.0.0.1:8001/v1")),
    "embed_model": "bge-m3", "embed_dim": 1024,
})
base_url, api_key, llm_model = (model_settings[key] for key in ["base_url", "api_key", "llm_model"])
embed_base_url, embed_model, embed_dim = (model_settings[key] for key in ["embed_base_url", "embed_model", "embed_dim"])
working_dir = document_dirs.get(selected_document, "")
profile = PROFILE_FIM if _FIM_PROFILE_SUPPORTED else PROFILE_DEFAULT
query_mode, answer_speed = "hybrid", "标准"
graph_visual_mode, graph_height, max_nodes, node_size_base = "关闭", 650, 100, 12
active_page = st.session_state.active_page

with st.sidebar:
    st.button(_t("返回工作空间"), icon=":material/arrow_back:", key="graph_back_to_home",
              width="stretch", on_click=_select_workspace)
    st.markdown(_t("### FIM维修手册助手"))
    st.caption(_t("故障查询、知识库与视频参考管理"))
    render_language_selector()
    active_page = st.radio(_t("工作区导航"), NAV_PAGES, key="active_page",
                           label_visibility="collapsed", format_func=translated_options())
    with st.expander(_t("系统设置"), icon=":material/tune:"):
        st.caption(_t("模型服务"))
        base_url = st.text_input(
            "API Base URL",
            value=model_settings["base_url"],
        )
        api_key = st.text_input(
            "API Key",
            value=model_settings["api_key"],
            type="password",
        )
        llm_model = st.text_input(_t("LLM 模型"), value=model_settings["llm_model"])
        embed_base_url = st.text_input(
            "Embedding Base URL",
            value=model_settings["embed_base_url"],
        )
        embed_model = st.text_input(_t("Embedding 模型"), value=model_settings["embed_model"])
        embed_dim = st.number_input(_t("Embedding 维度"), value=model_settings["embed_dim"], step=64)

        st.caption(_t("知识库与检索"))
        st.selectbox(
            _t("当前问答文档"),
            document_names,
            disabled=not document_names,
            key="sidebar_document_selector",
            on_change=_sync_selected_document,
            args=("sidebar_document_selector",),
        )
        selected_document = st.session_state["selected_document"]
        if st.session_state.get("_active_document") != selected_document:
            st.session_state["_active_document"] = selected_document
            st.session_state["messages"] = []
            st.session_state["evidence_graphs"] = []
        working_dir = document_dirs.get(selected_document, "")
        profile_options = [PROFILE_DEFAULT]
        if _FIM_PROFILE_SUPPORTED:
            profile_options.insert(0, PROFILE_FIM)
        profile = st.selectbox(_t("提取 Profile"), profile_options, index=0)
        if not _FIM_PROFILE_SUPPORTED:
            st.caption(_t("当前仓库未包含 FIM 专用 prompt，已仅开放 default。"))
        query_mode = st.selectbox(
            _t("查询模式"), ["hybrid", "local", "global", "naive"]
        )
        answer_speed = st.radio(
            _t("回答速度"),
            ["快速", "标准", "详细"],
            index=1,
            horizontal=True,
            format_func=translated_options(),
        )

        st.caption(_t("图谱显示"))
        graph_visual_mode = st.radio(
            _t("图谱展示模式"),
            ["关闭", "证据子图", "全文图谱"],
            index=1,
            horizontal=True,
            format_func=translated_options(),
        )
        graph_height = st.slider(_t("图高度 (px)"), 400, 900, 650, 50)
        max_nodes = st.slider(_t("最大显示节点数"), 10, 500, 100, 10)
        node_size_base = st.slider(_t("节点基础大小"), 5, 30, 12, 1)

st.session_state["model_settings"] = {
    "base_url": base_url, "api_key": api_key, "llm_model": llm_model,
    "embed_base_url": embed_base_url, "embed_model": embed_model, "embed_dim": embed_dim,
}

if st.session_state.get("_active_document") != selected_document:
    st.session_state["_active_document"] = selected_document
    st.session_state["messages"] = []
    st.session_state["evidence_graphs"] = []

# ════════════════════════════════════════════════
# 辅助：构建消息列表
# ════════════════════════════════════════════════

def build_messages(prompt=None, system_prompt=None, history_messages=None, messages=None):
    built: list[dict] = []
    if messages:
        for m in messages:
            if not m:
                continue
            role = m.get("role") if isinstance(m, dict) else None
            content = m.get("content") if isinstance(m, dict) else m
            if role and content not in (None, "", []):
                built.append({"role": role, "content": content})
    if not built and system_prompt:
        built.append({"role": "system", "content": system_prompt})
    if not built and history_messages:
        for m in history_messages:
            if isinstance(m, dict) and m.get("role") and m.get("content"):
                built.append(m)
    if prompt not in (None, ""):
        built.append({"role": "user", "content": prompt})
    if not built:
        built.append({"role": "user", "content": "Please continue."})
    return built


def read_doc_status(rag_dir: Path, doc_id: str) -> dict | None:
    status_file = rag_dir / "kv_store_doc_status.json"
    if not status_file.exists():
        return None
    try:
        data = json.loads(status_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    status = data.get(doc_id)
    return status if isinstance(status, dict) else None


# ════════════════════════════════════════════════
# 辅助：初始化 RAGAnything（缓存）
# ════════════════════════════════════════════════

@st.cache_resource(show_spinner=_t("正在初始化 RAGAnything …"))
def get_rag(base_url_, api_key_, llm_model_, embed_base_url_, embed_model_, embed_dim_, working_dir_, profile_):
    if not api_key_:
        return None

    # 应用提取 profile
    if profile_ == PROFILE_FIM and _FIM_PROFILE_SUPPORTED:
        apply_extraction_profile(PROFILE_FIM)
        lightrag_prompt.PROMPTS["mix_rag_response"] = RAGANYTHING_PROMPTS["fim_rag_response"]
    else:
        apply_extraction_profile(PROFILE_DEFAULT)

    config = RAGAnythingConfig(
        working_dir=working_dir_,
        parser="mineru",
        parse_method="auto",
        enable_image_processing=False,
        enable_table_processing=True,
        enable_equation_processing=False,
    )

    async def llm_func(prompt=None, system_prompt=None, history_messages=None, messages=None, **kw):
        kw.pop("enable_thinking", None)
        # LightRAG does not expose a per-query output-token field in QueryParam.
        # Without a cap, the local OpenAI-compatible server may let a small
        # model continue generating for minutes on a concise FIM question.
        if "max_tokens" not in kw:
            if "response_format" in kw:
                # Keyword extraction also uses JSON response_format, but does
                # not receive a generation limit from LightRAG.
                kw["max_tokens"] = int(
                    os.getenv("QUERY_MAX_KEYWORD_TOKENS", "256")
                )
            else:
                kw["max_tokens"] = int(
                    os.getenv("QUERY_MAX_OUTPUT_TOKENS", "768")
                )
        msgs = build_messages(prompt, system_prompt, history_messages, messages)
        return await openai_complete_if_cache(
            llm_model_,
            prompt or msgs[-1]["content"],
            system_prompt=None,
            history_messages=[],
            messages=msgs,
            api_key=api_key_,
            base_url=base_url_,
            **kw,
        )

    embed_func = EmbeddingFunc(
        embedding_dim=int(embed_dim_),
        max_token_size=8192,
        func=lambda texts: openai_embed.func(
            texts, model=embed_model_, api_key=api_key_, base_url=embed_base_url_
        ),
    )

    # 先创建 LightRAG 实例并加载已有存储，再传给 RAGAnything
    # 这样 rag.lightrag 不为 None，可以直接查询已有知识库
    lightrag_instance = LightRAG(
        working_dir=working_dir_,
        llm_model_func=llm_func,
        embedding_func=embed_func,
    )
    run_async(lightrag_instance.initialize_storages())

    rag = RAGAnything(
        lightrag=lightrag_instance,
        config=config,
    )
    rag.doc_parser.check_installation = lambda: True
    return rag


# ════════════════════════════════════════════════
# 辅助：执行异步查询 + 证据上下文
# ════════════════════════════════════════════════

def run_query(rag, question, mode, **kwargs):
    return run_async(rag.aquery(question, mode=mode, **kwargs))


def _parse_entities_from_context(context_text: str | None) -> set[str]:
    """从 LightRAG 返回的 context 字符串里解析出实体名。"""
    if not context_text:
        return set()

    import re
    entities: set[str] = set()
    text = str(context_text)

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("---") or line.startswith("==="):
            continue
        # 匹配关系行 "src -> tgt ..." (优先，包含两个实体)
        if "->" in line:
            parts = line.split("->", 1)
            src = re.sub(r"^\W+", "", parts[0]).strip().strip('"').strip("'")
            tgt = re.split(r"[\[\(:,]", parts[1])[0].strip().strip('"').strip("'")
            for n in (src, tgt):
                if 1 < len(n) < 120:
                    entities.add(n)
            continue
        # 匹配实体描述行："entity_name (type): ..." 或 "entity_name: ..."
        m = re.match(r'^["\']?([A-Za-z0-9一-鿿][^:\n]{1,100}?)["\']?\s*(?:\([^)]*\)\s*)?:', line)
        if m:
            name = m.group(1).strip().strip('"').strip("'")
            # 过滤掉明显是描述性词语的行（全小写且包含空格通常是句子）
            if 1 < len(name) < 120 and not name.lower().startswith(("the ", "a ", "an ", "this ")):
                entities.add(name)
    return entities


def build_evidence_pyvis(G: nx.Graph, evidence_nodes: set[str], height: int) -> str | None:
    """从完整图谱里提取 evidence_nodes 及其 1-hop 邻居，渲染为 pyvis HTML。"""
    if not evidence_nodes or G is None:
        return None

    # 大小写模糊匹配：图里的节点名可能大小写不同
    g_nodes_lower = {n.lower(): n for n in G.nodes()}
    matched: set[str] = set()
    for e in evidence_nodes:
        exact = e if e in G.nodes() else g_nodes_lower.get(e.lower())
        if exact:
            matched.add(exact)

    if not matched:
        return None

    # 1-hop 邻居
    neighborhood: set[str] = set(matched)
    for n in list(matched):
        neighborhood.update(G.predecessors(n) if G.is_directed() else G.neighbors(n))
        neighborhood.update(G.successors(n) if G.is_directed() else [])

    sub = G.subgraph(neighborhood)
    if sub.number_of_nodes() == 0:
        return None

    is_directed = sub.is_directed()
    net = Network(
        height=f"{height}px",
        width="100%",
        directed=is_directed,
        bgcolor="#0f0f23",
        font_color="white",
        cdn_resources="in_line",
    )
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -80,
          "centralGravity": 0.008,
          "springLength": 130
        },
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 180}
      },
      "interaction": {"hover": true, "tooltipDelay": 80}
    }
    """)

    degree = dict(sub.degree())
    for node_id, data in sub.nodes(data=True):
        etype = data.get("entity_type", "unknown")
        is_evidence = node_id in matched
        color = "#FFD700" if is_evidence else _node_color(etype)
        border = "#ffffff" if is_evidence else "#33333388"
        desc = str(data.get("description", ""))[:200]
        title = (
            f"<b style='color:{color}'>{node_id}</b>"
            f"{_t('  ★ 命中') if is_evidence else ''}"
            f"<br><i>{etype}</i><br>{desc}"
        )
        size = (18 if is_evidence else 10) + min(degree.get(node_id, 1) * 2, 20)
        shape = "box" if str(etype).lower() == "step" else "dot"
        net.add_node(
            node_id,
            label=node_id[:28],
            title=title,
            color={"background": color, "border": border},
            size=size,
            shape=shape,
            font={"size": 12 if is_evidence else 10, "color": "white"},
        )

    for src, tgt, data in sub.edges(data=True):
        kw = str(data.get("keywords", ""))
        color = _edge_color(kw)
        width = 2.5 if kw.lower() in ("yes", "no", "next", "start") else 1.5
        title = f"<b>{kw}</b><br>{str(data.get('description',''))[:120]}"
        net.add_edge(
            src, tgt,
            title=title, label=kw[:12] if kw else "",
            color=color, width=width,
            arrows="to" if is_directed else "",
            font={"size": 10, "color": color},
        )

    return net.generate_html()


# ════════════════════════════════════════════════
# 辅助：加载并渲染知识图谱
# ════════════════════════════════════════════════

# FIM 实体类型颜色映射
_TYPE_COLORS = {
    "fault":            "#e74c3c",
    "fault_code":       "#c0392b",
    "fault_message":    "#e67e22",
    "procedure":        "#9b59b6",
    "step":             "#2980b9",
    "action":           "#1abc9c",
    "result":           "#27ae60",
    "component":        "#f39c12",
    "connector":        "#d35400",
    "document":         "#7f8c8d",
    "location":         "#16a085",
    "signal":           "#8e44ad",
    "cause":            "#c0392b",
    "prerequisite":     "#2c3e50",
    "safety_requirement": "#e74c3c",
    # 通用类型
    "concept":          "#3498db",
    "artifact":         "#95a5a6",
    "organization":     "#f1c40f",
    "person":           "#1abc9c",
    "geo":              "#27ae60",
    "event":            "#e67e22",
    "category":         "#9b59b6",
}
_DEFAULT_COLOR = "#bdc3c7"

# YES/NO 边颜色
_EDGE_COLORS = {
    "yes":  "#27ae60",
    "no":   "#e74c3c",
    "next": "#2980b9",
    "start": "#9b59b6",
}
_EDGE_DEFAULT = "#95a5a6"
_PLACEHOLDER_GRAPH_LABELS = {
    "source_entity",
    "target_entity",
    "relationship_description",
    "relationship_keywords",
    "entity_name",
    "entity_type",
    "unknown",
    "unknown_entity",
}


def _node_color(entity_type: str) -> str:
    return _TYPE_COLORS.get(str(entity_type).lower(), _DEFAULT_COLOR)


def _edge_color(keywords: str) -> str:
    kw = str(keywords).lower().strip()
    for k, c in _EDGE_COLORS.items():
        if k in kw:
            return c
    return _EDGE_DEFAULT


def _normalize_graph_token(value: str) -> str:
    return str(value or "").strip().strip('"').strip("'")


def _is_placeholder_graph_token(value: str) -> bool:
    text = _normalize_graph_token(value)
    if not text:
        return True

    lowered = text.lower()
    if lowered in _PLACEHOLDER_GRAPH_LABELS:
        return True

    if lowered.startswith("<") and lowered.endswith(">"):
        inner = lowered[1:-1].strip()
        if not inner:
            return True
        if inner in _PLACEHOLDER_GRAPH_LABELS:
            return True
        if any(token in inner for token in _PLACEHOLDER_GRAPH_LABELS):
            return True

    return False


def _sanitize_graph_for_display(G: nx.Graph) -> nx.Graph:
    if G is None:
        return G

    cleaned = G.copy()
    bad_nodes = [n for n in cleaned.nodes if _is_placeholder_graph_token(n)]
    if bad_nodes:
        cleaned.remove_nodes_from(bad_nodes)
    return cleaned


def graph_file_mtime_ns(working_dir_: str) -> int:
    graph_path = Path(working_dir_) / "graph_chunk_entity_relation.graphml"
    try:
        return graph_path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


@st.cache_data(show_spinner=_t("加载图谱 …"))
def load_graph(working_dir_: str, graph_mtime_ns: int = 0):
    gml_path = Path(working_dir_) / "graph_chunk_entity_relation.graphml"
    if not gml_path.exists():
        return None
    G = nx.read_graphml(str(gml_path))
    # Older LightRAG GraphML files were written with an undirected default.
    # Preserve their stored source -> target endpoints when loading them.
    if not G.is_directed():
        G = nx.DiGraph(G)
    if Path(working_dir_).parent.name == "Chapter_71_Power_Plant":
        seed_chapter71_flows(G)
    if Path(working_dir_).parent.name == "Chapter_25_EquipmentFurnishings_layout":
        source = Path(working_dir_).parent / CHAPTER25_SOURCE
        if source.is_file():
            try:
                seed_chapter25_faults(G, source.read_text(encoding="utf-8"))
            except ValueError:
                # A different manual revision must not inherit these curated answers.
                pass
    return _sanitize_graph_for_display(G)


def build_pyvis(G: nx.Graph, max_n: int, node_size: int, height: int,
                highlight_nodes: set | None = None) -> str:
    if G.number_of_nodes() == 0:
        return (
            f"<div style='color:white;background:#1a1a2e;height:{height}px;"
            "display:flex;align-items:center;justify-content:center;"
            "font-size:16px;'>"
            f"{_t('图谱里没有可展示的有效节点')}"
            "</div>"
        )

    is_directed = G.is_directed()
    net = Network(
        height=f"{height}px",
        width="100%",
        directed=is_directed,
        bgcolor="#1a1a2e",
        font_color="white",
        cdn_resources="in_line",
    )
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -60,
          "centralGravity": 0.005,
          "springLength": 120
        },
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 150}
      },
      "interaction": {"hover": true, "tooltipDelay": 100}
    }
    """)

    # 节点度数排序，取前 max_n 个
    degree = dict(G.degree())
    top_nodes = sorted(degree, key=lambda n: degree[n], reverse=True)[:max_n]
    subgraph = G.subgraph(top_nodes)

    for node_id, data in subgraph.nodes(data=True):
        etype = data.get("entity_type", "unknown")
        color = _node_color(etype)
        if highlight_nodes and node_id in highlight_nodes:
            color = "#FFD700"
        desc = str(data.get("description", ""))[:200]
        title = f"<b>{node_id}</b><br>{_t('类型')}: {etype}<br>{desc}"
        size = node_size + min(degree.get(node_id, 1) * 1.5, 25)
        net.add_node(
            node_id,
            label=node_id[:30],
            title=title,
            color=color,
            size=size,
            font={"size": 11},
        )

    for src, tgt, data in subgraph.edges(data=True):
        kw = data.get("keywords", "")
        color = _edge_color(kw)
        desc = data.get("description", "")[:120]
        title = f"{kw}<br>{desc}"
        net.add_edge(src, tgt, title=title, color=color,
                     label=kw[:12] if kw else "", width=1.5,
                     arrows="to" if is_directed else "")

    html = net.generate_html()
    return html


# ════════════════════════════════════════════════
# 主界面
# ════════════════════════════════════════════════

def page_heading(kicker: str, title: str, copy: str = "") -> None:
    title = _t(title)
    copy_html = f'<div class="fim-page-copy">{copy}</div>' if copy else ""
    st.markdown(
        f"""
        <div class="fim-page-heading">
            <div class="fim-page-kicker">{kicker}</div>
            <div class="fim-page-title">{title}</div>
            {copy_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── 智能问答 ──────────────────────────────────────
if active_page == "智能问答":
    page_heading("Fault Code Search", "故障码查询", _t("选择知识库并输入故障码，查看相关说明和视频参考。"))
    if not document_names:
        st.info(_t("暂无可检索的知识库，请联系维护人员上传文档并完成构建。"))
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "evidence_graphs" not in st.session_state:
        # 存储每轮回答对应的证据子图 HTML，与 messages 一一对应
        st.session_state.evidence_graphs = []
    show_graph_panels = graph_visual_mode != "关闭"

    with st.container(key="qa_document_switcher"):
        st.selectbox(_t("选择问答知识库"), document_names, key="qa_document_selector",
                     on_change=_sync_selected_document, args=("qa_document_selector",))

    with st.container(key="qa_input_area"):
        question = st.chat_input(_t("请输入故障码，例如：251-020-31"))
    if question and not extract_fault_codes(question):
        st.warning(_t("请输入有效的故障码，例如 251-020-31 或 710 010 51。"))
        st.stop()

    # 渲染历史消息 + 对应证据子图
    ev_iter = iter(st.session_state.evidence_graphs)
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_video_references(msg)
        if show_graph_panels and msg["role"] == "assistant":
            ev_html = next(ev_iter, None)
            if ev_html:
                with st.expander(_t("🔍 检索证据子图"), expanded=False):
                    st.components.v1.html(ev_html, height=402, scrolling=False)

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            G = load_graph(working_dir, graph_file_mtime_ns(working_dir))
            text_fast_result = try_text_fault_code_answer(working_dir, question, G)
            fast_result = text_fast_result or try_graph_fast_answer(G, question)
            graph_html = None
            evidence_nodes: set[str] = set()
            speed_presets = {
                "快速": {
                    "mode": "naive",
                    "top_k": 2,
                    "chunk_top_k": 3,
                    "max_entity_tokens": 1200,
                    "max_relation_tokens": 1600,
                    "max_total_tokens": 6000,
                    "response_type": "Single Paragraph",
                    "enable_rerank": False,
                },
                "标准": {
                    "mode": query_mode,
                    "top_k": 6,
                    "chunk_top_k": 8,
                    "max_entity_tokens": 2500,
                    "max_relation_tokens": 3000,
                    "max_total_tokens": 12000,
                    "response_type": "Multiple Paragraphs",
                    "enable_rerank": True,
                },
                "详细": {
                    "mode": "global",
                    "top_k": 8,
                    "chunk_top_k": 10,
                    "max_entity_tokens": 3500,
                    "max_relation_tokens": 4500,
                    "max_total_tokens": 18000,
                    "response_type": "Multiple Paragraphs",
                    "enable_rerank": True,
                },
            }
            query_profile = speed_presets[answer_speed]
            video_references = search_video_references(question, selected_document)

            if fast_result:
                answer = fast_result.answer
                st.markdown(answer)
                if text_fast_result is None:
                    st.caption(_t("快速图谱路径：未调用 LLM/API"))
                evidence_nodes = set(fast_result.evidence_nodes)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    **video_references,
                })

                if show_graph_panels and G is not None:
                    if graph_visual_mode == "证据子图":
                        graph_html = build_evidence_pyvis(G, evidence_nodes, height=400)
                    else:
                        graph_html = build_pyvis(
                            G, max_nodes, node_size_base, graph_height, evidence_nodes
                        )
                st.session_state.evidence_graphs.append(graph_html if show_graph_panels else None)
                if show_graph_panels:
                    if graph_html:
                        with st.expander((_t("🔍 检索证据子图") if graph_visual_mode == "证据子图" else _t("🕸️ 图谱可视化")), expanded=True):
                            if graph_visual_mode == "证据子图":
                                node_count = len(evidence_nodes)
                                st.caption(_t('命中实体（金色）: {0} 个 | 含 1-hop 邻居展开').format(node_count))
                            else:
                                st.caption(_t('当前文档：{0}').format(selected_document))
                            st.components.v1.html(graph_html, height=402, scrolling=False)
                    else:
                        st.info(_t("未能从图谱中定位证据节点"))
            elif not api_key:
                error = _t("模型服务尚未配置，请联系维护人员。")
                st.error(error)
                st.session_state.messages.append({
                    "role": "assistant", "content": error, **video_references,
                })
                st.session_state.evidence_graphs.append(None)
            else:
                with st.spinner(_t("正在检索知识库并生成回答 …")):
                    try:
                        rag = get_rag(
                            base_url.rstrip("/"), api_key,
                            llm_model, embed_base_url.rstrip("/"), embed_model, embed_dim,
                            working_dir, profile,
                        )
                        answer = run_query(
                            rag,
                            question,
                            query_profile["mode"],
                            top_k=query_profile["top_k"],
                            chunk_top_k=query_profile["chunk_top_k"],
                            max_entity_tokens=query_profile["max_entity_tokens"],
                            max_relation_tokens=query_profile["max_relation_tokens"],
                            max_total_tokens=query_profile["max_total_tokens"],
                            response_type=query_profile["response_type"],
                            enable_rerank=query_profile["enable_rerank"],
                            vlm_enhanced=False,
                        )
                        st.markdown((answer if answer else _t("_（未检索到相关内容）_")))
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer or _t("（未检索到相关内容）"),
                            **video_references,
                        })

                        # 生成证据子图
                        evidence_nodes = match_graph_nodes_from_text(
                            G,
                            [question, answer or ""],
                        )
                        if show_graph_panels and G is not None:
                            if graph_visual_mode == "证据子图":
                                graph_html = build_evidence_pyvis(G, evidence_nodes, height=400)
                            else:
                                graph_html = build_pyvis(
                                    G, max_nodes, node_size_base, graph_height, evidence_nodes
                                )
                        st.session_state.evidence_graphs.append(graph_html if show_graph_panels else None)

                        if show_graph_panels:
                            if graph_html:
                                with st.expander((_t("🔍 检索证据子图") if graph_visual_mode == "证据子图" else _t("🕸️ 图谱可视化")), expanded=True):
                                    if graph_visual_mode == "证据子图":
                                        node_count = len(evidence_nodes)
                                        st.caption(_t('命中实体（金色）: {0} 个 | 含 1-hop 邻居展开').format(node_count))
                                    else:
                                        st.caption(_t('当前文档：{0}').format(selected_document))
                                    st.components.v1.html(graph_html, height=402, scrolling=False)
                            else:
                                st.session_state.evidence_graphs[-1] = None
                                st.info(_t("未能从图谱中定位证据节点"))

                    except Exception as e:
                        err_detail = str(e) or repr(e)
                        err = _t("暂时无法完成查询，请稍后重试或联系维护人员。")
                        st.error(err)
                        with st.expander(_t("错误详情"), expanded=False):
                            st.code(traceback.format_exc())
                        st.session_state.messages.append({
                            "role": "assistant", "content": err, **video_references,
                        })
                        st.session_state.evidence_graphs.append(None)

            render_video_references(video_references)

    if st.session_state.messages:
        if st.button(_t("清空对话"), key="clear_chat"):
            st.session_state.messages = []
            st.session_state.evidence_graphs = []
            st.rerun()

# ── 知识图谱 ──────────────────────────────────────
if active_page == "知识图谱":
    page_heading("Knowledge Graph", "知识图谱", _t("当前手册：{0}").format(selected_document))

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])

    G = load_graph(working_dir, graph_file_mtime_ns(working_dir))

    if G is None:
        st.warning(_t('未找到图谱文件：{0}/graph_chunk_entity_relation.graphml').format(working_dir))
    else:
        total_nodes = G.number_of_nodes()
        total_edges = G.number_of_edges()

        with col_ctrl1:
            st.metric(_t("总节点数"), total_nodes)
        with col_ctrl2:
            st.metric(_t("总边数"), total_edges)
        with col_ctrl3:
            st.metric(_t("有向图"), (_t("是") if G.is_directed() else _t("否")))

        if total_nodes == 0:
            st.warning(_t("当前图谱没有可展示的有效节点；旧的占位符节点已被过滤。"))

        # 过滤控件
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            all_types = sorted({
                str(d.get("entity_type", "unknown")).lower()
                for _, d in G.nodes(data=True)
            })
            selected_types = st.multiselect(
                _t("按实体类型过滤（不选则显示全部）"),
                all_types,
                default=[],
            )
        with col_f2:
            search_node = st.text_input(_t("搜索节点名（高亮显示）"), "")

        # 过滤图谱
        if selected_types:
            nodes_filtered = [
                n for n, d in G.nodes(data=True)
                if str(d.get("entity_type", "")).lower() in selected_types
            ]
            G_display = G.subgraph(nodes_filtered)
        else:
            G_display = G

        highlight = set()
        if search_node:
            sq = search_node.lower()
            highlight = {n for n in G_display.nodes() if sq in n.lower()}
            if highlight:
                st.info(_t('找到 {0} 个匹配节点（金色高亮）').format(len(highlight)))

        with st.spinner(_t("渲染图谱 …")):
            html_content = build_pyvis(
                G_display, max_nodes, node_size_base, graph_height, highlight
            )
        st.components.v1.html(html_content, height=graph_height + 20, scrolling=False)

        # 图例
        st.markdown(_t("**颜色图例：**"))
        legend_cols = st.columns(5)
        legend_items = [
            ("step", "#2980b9", "步骤"),
            ("fault", "#e74c3c", "故障"),
            ("component", "#f39c12", "组件"),
            ("procedure", "#9b59b6", "程序"),
            ("result", "#27ae60", "结果"),
        ]
        for i, (etype, color, label) in enumerate(legend_items):
            label = _t(label)
            with legend_cols[i]:
                st.markdown(
                    f'<span style="background:{color};padding:2px 8px;'
                    f'border-radius:4px;color:white;font-size:12px">{label} ({etype})</span>',
                    unsafe_allow_html=True,
                )

        # 边图例
        st.markdown("")
        st.markdown(_t("**边颜色：** "
                    '<span style="color:#27ae60">■ YES</span>  '
                    '<span style="color:#e74c3c">■ NO</span>  '
                    '<span style="color:#2980b9">■ next</span>  '
                    '<span style="color:#9b59b6">■ start</span>  '
                    '<span style="color:#95a5a6">■ 其他</span>'),
                    unsafe_allow_html=True)

        # 高度数节点列表
        with st.expander(_t("📊 度数最高的 20 个节点")):
            degree_data = sorted(
                [(n, d.get("entity_type", "?"), G.degree(n))
                 for n, d in G.nodes(data=True)],
                key=lambda x: x[2], reverse=True
            )[:20]
            import pandas as pd
            st.dataframe(
                pd.DataFrame(degree_data, columns=[_t("节点名"), _t("类型"), _t("度数")]),
                use_container_width=True,
                hide_index=True,
            )

# ── 上传与抽取 ────────────────────────────────────
def _refresh_libraries() -> None:
    load_graph.clear()
    get_rag.clear()
    st.session_state["messages"] = []
    st.session_state["evidence_graphs"] = []


if active_page == "视频参考管理":
    page_heading("Video References", "视频参考管理")
    render_video_management(document_names)


if active_page == "知识库管理":
    page_heading("Knowledge Base Management", "知识库管理", _t("上传文档构建知识库，或管理已有知识库。"))
    render_knowledge_catalog(_ROOT, _refresh_libraries)
    st.divider()
    st.subheader(_t("上传文档并构建知识库"))
    uploaded_pdf = st.file_uploader(_t("选择 PDF 文件"), type=["pdf"], key="pdf_uploader")
    default_name = Path(uploaded_pdf.name).stem if uploaded_pdf else ""
    upload_name = st.text_input(
        _t("文档名称（用于输出目录和切换问答）"),
        value=default_name,
        help=_t("建议使用英文、数字、下划线或短横线。"),
    )
    safe_name_preview = safe_name(upload_name)
    existing_output = output_base / safe_name_preview if safe_name_preview else None
    existing_rag_dir = existing_output / "rag_storage" if existing_output else None
    existing_graph = existing_rag_dir / "graph_chunk_entity_relation.graphml" if existing_rag_dir else None
    existing_status = (
        read_doc_status(existing_rag_dir, safe_name_preview)
        if existing_rag_dir and safe_name_preview
        else None
    )
    graph_already_exists = bool(existing_graph and existing_graph.exists())
    existing_status_text = (
        str(existing_status.get("status", "unknown")).lower()
        if existing_status
        else "unknown"
    )
    existing_graph_is_ready = graph_already_exists and existing_status_text == "processed"
    force_reextract = False
    if graph_already_exists:
        graph_size = existing_graph.stat().st_size
        if existing_graph_is_ready:
            st.success(_t('已存在知识图谱：{0} ({1} bytes)').format(existing_graph, graph_size))
        else:
            err_msg = existing_status.get("error_msg", "") if existing_status else ""
            st.warning(
                (_t('已存在 graphml，但 doc_status={0}，可能是失败时留下的半成品。').format(existing_status_text) + (_t(' 错误：{0}').format(err_msg) if err_msg else ""))
            )
            st.info(
                _t("建议先在终端使用 --resume-text-only 续跑入库；如果要从 PDF 重新解析，"
                "再勾选下面的强制重新抽取。")
            )
        force_reextract = st.checkbox(
            _t("强制重新抽取到同名输出目录"),
            value=False,
            help=_t("仅当已有 graphml 且 doc_status=processed 时，不勾选才会直接使用已有图谱。"),
        )
    upload_page_count = None
    if uploaded_pdf is not None:
        try:
            from pypdf import PdfReader

            upload_page_count = len(PdfReader(uploaded_pdf).pages)
            st.info(_t('文档共 {0} 页（页码范围：0–{1}）').format(upload_page_count, upload_page_count - 1))
        except Exception as exc:
            st.warning(_t('无法读取 PDF 页数：{0}').format(exc))

    extract_device = st.selectbox(
        _t("MinerU 解析设备"), ["cpu", "cuda"], index=0,
        help=_t("两张 GPU 已分别运行 Qwen 和 BGE 时，建议使用 CPU 避免显存争用。"),
    )
    max_upload_page = max((upload_page_count or 1) - 1, 0)
    page_col_start, page_col_end = st.columns(2)
    with page_col_start:
        upload_start_page = st.number_input(
            _t("起始页（从 0 开始）"), min_value=0, max_value=max_upload_page,
            value=0, step=1,
        )
    with page_col_end:
        upload_end_page = st.number_input(
            _t("结束页（包含该页）"), min_value=0, max_value=max_upload_page,
            value=max_upload_page, step=1,
        )

    if st.button(_t("开始抽取并建立知识图谱"), type="primary", disabled=not upload_page_count):
        document_name = safe_name(upload_name)
        if not document_name:
            st.error(_t("请填写有效的文档名称。"))
        elif upload_start_page > upload_end_page:
            st.error(_t("起始页不能大于结束页。"))
        else:
            upload_dir = _ROOT / "docs" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = upload_dir / f"{document_name}.pdf"
            doc_output = output_base / document_name
            graph_file = doc_output / "rag_storage" / "graph_chunk_entity_relation.graphml"
            current_status = read_doc_status(doc_output / "rag_storage", document_name)
            current_status_text = (
                str(current_status.get("status", "unknown")).lower()
                if current_status
                else "unknown"
            )
            current_graph_is_ready = graph_file.exists() and current_status_text == "processed"
            if current_graph_is_ready and not force_reextract:
                load_graph.clear()
                st.info(_t('已存在知识图谱，未重复抽取：{0}').format(graph_file))
                st.info(_t("请在左侧‘当前问答文档’中选择该文档，然后切换到‘智能问答’或‘知识图谱’。"))
            elif graph_file.exists() and not force_reextract:
                st.error(
                    _t('已有 graphml 但 doc_status={0}，这不是可用的完成图谱。请勾选强制重新抽取，或在终端执行 --resume-text-only 续跑入库。').format(current_status_text)
                )
            else:
                try:
                    pdf_path, doc_output = save_document_upload(_ROOT, document_name, uploaded_pdf.getvalue())
                except (ValueError, OSError) as exc:
                    st.error(_t("操作失败：{0}").format(_t(str(exc))))
                    st.stop()
                command = [
                    sys.executable,
                    str(_ROOT / "examples" / "fim_b_table_pdf_kg.py"),
                    str(pdf_path),
                    "--output-root", str(doc_output),
                    "--doc-id", document_name,
                    "--extraction-profile", profile,
                    "--device", extract_device,
                    "--start-page", str(int(upload_start_page)),
                    "--end-page", str(int(upload_end_page)),
                ]
                extraction_env = os.environ.copy()
                extraction_env.update({
                    "LLM_MODEL": llm_model, "LLM_BINDING_HOST": base_url,
                    "LLM_BINDING_API_KEY": api_key, "EMBEDDING_MODEL": embed_model,
                    "EMBEDDING_BINDING_HOST": embed_base_url, "EMBEDDING_BINDING_API_KEY": api_key,
                })
                with st.spinner(_t('正在抽取 {0}，模型处理可能需要几分钟 …').format(document_name)):
                    result = subprocess.run(
                        command, cwd=str(_ROOT), capture_output=True, text=True,
                        env=extraction_env,
                    )
                if result.returncode == 0:
                    _refresh_libraries()
                    st.session_state["management_notice"] = "知识库构建完成，可切换到智能问答查询。"
                    st.rerun()
                else:
                    st.error(_t("抽取失败，请查看下方日志。"))
                    st.code((result.stdout + "\n" + result.stderr)[-8000:])


# ── 配置信息 ──────────────────────────────────────
if active_page == "配置信息":
    page_heading("System Configuration", "配置信息", _t("当前手册：{0}").format(selected_document))

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(_t("**RAGAnythingConfig 参数**"))
        config_info = {
            "working_dir": working_dir,
            "parser": "mineru",
            "parse_method": "auto",
            "extraction_profile": profile,
            "graph_directed": str(profile == PROFILE_FIM),
            "enable_image_processing": "False",
            "enable_table_processing": "True",
            "enable_equation_processing": "False",
        }
        for key, value in config_info.items():
            st.markdown(f"- **{key}**: `{value}`")

    with col_b:
        st.markdown(_t("**可用 Prompt Keys**"))
        prompt_keys = list(RAGANYTHING_PROMPTS.keys())
        st.markdown("\n".join(f"- `{key}`" for key in prompt_keys))

    st.divider()
    st.markdown(_t("**FIM 实体类型**"))
    fim_types = RAGANYTHING_PROMPTS.get("FIM_ENTITY_TYPES", [])
    st.markdown(" | ".join(f"`{entity_type}`" for entity_type in fim_types))

    st.divider()
    st.markdown(_t("**Profile 说明**"))
    st.markdown(
        _t("""
| Profile | 实体类型 | 图方向 | 适用场景 |
|---------|---------|--------|---------|
| `default` | organization / person / geo / event / category | 无向 | 通用文档 |
| `fim` | fault / step / component / procedure / ... | **有向** | 航空故障隔离手册 |
        """)
    )

    info_graph = load_graph(working_dir, graph_file_mtime_ns(working_dir))
    if info_graph is not None:
        total_nodes = info_graph.number_of_nodes()
        total_edges = info_graph.number_of_edges()
        st.divider()
        st.markdown(
            _t('**已加载图谱** `{0}` - {1} 节点 / {2} 边').format(working_dir, total_nodes, total_edges)
        )
        with st.expander(_t("实体类型分布")):
            from collections import Counter

            import pandas as pd

            type_counts = Counter(
                str(data.get("entity_type", "unknown")).lower()
                for _, data in info_graph.nodes(data=True)
            )
            df_types = pd.DataFrame(
                sorted(type_counts.items(), key=lambda item: item[1], reverse=True),
                columns=[_t("实体类型"), _t("数量")],
            )
            st.dataframe(df_types, width="stretch", hide_index=True)

