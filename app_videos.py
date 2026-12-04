from __future__ import annotations

import logging
import json
import os
import re
from pathlib import Path

from app_i18n import get_language, translate as _t


logger = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v"}
_SEPARATOR = r"[\s_\-\u2010-\u2015]*"
_FAULT_CODE = re.compile(
    rf"(?<![a-z0-9])(?:[a-z]\d{{4,6}}|\d{{3}}{_SEPARATOR}\d{{3}}{_SEPARATOR}\d{{2}})(?![a-z0-9])",
    re.IGNORECASE,
)


def video_library_dir() -> Path:
    directory = Path(os.getenv("FIM_VIDEO_LIBRARY_DIR", "videos")).expanduser()
    if not directory.is_absolute():
        directory = APP_DIR / directory
    return directory.resolve()


def extract_fault_codes(text: str) -> list[str]:
    """识别 FIM 数字故障码和 C01288 等编号，兼容中文紧邻编号。"""
    codes = []
    for match in _FAULT_CODE.finditer(text):
        code = re.sub(r"[^a-z0-9]", "", match.group(0).lower())
        if code.isdigit():
            code = f"{code[:3]}-{code[3:6]}-{code[6:]}"
        else:
            code = code.upper()
        if code not in codes:
            codes.append(code)
    return codes


def _normalize_name(text: str) -> str:
    return re.sub(r"[\s_\-\u2010-\u2015]+", " ", text).strip().lower()


def search_video_references(question: str, knowledge_base: str | None = None) -> dict:
    """仅匹配实际存在的视频文件；故障码按完整编号匹配。"""
    codes = extract_fault_codes(question)
    result = {"fault_codes": codes, "videos": []}
    directory = video_library_dir()
    if not directory.is_dir():
        return result
    metadata = {}
    try:
        records = json.loads((directory / 'sources.json').read_text(encoding='utf-8'))
        metadata = {v['filename']: v for v in records if isinstance(v, dict) and 'filename' in v}
    except (OSError, ValueError, TypeError):
        pass
    normalized_question = _normalize_name(question)
    try:
        limit = max(1, min(int(os.getenv("FIM_VIDEO_TOP_N", "5")), 20))
    except ValueError:
        logger.warning("FIM_VIDEO_TOP_N 不是整数，使用默认值 5")
        limit = 5
    try:
        for path in sorted(directory.iterdir(), key=lambda item: item.name.lower()):
            if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
                continue
            # 不向播放器暴露链接到视频库以外的文件。
            if path.resolve().parent != directory:
                continue
            source = metadata.get(path.name, {})
            if knowledge_base and source.get('knowledge_base') and source['knowledge_base'] != knowledge_base:
                continue
            file_codes = extract_fault_codes(path.stem)
            stored_codes = source.get('fault_codes') or [source.get('fault_code', '')]
            if isinstance(stored_codes, list):
                for value in stored_codes:
                    file_codes.extend(code for code in extract_fault_codes(str(value)) if code not in file_codes)
            matched_codes = [code for code in codes if code in file_codes]
            name = _normalize_name(path.stem)
            name_match = not file_codes and len(name) >= 5 and re.search(
                rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", normalized_question
            )
            if not matched_codes and not name_match:
                continue
            result["videos"].append({
                "source": "library",
                "title": source.get('title_zh') or path.stem,
                "filename": path.name,
                "fault_codes": matched_codes,
            })
            if len(result["videos"]) >= limit:
                break
    except OSError:
        logger.warning("无法读取视频库：%s", directory, exc_info=True)
    return result


def render_video_references(message: dict) -> None:
    """通过 Streamlit 自带媒体服务播放文件，无需额外启动后端。"""
    import streamlit as st

    videos = message.get("videos", [])
    if not videos:
        if message.get("fault_codes"):
            st.caption(_t("视频参考：暂无与该故障码匹配的本地视频。"))
        return

    directory = video_library_dir()
    metadata = {}
    try:
        items = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
        metadata = {item["filename"]: item for item in items if isinstance(item, dict) and "filename" in item}
    except (OSError, ValueError, TypeError):
        pass

    st.markdown(_t("#### 视频参考"))
    st.caption(_t("相关部件操作演示；具体适用机型和范围见视频说明。"))
    for video in videos:
        path = (directory / video["filename"]).resolve()
        source = metadata.get(video["filename"], {})
        title = (source.get("title") if get_language() == "en" else None) or video["title"]
        st.markdown(f"**{title}**")
        if (path.parent != directory or path.suffix.lower() not in VIDEO_EXTENSIONS
                or not path.is_file()):
            st.caption(_t("该视频文件已移除或不可访问。"))
            continue
        video_format = {".webm": "video/webm", ".mov": "video/quicktime"}.get(path.suffix.lower(), "video/mp4")
        try:
            st.video(str(path), format=video_format)
        except OSError:
            st.caption(_t("暂时无法读取该视频文件。"))
            continue
        if source.get("scope"):
            st.caption(_t(source["scope"]))
        url = source.get("source_page", "")
        if url.startswith(("https://", "http://")):
            st.markdown(_t('[查看视频来源]({0})').format(url))
