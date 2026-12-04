"""Filesystem operations for the maintenance workspace.

Deletions move resources into a hidden .trash directory. Knowledge-base names
and video names are single path components; external symlinks are never managed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app_videos import VIDEO_EXTENSIONS, extract_fault_codes

_LOCK = threading.RLock()


def safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", value.strip()).strip("._")[:100]


def _child(directory: Path, name: str) -> Path:
    if not name or name in {".", ".."} or Path(name).name != name or "/" in name or "\\" in name or name.startswith('.'):
        raise ValueError("无效的资源名称。")
    directory = directory.resolve()
    path = directory / name
    if path.is_symlink() or path.resolve().parent != directory:
        raise ValueError("资源路径不在允许的目录中。")
    return path


def list_knowledge_bases(output: Path, *, ready_only: bool = False) -> list[dict]:
    if not output.is_dir():
        return []
    items = []
    for path in sorted(output.iterdir(), key=lambda p: p.name.lower()):
        if path.name.startswith('.') or not path.is_dir() or path.is_symlink():
            continue
        storage = path / 'rag_storage'
        graph = storage / 'graph_chunk_entity_relation.graphml'
        if storage.is_symlink() or graph.is_symlink():
            continue
        ready = graph.is_file()
        status_file = storage / 'kv_store_doc_status.json'
        if ready and status_file.is_file():
            try:
                statuses = [v.get('status') for v in json.loads(status_file.read_text(encoding='utf-8')).values()
                            if isinstance(v, dict)]
                if statuses and 'processed' not in statuses:
                    ready = False
            except (OSError, ValueError, AttributeError):
                ready = False
        if ready_only and not ready:
            continue
        if not ready and not (storage.is_dir() or (path / 'mineru_parse').is_dir()):
            continue
        items.append({'name': path.name, 'storage': str(storage), 'ready': ready})
    return items


def delete_knowledge_base(output: Path, upload_dir: Path, name: str) -> Path:
    with _LOCK:
        path = _child(output, name)
        if name not in {item['name'] for item in list_knowledge_bases(output)}:
            raise ValueError('知识库不存在。')
        uploaded = _child(upload_dir, name + '.pdf')
        trash = output.resolve() / '.trash'
        if trash.is_symlink():
            raise ValueError('资源路径不在允许的目录中。')
        archive = trash / uuid.uuid4().hex
        archive.mkdir(parents=True)
        path.rename(archive / name)
        if uploaded.is_file():
            uploaded.rename(archive / uploaded.name)
        return archive


def save_document_upload(root: Path, name: str, content: bytes) -> tuple[Path, Path]:
    if safe_name(name) != name or not name:
        raise ValueError('无效的资源名称。')
    output = _child(root / 'output', name)
    upload_dir = root / 'docs/uploads'
    upload_dir.mkdir(parents=True, exist_ok=True)
    uploaded = _child(upload_dir, name + '.pdf')
    uploaded.write_bytes(content)
    return uploaded, output


def load_video_metadata(directory: Path) -> list[dict]:
    path = directory / 'sources.json'
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list) or any(not isinstance(v, dict) for v in data):
        raise ValueError('视频元数据格式错误，请先检查 sources.json。')
    return data


def _save_metadata(directory: Path, records: list[dict]) -> None:
    temporary = directory / ('.sources-' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, directory / 'sources.json')
    finally:
        temporary.unlink(missing_ok=True)


def list_videos(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    metadata = {v.get('filename'): v for v in load_video_metadata(directory)}
    items = []
    for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        item = dict(metadata.get(path.name, {}))
        item.update(filename=path.name, size_bytes=path.stat().st_size)
        item.setdefault('fault_codes', extract_fault_codes(path.stem))
        items.append(item)
    return items


def save_video(directory: Path, *, original_name: str, content: bytes, knowledge_base: str,
               fault_code: str, title: str, scope: str = '', source_page: str = '') -> dict:
    codes = extract_fault_codes(fault_code)
    suffix = Path(original_name).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError('不支持的视频格式。')
    if not codes:
        raise ValueError('请输入有效的故障码。')
    if not content:
        raise ValueError('视频文件不能为空。')
    if not knowledge_base:
        raise ValueError('请选择知识库。')
    if source_page and not source_page.startswith(('http://', 'https://')):
        raise ValueError('来源链接须以 http:// 或 https:// 开头。')
    with _LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        metadata = load_video_metadata(directory)
        label = safe_name(title or Path(original_name).stem) or 'video'
        filename = '_'.join(codes) + '_' + label + '_' + uuid.uuid4().hex[:8] + suffix
        path = _child(directory, filename)
        record = {
            'filename': filename, 'fault_codes': codes, 'fault_code': codes[0],
            'knowledge_base': knowledge_base, 'title': title.strip() or label,
            'title_zh': title.strip() or label, 'scope': scope.strip(),
            'source_page': source_page.strip(), 'publisher': 'Maintenance upload',
            'downloaded_on': datetime.now(timezone.utc).date().isoformat(),
            'size_bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest(),
        }
        path.write_bytes(content)
        try:
            _save_metadata(directory, [*metadata, record])
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return record


def delete_video(directory: Path, filename: str) -> Path:
    with _LOCK:
        path = _child(directory, filename)
        if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
            raise ValueError('视频文件不存在。')
        metadata = load_video_metadata(directory)
        trash = directory.resolve() / '.trash'
        if trash.is_symlink():
            raise ValueError('资源路径不在允许的目录中。')
        archive = trash / uuid.uuid4().hex
        archive.mkdir(parents=True)
        path.rename(archive / filename)
        try:
            _save_metadata(directory, [v for v in metadata if v.get('filename') != filename])
        except Exception:
            (archive / filename).rename(path)
            raise
        (archive / 'sources.json').write_text(
            json.dumps([v for v in metadata if v.get('filename') == filename], ensure_ascii=False, indent=2), encoding='utf-8'
        )
        return archive
