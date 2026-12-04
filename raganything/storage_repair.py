from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_GRAPH_NS = "http://graphml.graphdrawing.org/xmlns"
ET.register_namespace("", _GRAPH_NS)

_PLACEHOLDER_TOKENS = {
    "source_entity",
    "target_entity",
    "relationship_description",
    "relationship_keywords",
    "entity_name",
    "entity_type",
    "unknown",
    "unknown_entity",
}


def _normalize_token(value: Any) -> str:
    return str(value or "").strip().strip('"').strip("'")


def _is_placeholder_token(value: Any) -> bool:
    text = _normalize_token(value)
    if not text:
        return True

    lowered = text.lower()
    if lowered in _PLACEHOLDER_TOKENS:
        return True

    if lowered.startswith("<") and lowered.endswith(">"):
        inner = lowered[1:-1].strip()
        if not inner:
            return True
        if inner in _PLACEHOLDER_TOKENS:
            return True
        if any(token in inner for token in _PLACEHOLDER_TOKENS):
            return True

    return False


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False),
        encoding="utf-8",
    )


def _json_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        rows = payload.get("data")
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def _chunk_items(payload: Any) -> list[tuple[str, str, str]]:
    if not isinstance(payload, dict):
        return []

    items: list[tuple[str, str, str]] = []
    for chunk_id, value in payload.items():
        content = ""
        file_path = ""
        if isinstance(value, dict):
            content = _normalize_token(value.get("content"))
            file_path = _normalize_token(value.get("file_path"))
        else:
            content = _normalize_token(value)
        if chunk_id and content:
            items.append((str(chunk_id), content, file_path))
    return items


def _first_key(payload: Any, default: str) -> str:
    if isinstance(payload, dict):
        for key in payload.keys():
            if key not in {"data", "matrix", "embedding_dim"}:
                return str(key)
    return default


def _clean_heading(value: str) -> str:
    text = _normalize_token(value)
    text = re.sub(r"^#+\s*", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -:\t")
    return text


def _title_case_upper_heading(value: str) -> str:
    text = _clean_heading(value)
    if text.isupper():
        return text.title()
    return text


def _doc_root_from_chunks(chunks: list[tuple[str, str, str]], default: str) -> str:
    for _, content, _ in chunks[:3]:
        lines = [_clean_heading(line) for line in content.splitlines()]
        lines = [line for line in lines if line]
        for index, line in enumerate(lines):
            chapter_match = re.match(r"^CHAPTER\s+(\d+[A-Za-z]?)$", line, re.IGNORECASE)
            if not chapter_match:
                continue
            for candidate in lines[index + 1 : index + 6]:
                if len(candidate) >= 4 and not candidate.lower().startswith("737-"):
                    return f"Chapter {chapter_match.group(1)} {_title_case_upper_heading(candidate)}"
            return f"Chapter {chapter_match.group(1)}"

    return _clean_heading(default.replace("_", " ")) or "Document"


def _extract_headings_from_chunk(content: str) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()

    for raw_line in content.splitlines():
        line = _clean_heading(raw_line)
        if not line or len(line) > 140:
            continue

        is_heading = False
        if raw_line.lstrip().startswith("#"):
            is_heading = True
        elif re.match(r"^\d{3}\.\s+\S.{4,120}$", line):
            is_heading = True
        elif re.match(r"^[0-9A-Z][0-9A-Z /()\\-]{4,80}$", line) and any(
            ch.isalpha() for ch in line
        ):
            is_heading = True
        elif "Fault Isolation Procedure" in line:
            is_heading = True
        elif re.match(r"^\d{2}-[A-Z0-9][A-Z0-9 /\\-]{4,80}$", line):
            is_heading = True

        if not is_heading:
            continue

        heading = _title_case_upper_heading(line)
        heading = re.sub(r"\s+", " ", heading).strip()
        if heading and heading.lower() not in seen:
            seen.add(heading.lower())
            headings.append(heading)
        if len(headings) >= 8:
            break

    return headings


def _derive_rows_from_chunks(
    chunks: list[tuple[str, str, str]], doc_key: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not chunks:
        return [], []

    now = int(time.time())
    root = _doc_root_from_chunks(chunks, doc_key)
    default_file_path = next((file_path for _, _, file_path in chunks if file_path), "")
    entity_rows: list[dict[str, Any]] = [
        {
            "__created_at__": now,
            "__write_seq__": now,
            "entity_name": root,
            "entity_type": "document",
            "content": f"Document root derived from parsed text chunks for {doc_key}.",
            "source_id": chunks[0][0],
            "file_path": default_file_path,
        }
    ]
    relation_rows: list[dict[str, Any]] = []
    seen_entities = {root.lower()}
    previous_entity: str | None = None

    def add_entity(name: str, chunk_id: str, content: str, file_path: str, seq: int) -> None:
        lowered = name.lower()
        if lowered in seen_entities:
            return
        seen_entities.add(lowered)
        entity_rows.append(
            {
                "__created_at__": now,
                "__write_seq__": now + seq,
                "entity_name": name,
                "entity_type": "section",
                "content": content[:500],
                "source_id": chunk_id,
                "file_path": file_path,
            }
        )

    def add_relation(
        src: str,
        tgt: str,
        relation_type: str,
        description: str,
        chunk_id: str,
        file_path: str,
        weight: float,
    ) -> None:
        relation_rows.append(
            {
                "src_id": src,
                "tgt_id": tgt,
                "keywords": relation_type,
                "description": description,
                "content": description,
                "source_id": chunk_id,
                "file_path": file_path,
                "weight": weight,
                "created_at": now,
            }
        )

    seq = 1
    for chunk_id, content, file_path in chunks:
        chunk_title = f"{doc_key} {chunk_id.rsplit('-', 1)[-1]}"
        add_entity(chunk_title, chunk_id, content, file_path, seq)
        add_relation(
            root,
            chunk_title,
            "contains_chunk",
            f"{root} contains parsed chunk {chunk_id}.",
            chunk_id,
            file_path,
            5.0,
        )
        seq += 1

        for heading in _extract_headings_from_chunk(content):
            add_entity(heading, chunk_id, content, file_path, seq)
            add_relation(
                root,
                heading,
                "contains_section",
                f"{root} contains or discusses section {heading}.",
                chunk_id,
                file_path,
                7.0,
            )
            add_relation(
                heading,
                chunk_title,
                "mentioned_in",
                f"{heading} is mentioned in parsed chunk {chunk_id}.",
                chunk_id,
                file_path,
                6.0,
            )
            if previous_entity and previous_entity != heading:
                add_relation(
                    previous_entity,
                    heading,
                    "next_in_document",
                    f"{heading} appears near or after {previous_entity} in the document.",
                    chunk_id,
                    file_path,
                    4.0,
                )
            previous_entity = heading
            seq += 1

        if len(entity_rows) >= 100:
            break

    return entity_rows, relation_rows


def _graph_key_map(root: ET.Element, scope: str) -> dict[str, str]:
    ns = {"g": _GRAPH_NS}
    mapping: dict[str, str] = {}
    for key in root.findall("g:key", ns):
        if key.get("for") != scope:
            continue
        attr_name = key.get("attr.name")
        key_id = key.get("id")
        if attr_name and key_id:
            mapping[attr_name] = key_id
    return mapping


def _node_attr(node: ET.Element, key_id: str) -> ET.Element | None:
    for data in node.findall(f"{{{_GRAPH_NS}}}data"):
        if data.get("key") == key_id:
            return data
    return None


def _set_node_data(node: ET.Element, key_id: str, value: Any) -> None:
    data = _node_attr(node, key_id)
    if data is None:
        data = ET.SubElement(node, f"{{{_GRAPH_NS}}}data", {"key": key_id})
    data.text = "" if value is None else str(value)


def _edge_attr(edge: ET.Element, key_id: str) -> ET.Element | None:
    for data in edge.findall(f"{{{_GRAPH_NS}}}data"):
        if data.get("key") == key_id:
            return data
    return None


def _set_edge_data(edge: ET.Element, key_id: str, value: Any) -> None:
    data = _edge_attr(edge, key_id)
    if data is None:
        data = ET.SubElement(edge, f"{{{_GRAPH_NS}}}data", {"key": key_id})
    data.text = "" if value is None else str(value)


def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        children = list(elem)
        for child in children:
            _indent_xml(child, level + 1)
        if not children[-1].tail or not children[-1].tail.strip():
            children[-1].tail = indent
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = indent


def ensure_directed_graphml(graph_path: Path | str) -> bool:
    """Mark an existing GraphML graph as directed without changing its edges."""
    graph_path = Path(graph_path)
    if not graph_path.exists():
        return False

    tree = ET.parse(graph_path)
    root = tree.getroot()
    graph = root.find(f"{{{_GRAPH_NS}}}graph")
    if graph is None:
        return False

    if graph.get("edgedefault") == "directed":
        return True

    graph.set("edgedefault", "directed")
    _indent_xml(root)
    tree.write(graph_path, encoding="utf-8", xml_declaration=True)
    return True


def _ensure_node(
    graph: ET.Element,
    node_id: str,
    key_map: dict[str, str],
    *,
    entity_type: str = "chunk",
    description: str = "",
    source_id: str = "",
    file_path: str = "",
    created_at: int | None = None,
) -> ET.Element:
    ns_node_id = _normalize_token(node_id)
    for node in graph.findall(f"{{{_GRAPH_NS}}}node"):
        if node.get("id") == ns_node_id:
            _set_node_data(node, key_map["entity_id"], ns_node_id)
            _set_node_data(node, key_map["source_id"], source_id)
            _set_node_data(node, key_map["description"], description)
            _set_node_data(node, key_map["entity_type"], entity_type)
            _set_node_data(node, key_map["file_path"], file_path)
            _set_node_data(node, key_map["created_at"], created_at or int(time.time()))
            if "truncate" in key_map:
                _set_node_data(node, key_map["truncate"], "")
            return node

    node = ET.SubElement(graph, f"{{{_GRAPH_NS}}}node", {"id": ns_node_id})
    _set_node_data(node, key_map["entity_id"], ns_node_id)
    _set_node_data(node, key_map["source_id"], source_id)
    _set_node_data(node, key_map["description"], description)
    _set_node_data(node, key_map["entity_type"], entity_type)
    _set_node_data(node, key_map["file_path"], file_path)
    _set_node_data(node, key_map["created_at"], created_at or int(time.time()))
    if "truncate" in key_map:
        _set_node_data(node, key_map["truncate"], "")
    return node


def _edge_exists(graph: ET.Element, source: str, target: str) -> bool:
    source = _normalize_token(source)
    target = _normalize_token(target)
    for edge in graph.findall(f"{{{_GRAPH_NS}}}edge"):
        if edge.get("source") == source and edge.get("target") == target:
            return True
    return False


def _add_edge(
    graph: ET.Element,
    source: str,
    target: str,
    key_map: dict[str, str],
    *,
    weight: float = 1.0,
    description: str = "",
    keywords: str = "",
    source_id: str = "",
    file_path: str = "",
    created_at: int | None = None,
) -> None:
    source = _normalize_token(source)
    target = _normalize_token(target)
    if not source or not target or source == target:
        return
    if _edge_exists(graph, source, target):
        return

    edge = ET.SubElement(graph, f"{{{_GRAPH_NS}}}edge", {"source": source, "target": target})
    _set_edge_data(edge, key_map["weight"], weight)
    _set_edge_data(edge, key_map["description"], description)
    _set_edge_data(edge, key_map["keywords"], keywords)
    _set_edge_data(edge, key_map["source_id"], source_id)
    _set_edge_data(edge, key_map["file_path"], file_path)
    _set_edge_data(edge, key_map["created_at"], created_at or int(time.time()))
    if "truncate" in key_map:
        _set_edge_data(edge, key_map["truncate"], "")


def _entity_label_without_kind(entity_name: str) -> str:
    return re.sub(r"\s+\([^)]*\)\s*$", "", _normalize_token(entity_name)).strip()


def _entity_kind(entity_name: str) -> str:
    match = re.search(r"\(([^)]*)\)\s*$", _normalize_token(entity_name))
    return match.group(1).strip().lower() if match else "entity"


def _topic_key(entity_name: str) -> str:
    label = _entity_label_without_kind(entity_name).lower()
    label = re.sub(r"^\d{3}\.\s*", "", label)
    label = label.replace("&", " and ")
    label = re.sub(r"\b(header|footer|manual|table|page number|page_number)\b", " ", label)
    label = re.sub(r"[^a-z0-9]+", " ", label)
    return re.sub(r"\s+", " ", label).strip()


def _is_noisy_leaf(entity_name: str) -> bool:
    label = _entity_label_without_kind(entity_name).lower()
    return label in {
        "footer",
        "footer content",
        "header",
        "header content analysis",
        "descriptive name for this footer",
    } or label.startswith("footer_")


def _is_task_entity(entity_name: str) -> bool:
    label = _entity_label_without_kind(entity_name).lower()
    return bool(re.match(r"^\d{3}\.\s+", label)) or "fault isolation" in label


def _choose_root_entity(entity_rows: list[dict[str, Any]]) -> str | None:
    names = [
        _normalize_token(row.get("entity_name"))
        for row in entity_rows
        if not _is_placeholder_token(row.get("entity_name"))
    ]
    priorities = [
        "chapter 25 fault isolation manual",
        "chapter 25 equipment furnishings",
        "fault isolation manual",
        "737-600/700/800/900 fault isolation manual",
    ]
    for priority in priorities:
        for name in names:
            if priority in _entity_label_without_kind(name).lower():
                return name
    return names[0] if names else None


def _derive_entity_relations(
    entity_rows: list[dict[str, Any]], *, directed: bool = True
) -> list[dict[str, Any]]:
    valid_rows = [
        row
        for row in entity_rows
        if not _is_placeholder_token(row.get("entity_name"))
    ]
    root_entity = _choose_root_entity(valid_rows)
    if not root_entity:
        return []

    by_name: dict[str, dict[str, Any]] = {}
    for row in valid_rows:
        name = _normalize_token(row.get("entity_name"))
        by_name.setdefault(name, row)

    relations: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add_relation(
        src: str,
        tgt: str,
        relation_type: str,
        description: str,
        *,
        weight: float = 6.0,
    ) -> None:
        src = _normalize_token(src)
        tgt = _normalize_token(tgt)
        if not src or not tgt or src == tgt:
            return
        key = (src, tgt, relation_type)
        reverse_key = (tgt, src, relation_type)
        if key in seen or (not directed and reverse_key in seen):
            return
        seen.add(key)
        row = by_name.get(src) or by_name.get(tgt) or {}
        relations.append(
            {
                "src_id": src,
                "tgt_id": tgt,
                "keywords": relation_type,
                "description": description,
                "source_id": _normalize_token(row.get("source_id")),
                "file_path": _normalize_token(row.get("file_path")),
                "weight": weight,
                "created_at": row.get("__created_at__") or int(time.time()),
            }
        )

    # Document hierarchy: one stable root makes the graph navigable.
    for name in by_name:
        if name == root_entity or _is_noisy_leaf(name):
            continue
        kind = _entity_kind(name)
        if "fault code index" in _topic_key(name):
            rel = "contains_index"
        elif kind == "table":
            rel = "contains_table"
        elif _is_task_entity(name):
            rel = "contains_task"
        elif kind in {"header", "footer", "page_number"}:
            rel = "documents_section"
        else:
            rel = "contains_entity"
        add_relation(
            root_entity,
            name,
            rel,
            f"{root_entity} contains or documents {name}.",
            weight=7.0,
        )

    # Same-topic links, e.g. task header/footer/page-number variants.
    grouped: dict[str, list[str]] = {}
    for name in by_name:
        if name == root_entity or _is_noisy_leaf(name):
            continue
        topic = _topic_key(name)
        if len(topic) < 8:
            continue
        grouped.setdefault(topic, []).append(name)

    for names in grouped.values():
        if len(names) < 2:
            continue
        anchor = sorted(names, key=lambda n: (0 if _is_task_entity(n) else 1, len(n)))[0]
        for other in names:
            if other == anchor:
                continue
            add_relation(
                anchor,
                other,
                "same_topic",
                f"{anchor} and {other} describe the same document topic.",
                weight=8.0,
            )

    # Nearby document-order links keep extracted sections readable in graph view.
    ordered = sorted(
        valid_rows,
        key=lambda row: int(row.get("__write_seq__") or row.get("__created_at__") or 0),
    )
    previous_name: str | None = None
    for row in ordered:
        name = _normalize_token(row.get("entity_name"))
        if name == root_entity or _is_noisy_leaf(name):
            continue
        if previous_name and previous_name != name:
            add_relation(
                previous_name,
                name,
                "next_in_document",
                f"{name} appears near or after {previous_name} in the document.",
                weight=4.0,
            )
        previous_name = name

    return relations


def repair_rag_storage_artifacts(
    storage_dir: Path | str, *, directed: bool = True
) -> bool:
    storage_dir = Path(storage_dir)
    graph_path = storage_dir / "graph_chunk_entity_relation.graphml"
    entities_path = storage_dir / "vdb_entities.json"
    relations_path = storage_dir / "vdb_relationships.json"
    chunks_path = storage_dir / "kv_store_text_chunks.json"
    full_entities_path = storage_dir / "kv_store_full_entities.json"
    full_relations_path = storage_dir / "kv_store_full_relations.json"

    if not graph_path.exists():
        return False

    tree = ET.parse(graph_path)
    root = tree.getroot()
    graph = root.find(f"{{{_GRAPH_NS}}}graph")
    if graph is None:
        return False
    graph.set("edgedefault", "directed" if directed else "undirected")

    node_key_map = _graph_key_map(root, "node")
    edge_key_map = _graph_key_map(root, "edge")
    required_node_keys = {"entity_id", "source_id", "description", "entity_type", "file_path", "created_at"}
    required_edge_keys = {"weight", "description", "keywords", "source_id", "file_path", "created_at"}
    if not required_node_keys.issubset(node_key_map) or not required_edge_keys.issubset(edge_key_map):
        return False

    entity_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []

    if entities_path.exists():
        entity_rows = _json_rows(_load_json(entities_path))

    if relations_path.exists():
        relation_rows = _json_rows(_load_json(relations_path))

    doc_key = storage_dir.parent.name
    if full_entities_path.exists():
        try:
            doc_key = _first_key(_load_json(full_entities_path), doc_key)
        except Exception:
            pass

    valid_entity_rows = [
        row for row in entity_rows if not _is_placeholder_token(row.get("entity_name"))
    ]
    fallback_relation_rows: list[dict[str, Any]] = []
    if not valid_entity_rows and chunks_path.exists():
        chunk_rows = _chunk_items(_load_json(chunks_path))
        fallback_entity_rows, fallback_relation_rows = _derive_rows_from_chunks(
            chunk_rows, doc_key
        )
        entity_rows = fallback_entity_rows
        relation_rows = fallback_relation_rows

    # Rebuild graph contents from storage rows so repair is idempotent and edge
    # data always uses edge-scoped GraphML keys.
    for element in list(graph):
        graph.remove(element)

    # Rebuild real entities and their provenance edges.
    for row in entity_rows:
        entity_name = _normalize_token(row.get("entity_name"))
        if _is_placeholder_token(entity_name):
            continue

        source_id = _normalize_token(row.get("source_id"))
        file_path = _normalize_token(row.get("file_path"))
        description = _normalize_token(row.get("content"))
        entity_type = _normalize_token(row.get("entity_type")) or "entity"
        created_at = row.get("__created_at__") or row.get("created_at")
        try:
            created_at_int = int(created_at) if created_at is not None else None
        except (TypeError, ValueError):
            created_at_int = None

        _ensure_node(
            graph,
            entity_name,
            node_key_map,
            entity_type=entity_type,
            description=description,
            source_id=source_id,
            file_path=file_path,
            created_at=created_at_int,
        )

        if source_id and not _is_placeholder_token(source_id):
            _ensure_node(
                graph,
                source_id,
                node_key_map,
                entity_type="chunk",
                description="",
                source_id=source_id,
                file_path=file_path,
                created_at=created_at_int,
            )
            _add_edge(
                graph,
                entity_name,
                source_id,
                edge_key_map,
                weight=10.0,
                description=f"Entity {entity_name} belongs to {source_id}",
                keywords="belongs_to,part_of,contained_in",
                source_id=source_id,
                file_path=file_path,
                created_at=created_at_int,
            )

    for row in relation_rows:
        src = _normalize_token(row.get("src_id"))
        tgt = _normalize_token(row.get("tgt_id"))
        if _is_placeholder_token(src) or _is_placeholder_token(tgt):
            continue

        file_path = _normalize_token(row.get("file_path"))
        description = _normalize_token(row.get("content"))
        keywords = _normalize_token(row.get("keywords"))
        weight = row.get("weight", 1.0)
        created_at = row.get("__created_at__") or row.get("created_at")
        try:
            created_at_int = int(created_at) if created_at is not None else None
        except (TypeError, ValueError):
            created_at_int = None

        _ensure_node(
            graph,
            src,
            node_key_map,
            entity_type="entity",
            description="",
            source_id=row.get("source_id", ""),
            file_path=file_path,
            created_at=created_at_int,
        )
        _ensure_node(
            graph,
            tgt,
            node_key_map,
            entity_type="entity",
            description="",
            source_id=row.get("source_id", ""),
            file_path=file_path,
            created_at=created_at_int,
        )
        _add_edge(
            graph,
            src,
            tgt,
            edge_key_map,
            weight=float(weight) if str(weight).strip() else 1.0,
            description=description,
            keywords=keywords,
            source_id=_normalize_token(row.get("source_id")),
            file_path=file_path,
            created_at=created_at_int,
        )

    derived_relation_rows = _derive_entity_relations(entity_rows, directed=directed)
    for row in derived_relation_rows:
        src = _normalize_token(row.get("src_id"))
        tgt = _normalize_token(row.get("tgt_id"))
        if _is_placeholder_token(src) or _is_placeholder_token(tgt):
            continue
        _ensure_node(
            graph,
            src,
            node_key_map,
            entity_type="entity",
            description="",
            source_id=row.get("source_id", ""),
            file_path=row.get("file_path", ""),
            created_at=row.get("created_at"),
        )
        _ensure_node(
            graph,
            tgt,
            node_key_map,
            entity_type="entity",
            description="",
            source_id=row.get("source_id", ""),
            file_path=row.get("file_path", ""),
            created_at=row.get("created_at"),
        )
        _add_edge(
            graph,
            src,
            tgt,
            edge_key_map,
            weight=row.get("weight", 6.0),
            description=row.get("description", ""),
            keywords=row.get("keywords", "inferred_relation"),
            source_id=row.get("source_id", ""),
            file_path=row.get("file_path", ""),
            created_at=row.get("created_at"),
        )

    _indent_xml(root)
    tree.write(graph_path, encoding="utf-8", xml_declaration=True)

    # Rebuild the doc-level KV summaries from the actual entity/relation stores.
    if full_entities_path.exists():
        try:
            full_entities = _load_json(full_entities_path)
            doc_key = _first_key(full_entities, storage_dir.parent.name)
            entity_names = sorted(
                {
                    _normalize_token(row.get("entity_name"))
                    for row in entity_rows
                    if not _is_placeholder_token(row.get("entity_name"))
                }
            )
            if isinstance(full_entities, dict):
                full_entities[doc_key] = {
                    "entity_names": entity_names,
                    "count": len(entity_names),
                    "create_time": int(time.time()),
                    "update_time": int(time.time()),
                    "_id": doc_key,
                }
                _dump_json(full_entities_path, full_entities)
        except Exception:
            pass

    if full_relations_path.exists():
        try:
            full_relations = _load_json(full_relations_path)
            doc_key = _first_key(full_relations, storage_dir.parent.name)
            relation_pairs = sorted(
                {
                    (
                        _normalize_token(row.get("src_id")),
                        _normalize_token(row.get("tgt_id")),
                    )
                    for row in [*relation_rows, *fallback_relation_rows, *derived_relation_rows]
                    if not _is_placeholder_token(row.get("src_id"))
                    and not _is_placeholder_token(row.get("tgt_id"))
                }
            )
            relation_pairs_list = [list(pair) for pair in relation_pairs]
            if isinstance(full_relations, dict):
                full_relations[doc_key] = {
                    "relation_pairs": relation_pairs_list,
                    "count": len(relation_pairs_list),
                    "create_time": int(time.time()),
                    "update_time": int(time.time()),
                    "_id": doc_key,
                }
                _dump_json(full_relations_path, full_relations)
        except Exception:
            pass

    return True
