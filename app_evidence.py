from __future__ import annotations

import html
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


_WORDISH = re.compile(r"[A-Za-z0-9]+")
_CODE_SEPARATOR = r"[\s_\-\u2010-\u2015]*"
_FAULT_CODE_PATTERN = rf"\d{{3}}{_CODE_SEPARATOR}\d{{3}}{_CODE_SEPARATOR}\d{{2}}"
_IDENTIFIER = re.compile(
    rf"(?<![A-Za-z0-9])(?:[A-Za-z]\d{{4,6}}|{_FAULT_CODE_PATTERN}|\d{{2}}[\s-]\d{{2}}\s*TASK\s*\d{{3}})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_FAST_EXPLICIT_HINT = re.compile(r"\b(?:fault|problem|task|code)\b", re.IGNORECASE)
_BROAD_NODE_HINT = re.compile(r"\b(?:chapter|index|table|manual)\b", re.IGNORECASE)
_FAULT_CODE = re.compile(rf"(?<![A-Za-z0-9]){_FAULT_CODE_PATTERN}(?![A-Za-z0-9])")
_TABLE_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_TABLE_CELL = re.compile(r"<td\b[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class FastPathResult:
    answer: str
    evidence_nodes: set[str]


@lru_cache(maxsize=16)
def _load_text_chunks(path: str, mtime_ns: int) -> tuple[tuple[str, str], ...]:
    """Load parsed text once per knowledge-base file version."""
    del mtime_ns  # The value is intentionally part of the cache key.
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ()

    if not isinstance(data, dict):
        return ()

    chunks: list[tuple[str, str]] = []
    for chunk_id, value in data.items():
        if isinstance(value, dict):
            content = value.get("content", "")
        else:
            content = value
        if content:
            chunks.append((str(chunk_id), str(content)))
    return tuple(chunks)


def _clean_table_cell(value: str) -> str:
    value = html.unescape(value)
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _fault_code_row(content: str, normalized_code: str) -> tuple[str, str, str] | None:
    """Extract ``fault code / description / task`` from MinerU table HTML."""
    for row in _TABLE_ROW.findall(content):
        cells = [_clean_table_cell(cell) for cell in _TABLE_CELL.findall(row)]
        if len(cells) >= 3 and _normalize_identifier(cells[0]) == normalized_code:
            return cells[0], cells[1], cells[2]
    return None


def try_text_fault_code_answer(
    working_dir: str | Path,
    question: str,
    graph: Any = None,
    *,
    max_codes: int = 6,
) -> FastPathResult | None:
    """Answer FIM fault-code lookups directly from parsed table text.

    Fault-code index rows are deterministic source data. Looking them up here
    avoids an embedding request and a long-form LLM generation for exact-code
    questions, while keeping ordinary diagnostic questions on the RAG path.
    """
    if not question:
        return None

    codes: list[tuple[str, str]] = []
    seen_codes: set[str] = set()
    for match in _FAULT_CODE.finditer(question):
        display_code = re.sub(r"\s+", " ", match.group(0).replace("-", " ")).strip()
        normalized_code = _normalize_identifier(display_code)
        if normalized_code not in seen_codes:
            seen_codes.add(normalized_code)
            codes.append((display_code, normalized_code))
        if len(codes) >= max_codes:
            break
    if not codes:
        return None

    chunks_path = Path(working_dir) / "kv_store_text_chunks.json"
    try:
        mtime_ns = chunks_path.stat().st_mtime_ns
    except FileNotFoundError:
        return None

    rows: list[tuple[str, str, str, str]] = []
    for chunk_id, content in _load_text_chunks(str(chunks_path), mtime_ns):
        for display_code, normalized_code in codes:
            row = _fault_code_row(content, normalized_code)
            if row is not None:
                _, description, task = row
                rows.append((display_code, description, task, chunk_id))

    if not rows:
        return None

    answer_parts: list[str] = []
    for display_code, description, task, _ in rows:
        answer_parts.append(
            f"故障代码 **{display_code}** 的描述是：{description} "
            f"应转到 **{task}**。"
        )
    answer_parts.extend(
        [
            "",
            "### References",
            *[f"- kv_store_text_chunks.json ({chunk_id})" for *_, chunk_id in rows],
        ]
    )

    answer = "\n".join(answer_parts)
    evidence_nodes = (
        match_graph_nodes_from_text(graph, [question, answer]) if graph is not None else set()
    )
    return FastPathResult(answer=answer, evidence_nodes=evidence_nodes)


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[\u2010-\u2015_/]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _is_truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _try_curated_graph_answer(graph: Any, question: str) -> FastPathResult | None:
    """Answer curated natural-language questions stored directly in GraphML."""
    normalized_question = _normalize_text(question)
    if not normalized_question:
        return None

    question_codes = list(dict.fromkeys(
        _normalize_identifier(match.group(0)) for match in _FAULT_CODE.finditer(question)
    ))
    code_candidates: list[tuple[int, str, dict[str, Any]]] = []
    candidates: list[tuple[int, int, str, dict[str, Any]]] = []
    for node, raw_data in graph.nodes(data=True):
        data = dict(raw_data or {})
        if not _is_truthy(data.get("curated_qa")) or data.get("qa_role") != "topic":
            continue

        topic_codes = {
            _normalize_identifier(code)
            for code in str(data.get("query_fault_codes", "")).split("|") if code.strip()
        }
        if topic_codes and question_codes:
            positions = [i for i, code in enumerate(question_codes) if code in topic_codes]
            if positions:
                code_candidates.append((min(positions), str(node), data))
            continue

        keywords = [
            _normalize_text(keyword)
            for keyword in str(data.get("query_keywords", "")).split("|")
            if _normalize_text(keyword)
        ]
        matched = sum(keyword in normalized_question for keyword in keywords)
        try:
            minimum = int(data.get("min_keyword_hits", 1))
        except (TypeError, ValueError):
            minimum = 1
        if matched >= minimum:
            candidates.append((matched, len(str(node)), str(node), data))

    if code_candidates:
        selected_topics = [(node, data) for _, node, data in sorted(code_candidates)]
    elif candidates:
        _, _, node, data = max(candidates)
        selected_topics = [(node, data)]
    else:
        return None

    answers: list[str] = []
    evidence_nodes: set[str] = set()
    for topic_node, topic_data in selected_topics:
        answer = str(topic_data.get("qa_answer", "")).strip()
        if not answer:
            continue
        answers.append(answer)
        group = str(topic_data.get("qa_group", "")).strip()
        evidence_nodes.update(
            str(node) for node, data in graph.nodes(data=True)
            if group and str(data.get("qa_group", "")).strip() == group
        )
        evidence_nodes.add(topic_node)
    if not answers:
        return None
    return FastPathResult(answer="\n\n---\n\n".join(answers), evidence_nodes=evidence_nodes)


def _is_specific_node_name(node_name: str) -> bool:
    normalized = _normalize_text(node_name)
    if len(normalized) < 4:
        return False

    tokens = _WORDISH.findall(normalized)
    if len(tokens) == 1 and len(tokens[0]) < 5:
        return False

    return True


def match_graph_nodes_from_text(
    graph: Any,
    texts: Iterable[str],
    *,
    max_nodes: int = 12,
) -> set[str]:
    """Find graph nodes explicitly mentioned in answer/question text."""
    if graph is None:
        return set()

    haystack = _normalize_text(" ".join(str(text or "") for text in texts))
    if not haystack:
        return set()

    matches: list[str] = []
    for node in sorted(graph.nodes(), key=lambda n: len(str(n)), reverse=True):
        node_name = str(node)
        if not _is_specific_node_name(node_name):
            continue

        needle = _normalize_text(node_name)
        if needle and re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack):
            matches.append(node)
            if len(matches) >= max_nodes:
                break

    return set(matches)


def _normalize_identifier(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _extract_identifiers(text: str) -> list[str]:
    return [match.group(0).strip() for match in _IDENTIFIER.finditer(text or "")]


def _node_search_text(graph: Any, node: str) -> str:
    data = graph.nodes[node]
    parts = [
        node,
        data.get("entity_id", ""),
        data.get("entity_type", ""),
        data.get("description", ""),
    ]
    return " ".join(str(part or "") for part in parts)


def _is_fast_explicit_node(node: str) -> bool:
    node_name = str(node)
    if _IDENTIFIER.search(node_name):
        return True
    if _BROAD_NODE_HINT.search(node_name):
        return False
    return bool(_FAST_EXPLICIT_HINT.search(node_name))


def _incident_edges(graph: Any, node: str):
    if graph.is_directed():
        yield from graph.out_edges(node, data=True)
        yield from graph.in_edges(node, data=True)
    else:
        yield from graph.edges(node, data=True)


def _shorten(value: Any, limit: int = 180) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def _format_node(graph: Any, node: str) -> str:
    data = graph.nodes[node]
    entity_type = _shorten(data.get("entity_type", "unknown"), 80)
    description = _shorten(data.get("description", ""), 180)
    if description:
        return f"- **{node}** ({entity_type}): {description}"
    return f"- **{node}** ({entity_type})"


def _format_edge(src: str, tgt: str, data: dict[str, Any]) -> str:
    keywords = _shorten(data.get("keywords", ""), 80)
    description = _shorten(data.get("description", ""), 180)
    label = f" [{keywords}]" if keywords else ""
    if description:
        return f"- **{src}** -> **{tgt}**{label}: {description}"
    return f"- **{src}** -> **{tgt}**{label}"


def _node_field_text(graph: Any, node: str, *, include_description: bool = True) -> str:
    data = graph.nodes[node]
    values = [
        node,
        data.get("entity_type", ""),
    ]
    if include_description:
        values.append(data.get("description", ""))
    return " ".join(
        str(value or "")
        for value in values
    )


def _is_task_node(graph: Any, node: str) -> bool:
    return bool(
        re.search(
            r"\btask\b",
            _node_field_text(graph, node, include_description=False),
            re.IGNORECASE,
        )
    )


def _is_broad_node(node: str) -> bool:
    return bool(_BROAD_NODE_HINT.search(str(node)))


def _is_identifier_hit(node: str, normalized_ids: set[str]) -> bool:
    normalized_node = _normalize_identifier(node)
    return normalized_node in normalized_ids


def _pick_direct_answer_node(
    graph: Any,
    nodes: Iterable[str],
    *,
    normalized_ids: set[str],
    want_task: bool,
) -> str | None:
    for node in nodes:
        if _is_identifier_hit(str(node), normalized_ids):
            continue
        if _is_broad_node(str(node)):
            continue
        is_task = _is_task_node(graph, str(node))
        if want_task and is_task:
            return str(node)
        if not want_task and not is_task:
            return str(node)
    return None


def _build_direct_answer(
    graph: Any,
    identifiers: list[str],
    hit_nodes: list[str],
    related_nodes: list[str],
    normalized_ids: set[str],
) -> str:
    subject = next(
        (str(node) for node in hit_nodes if _is_identifier_hit(str(node), normalized_ids)),
        identifiers[0] if identifiers else str(hit_nodes[0]),
    )
    ordered_nodes = [*hit_nodes, *related_nodes]
    fault_node = _pick_direct_answer_node(
        graph,
        ordered_nodes,
        normalized_ids=normalized_ids,
        want_task=False,
    )
    task_node = _pick_direct_answer_node(
        graph,
        ordered_nodes,
        normalized_ids=normalized_ids,
        want_task=True,
    )

    if fault_node and task_node:
        return f"{subject} 对应的故障/对象是 **{fault_node}**，应跳转/参考 **{task_node}**。"
    if fault_node:
        return f"{subject} 对应/关联的是 **{fault_node}**。"
    if task_node:
        return f"{subject} 应跳转/参考 **{task_node}**。"
    return f"{subject} 已在图谱中命中，可参考下方关系证据。"


def try_graph_fast_answer(
    graph: Any,
    question: str,
    *,
    max_hit_nodes: int = 3,
    max_edges: int = 8,
) -> FastPathResult | None:
    """Answer identifier-style questions directly from GraphML neighbors."""
    if graph is None or not question:
        return None

    curated_result = _try_curated_graph_answer(graph, question)
    if curated_result is not None:
        return curated_result

    identifiers = _extract_identifiers(question)
    explicit_nodes = {
        node
        for node in match_graph_nodes_from_text(graph, [question], max_nodes=max_hit_nodes)
        if _is_fast_explicit_node(str(node))
    }
    if not identifiers and not explicit_nodes:
        return None

    normalized_ids = {_normalize_identifier(identifier) for identifier in identifiers}
    hit_nodes: list[str] = []
    for node in sorted(graph.nodes(), key=lambda n: len(str(n))):
        node_text = _node_search_text(graph, node)
        normalized_node_text = _normalize_identifier(node_text)
        explicit_match = node in explicit_nodes
        identifier_match = any(identifier in normalized_node_text for identifier in normalized_ids)
        if explicit_match or identifier_match:
            hit_nodes.append(node)
            if len(hit_nodes) >= max_hit_nodes:
                break

    if not hit_nodes:
        return None

    evidence_nodes: set[str] = set(hit_nodes)
    related_nodes: list[str] = []
    edge_lines: list[str] = []
    seen_edges: set[tuple[str, str]] = set()

    for hit in hit_nodes:
        for src, tgt, data in _incident_edges(graph, hit):
            edge_key = (str(src), str(tgt))
            reverse_key = (str(tgt), str(src))
            if edge_key in seen_edges or reverse_key in seen_edges:
                continue
            seen_edges.add(edge_key)

            other = tgt if src == hit else src
            evidence_nodes.add(other)
            if other not in related_nodes and other not in hit_nodes:
                related_nodes.append(other)
            edge_lines.append(_format_edge(src, tgt, dict(data or {})))
            if len(edge_lines) >= max_edges:
                break
        if len(edge_lines) >= max_edges:
            break

    direct_answer = _build_direct_answer(
        graph,
        identifiers,
        hit_nodes,
        related_nodes,
        normalized_ids,
    )

    answer_parts = [
        direct_answer,
        "",
        "### 快速图谱命中",
        "这个问题命中了图谱里的明确编号/节点，已直接从 GraphML 的邻接关系生成答案，未调用 LLM/API。",
        "",
        "**命中节点**",
        *[_format_node(graph, node) for node in hit_nodes],
    ]

    if related_nodes:
        answer_parts.extend(
            [
                "",
                "**关联节点**",
                *[_format_node(graph, node) for node in related_nodes[:max_edges]],
            ]
        )

    if edge_lines:
        answer_parts.extend(["", "**关系证据**", *edge_lines])

    answer_parts.extend(["", "### References", "- graph_chunk_entity_relation.graphml"])

    return FastPathResult(
        answer="\n".join(answer_parts),
        evidence_nodes=evidence_nodes,
    )
