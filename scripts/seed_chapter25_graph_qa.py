#!/usr/bin/env python3
"""Add two source-backed Chapter 25 fault-code answers to the existing graph."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import networkx as nx


DOCUMENT = "Chapter_25_EquipmentFurnishings_layout"
DEFAULT_GRAPH = Path(f"output/{DOCUMENT}/rag_storage/graph_chunk_entity_relation.graphml")
SOURCE_MARKDOWN = f"mineru_parse/{DOCUMENT}/auto/{DOCUMENT}.md"


def _source_rows(source: str) -> dict[str, tuple[str, str]]:
    rows = {}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", source, re.I | re.S):
        cells = [
            re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", cell))).strip()
            for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.I | re.S)
        ]
        if len(cells) >= 3:
            rows[re.sub(r"\D", "", cells[0])] = (cells[1], cells[2])
    return rows


def seed_chapter25_faults(graph: nx.Graph, source: str) -> None:
    """Add only verified index rows and paraphrases of their referenced tasks."""
    rows = _source_rows(source)
    expected = {
        "25102031": ("Seat: horizontal adjustment problem - captain's.", "25-99 TASK 801"),
        "25240100": ("Passenger Compartments: Overhead Stowage Bin does notclose correctly.", "25-24 TASK 801"),
    }
    for code, row in expected.items():
        actual = rows.get(code)
        if actual is None or tuple(re.sub(r"\s", "", s) for s in actual) != tuple(
            re.sub(r"\s", "", s) for s in row
        ):
            raise ValueError(f"Missing or changed source index row: {code}")
    for text in [
        "Use the standard method of your airline to correct this fault.",
        "without the Boeing Sky Interior",
        "25-24-36-820-802", "25-24-36-000-803", "25-24-36-400-804",
        "25-24-31-000-801-001", "25-24-31-400-803-001",
        "25-24-31-000-802-001", "25-24-31-400-804-001",
    ]:
        if text not in source:
            raise ValueError(f"Missing source task detail: {text}")

    def add_flow(code, meaning, component, task, task_description, keywords, answer, extra_nodes=(), extra_edges=()):
        group = "chapter25_fault_" + code.replace("-", "")
        source_id = f"{DOCUMENT}:FAULT-CODE-INDEX:{code}"
        common = dict(
            source_id=source_id, file_path=f"{DOCUMENT}.pdf",
            source_file=SOURCE_MARKDOWN, source_locator=f"25-FAULT CODE INDEX; {task}",
            curated_qa="true", qa_group=group,
        )

        def node(name, entity_type, description, role, **extra):
            graph.add_node(name, entity_id=name, entity_type=entity_type,
                           description=description, qa_role=role, **common, **extra)

        def edge(src, tgt, relation, description):
            graph.add_edge(src, tgt, weight=10.0, keywords=relation,
                           description=description, **common)

        node(code, "fault_code", meaning, "topic", query_fault_codes=code,
             query_keywords=keywords, min_keyword_hits=1, qa_answer=answer)
        node(meaning, "fault", rows[code.replace("-", "")][0], "meaning")
        node(component, "component", meaning, "component")
        node(task, "procedure", task_description, "task")
        edge(code, meaning, "means", "故障码的手册定义。")
        edge(meaning, component, "affects", "故障涉及的部件。")
        edge(code, task, "go_to_fim_task", "故障码索引指定的 FIM 任务。")
        for name, entity_type, description, role in extra_nodes:
            node(name, entity_type, description, role)
        for src, tgt, relation, description in extra_edges:
            edge(src, tgt, relation, description)

    add_flow(
        "251-020-31", "机长座椅水平调节异常", "机长座椅", "25-99 TASK 801",
        "Procedure by Airline Method - Fault Isolation：采用航空公司的标准方法处理故障。",
        "机长座椅水平调节|机长座椅前后调节|captain's seat horizontal adjustment|seat: horizontal adjustment problem - captain",
        f"""故障码 **251-020-31** 表示 **机长座椅水平调节异常**，即机长座椅的前后位置调节存在问题。

手册原文：Seat: horizontal adjustment problem - captain's.

**手册指引：25-99 TASK 801 — Procedure by Airline Method - Fault Isolation。**
该任务要求采用航空公司的标准方法处理此故障；本章没有给出该故障专用的拆装或更换步骤。

### References
- {DOCUMENT}，25-FAULT CODE INDEX，251 020 31
- {DOCUMENT}，25-99 TASK 801
- graph_chunk_entity_relation.graphml""",
    )

    causes = "行李架门、锁扣或铰链处存在异物"
    alignment = "行李架锁扣与撞板未正确对齐"
    wear = "行李架锁扣机构磨损或工作异常"
    scope = "25-24 TASK 801适用范围：未安装Boeing Sky Interior"
    clean = "清除行李架门、锁扣或铰链处的异物并检查关闭情况"
    adjust = "AMM TASK 25-24-36-820-802"
    replace = "更换行李架锁扣机构"
    reinstall = "拆下并重新安装行李架或行李架模块"
    add_flow(
        "252-401-00", "客舱头顶行李架无法正确关闭", "客舱头顶行李架", "25-24 TASK 801",
        "Overhead Stowage Bin Problem - Fault Isolation；E节处理行李架门无法正确关闭。",
        "行李架无法正确关闭|行李架不能关闭|行李架关不上|overhead stowage bin does not close correctly|overhead stowage bin door does not close correctly",
        f"""故障码 **252-401-00** 表示 **客舱头顶行李架无法正确关闭**。

手册原文：Passenger Compartments: Overhead Stowage Bin does not close correctly.

**手册指引：25-24 TASK 801 — Overhead Stowage Bin Problem - Fault Isolation，E节。**
本任务适用于**未安装 Boeing Sky Interior 的飞机**。

可能原因包括：门、锁扣或铰链区域存在异物；锁扣机构与撞板未对齐；锁扣机构磨损或工作异常。

手册中的排查顺序如下，每一步处理后均需确认门能否正确关闭：
1. 检查并清除门、锁扣和铰链区域的异物。
2. 如果仍不能正确关闭，按 **AMM TASK 25-24-36-820-802** 调整关闭位置，使锁扣与撞板对齐。
3. 如果仍有故障，更换锁扣机构，参考拆卸任务 **25-24-36-000-803** 和安装任务 **25-24-36-400-804**。
4. 如果仍有故障，按适用构型拆下并重新安装行李架或行李架模块：行李架拆装任务 **25-24-31-000-801-001 / 25-24-31-400-803-001**；模块拆装任务 **25-24-31-000-802-001 / 25-24-31-400-804-001**。

### References
- {DOCUMENT}，25-FAULT CODE INDEX，252 401 00
- {DOCUMENT}，25-24 TASK 801，A/B/E节
- graph_chunk_entity_relation.graphml""",
        extra_nodes=[
            (scope, "condition", "任务A节明确限定未安装Boeing Sky Interior的飞机。", "scope"),
            (causes, "cause", "异物阻碍行李架门正确关闭。", "cause"),
            (alignment, "cause", "锁扣机构与撞板未对齐。", "cause"),
            (wear, "cause", "锁扣机构磨损或工作异常。", "cause"),
            (clean, "procedure", "E(1)：清除异物后检查门能否正确关闭。", "step"),
            (adjust, "procedure", "E(2)(a)：Overhead Stowage Bin Door Adjustment - Closed Position。", "step"),
            (replace, "procedure", "E(2)(d)：AMM TASK 25-24-36-000-803 / 25-24-36-400-804。", "step"),
            (reinstall, "procedure", "E(2)(g)：按适用构型执行行李架或模块的拆卸与安装任务。", "step"),
        ],
        extra_edges=[
            ("25-24 TASK 801", scope, "applicability", "适用范围。"),
            ("客舱头顶行李架无法正确关闭", causes, "possible_cause", "手册B(2)(a)。"),
            ("客舱头顶行李架无法正确关闭", alignment, "possible_cause", "手册B(2)(b)。"),
            ("客舱头顶行李架无法正确关闭", wear, "possible_cause", "手册B(2)(c)。"),
            ("25-24 TASK 801", clean, "start", "先排除异物。"),
            (clean, adjust, "if_fault_persists", "门仍无法正确关闭时继续。"),
            (adjust, replace, "if_fault_persists", "调整后仍无法正确关闭时继续。"),
            (replace, reinstall, "if_fault_persists", "更换锁扣后仍无法正确关闭时继续。"),
        ],
    )


def seed_graph(graph_path: Path, source_path: Path | None = None) -> tuple[int, int]:
    graph = nx.read_graphml(graph_path)
    if not graph.is_directed():
        graph = nx.DiGraph(graph)
    source_path = source_path or graph_path.parent.parent / SOURCE_MARKDOWN
    seed_chapter25_faults(graph, source_path.read_text(encoding="utf-8"))
    temporary = graph_path.with_suffix(".graphml.tmp")
    nx.write_graphml(graph, temporary)
    temporary.replace(graph_path)
    return graph.number_of_nodes(), graph.number_of_edges()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    nodes, edges = seed_graph(args.graph, args.source)
    print(f"Seeded Chapter 25 fault-code answers: {nodes} nodes, {edges} edges")


if __name__ == "__main__":
    main()
