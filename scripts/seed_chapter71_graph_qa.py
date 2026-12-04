#!/usr/bin/env python3
"""Add curated Chapter 71 diagnostic flows to the existing GraphML graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx


DEFAULT_GRAPH = Path(
    "output/Chapter_71_Power_Plant/rag_storage/graph_chunk_entity_relation.graphml"
)
SOURCE_FILE = "Chapter_71_Power_Plant.pdf"


def node_attrs(
    *,
    entity_type: str,
    description: str,
    group: str,
    role: str,
    source_id: str,
    entity_id: str,
    **extra: object,
) -> dict[str, object]:
    return {
        "entity_id": entity_id,
        "entity_type": entity_type,
        "description": description,
        "source_id": source_id,
        "file_path": SOURCE_FILE,
        "curated_qa": "true",
        "qa_group": group,
        "qa_role": role,
        **extra,
    }


def edge_attrs(
    *,
    keywords: str,
    description: str,
    group: str,
    source_id: str,
) -> dict[str, object]:
    return {
        "weight": 10.0,
        "keywords": keywords,
        "description": description,
        "source_id": source_id,
        "file_path": SOURCE_FILE,
        "curated_qa": "true",
        "qa_group": group,
    }


def add_curated_flow(
    graph: nx.Graph,
    *,
    group: str,
    source_id: str,
    topic: str,
    topic_description: str,
    query_keywords: str,
    min_keyword_hits: int,
    answer: str,
    nodes: list[tuple[str, str, str, str]],
    edges: list[tuple[str, str, str, str]],
) -> None:
    graph.add_node(
        topic,
        **node_attrs(
            entity_type="fault",
            description=topic_description,
            group=group,
            role="topic",
            source_id=source_id,
            entity_id=topic,
            query_keywords=query_keywords,
            min_keyword_hits=min_keyword_hits,
            qa_answer=answer,
        ),
    )
    for node, entity_type, description, role in nodes:
        graph.add_node(
            node,
            **node_attrs(
                entity_type=entity_type,
                description=description,
                group=group,
                role=role,
                source_id=source_id,
                entity_id=node,
            ),
        )
    for src, tgt, keywords, description in edges:
        graph.add_edge(
            src,
            tgt,
            **edge_attrs(
                keywords=keywords,
                description=description,
                group=group,
                source_id=source_id,
            ),
        )


def seed_birdstrike_flow(graph: nx.Graph) -> None:
    group = "chapter71_birdstrike_fod_ice"
    source = "Chapter_71_Power_Plant-chunk-001"
    topic = "发动机鸟击/FOD/吸冰故障隔离"
    inspection = "执行发动机外来物损伤和鸟击检查"
    out_of_limits = "检查结果超出允许范围"
    replace_engine = "拆卸并更换发动机"
    within_limits = "检查结果在允许范围内"
    repair_damage = "修理或更换发现的损坏部件"
    clean_engine = "必要时清洁发动机气路"

    answer = """首先执行 **Engine Foreign Object Damage and Birdstrike Inspection（AMM TASK 71-00-00-800-802-F00）**。

如果外来物损伤检查结果**超出允许范围**，应更换发动机，执行：
- **Power Plant - Removal（AMM TASK 71-00-02-000-801-F00）**
- **Power Plant - Installation（AMM TASK 71-00-02-400-801-F00）**

如果检查结果在允许范围内，则修理或更换发现的损坏部件；必要时清洁发动机气路以清除有机残留物。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-001"""

    graph.add_node(
        topic,
        **node_attrs(
            entity_type="fault",
            description="发动机发生鸟击、外来物损伤（FOD）或吸冰后的故障隔离流程。",
            group=group,
            role="topic",
            source_id=source,
            entity_id=topic,
            query_keywords=(
                "鸟击|fod|吸冰|birdstrike|foreign object damage|ice ingestion|"
                "超出允许范围"
            ),
            min_keyword_hits=2,
            qa_answer=answer,
        ),
    )
    graph.add_node(
        inspection,
        **node_attrs(
            entity_type="procedure",
            description=(
                "首先执行 Engine Foreign Object Damage and Birdstrike Inspection，"
                "AMM TASK 71-00-00-800-802-F00。"
            ),
            group=group,
            role="step",
            source_id=source,
            entity_id=inspection,
        ),
    )
    graph.add_node(
        out_of_limits,
        **node_attrs(
            entity_type="result",
            description="外来物损伤检查结果不在手册规定的允许范围内。",
            group=group,
            role="condition",
            source_id=source,
            entity_id=out_of_limits,
        ),
    )
    graph.add_node(
        replace_engine,
        **node_attrs(
            entity_type="action",
            description=(
                "执行 Power Plant - Removal（AMM TASK 71-00-02-000-801-F00）和 "
                "Power Plant - Installation（AMM TASK 71-00-02-400-801-F00）。"
            ),
            group=group,
            role="action",
            source_id=source,
            entity_id=replace_engine,
        ),
    )
    graph.add_node(
        within_limits,
        **node_attrs(
            entity_type="result",
            description="外来物损伤检查结果在手册规定的允许范围内。",
            group=group,
            role="condition",
            source_id=source,
            entity_id=within_limits,
        ),
    )
    graph.add_node(
        repair_damage,
        **node_attrs(
            entity_type="action",
            description="修理或更换检查中发现的损坏部件。",
            group=group,
            role="action",
            source_id=source,
            entity_id=repair_damage,
        ),
    )
    graph.add_node(
        clean_engine,
        **node_attrs(
            entity_type="action",
            description="必要时清洁发动机气路以清除有机残留物。",
            group=group,
            role="action",
            source_id=source,
            entity_id=clean_engine,
        ),
    )

    for src, tgt, keywords, description in [
        (topic, inspection, "start", "鸟击、FOD 或吸冰后的首项检查。"),
        (inspection, out_of_limits, "NO, out_of_limits", "检查结果超出允许范围。"),
        (out_of_limits, replace_engine, "next", "超限时拆卸并更换发动机。"),
        (inspection, within_limits, "YES, within_limits", "检查结果在允许范围内。"),
        (within_limits, repair_damage, "next", "修理或更换发现的损坏部件。"),
        (repair_damage, clean_engine, "if_necessary", "必要时继续清洁发动机气路。"),
    ]:
        graph.add_edge(
            src,
            tgt,
            **edge_attrs(
                keywords=keywords,
                description=description,
                group=group,
                source_id=source,
            ),
        )


def seed_vibration_flow(graph: nx.Graph) -> None:
    group = "chapter71_high_engine_vibration"
    source = "Chapter_71_Power_Plant-chunk-006"
    topic = "发动机高振动故障隔离"
    visual = "目视检查发动机进气道和排气区域"
    fod_result = "发现鸟击、FOD损伤或金属颗粒"
    fod_task = "转入鸟击/FOD/吸冰故障隔离任务"
    rotate_fan = "手动转动风扇转子"
    bearing_result = "发现轴承粗糙、异常噪声或卡滞"
    replace_engine = "高振动检查后更换发动机"

    answer = """发动机振动过高时，最初应执行两类检查：

1. **目视检查**：检查发动机进气道和排气区域，查看是否有鸟击、FOD 损伤或金属颗粒。发现这些问题时，转入 **Birdstrike/FOD/Ice Ingestion in Engine - Fault Isolation（71-05 TASK 801）**。
2. **人工检查**：用手转动风扇转子，检查转动过程中是否存在轴承粗糙、异常噪声或卡滞。轻微的密封和护罩摩擦属于正常现象。

如果发现轴承粗糙、异常噪声或卡滞，应更换发动机，执行：
- **Power Plant - Removal（AMM TASK 71-00-02-000-801-F00）**
- **Power Plant - Installation（AMM TASK 71-00-02-400-801-F00）**

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-006"""

    graph.add_node(
        topic,
        **node_attrs(
            entity_type="fault",
            description="发动机振动过高时的初始目视检查、人工检查和条件处理流程。",
            group=group,
            role="topic",
            source_id=source,
            entity_id=topic,
            query_keywords=(
                "发动机振动|振动过高|高振动|目视检查|人工检查|轴承粗糙|"
                "异常噪声|卡滞|high engine vibration|bearing roughness|binding"
            ),
            min_keyword_hits=2,
            qa_answer=answer,
        ),
    )

    nodes = [
        (
            visual,
            "procedure",
            "目视检查发动机进气道和排气区域是否有鸟击、FOD 损伤或金属颗粒。",
            "step",
        ),
        (
            fod_result,
            "result",
            "在进气道或排气区域发现鸟击、FOD 损伤或金属颗粒。",
            "condition",
        ),
        (
            fod_task,
            "procedure",
            "执行 Birdstrike/FOD/Ice Ingestion in Engine - Fault Isolation，71-05 TASK 801。",
            "action",
        ),
        (
            rotate_fan,
            "procedure",
            "用手转动风扇转子，检查轴承粗糙、异常噪声或卡滞；轻微摩擦属于正常现象。",
            "step",
        ),
        (
            bearing_result,
            "result",
            "转动风扇时发现轴承粗糙、异常噪声或卡滞。",
            "condition",
        ),
        (
            replace_engine,
            "action",
            (
                "执行 Power Plant - Removal（AMM TASK 71-00-02-000-801-F00）和 "
                "Power Plant - Installation（AMM TASK 71-00-02-400-801-F00）。"
            ),
            "action",
        ),
    ]
    for node, entity_type, description, role in nodes:
        graph.add_node(
            node,
            **node_attrs(
                entity_type=entity_type,
                description=description,
                group=group,
                role=role,
                source_id=source,
                entity_id=node,
            ),
        )

    for src, tgt, keywords, description in [
        (topic, visual, "start", "高振动故障隔离首先进行目视检查。"),
        (visual, fod_result, "problem_found", "目视检查发现鸟击、FOD 或金属颗粒。"),
        (fod_result, fod_task, "next", "转入 71-05 TASK 801。"),
        (topic, rotate_fan, "next", "用手转动风扇转子进行人工检查。"),
        (rotate_fan, bearing_result, "problem_found", "发现轴承粗糙、异常噪声或卡滞。"),
        (bearing_result, replace_engine, "next", "发现机械异常时更换发动机。"),
    ]:
        graph.add_edge(
            src,
            tgt,
            **edge_attrs(
                keywords=keywords,
                description=description,
                group=group,
                source_id=source,
            ),
        )


def seed_additional_flows(graph: nx.Graph) -> None:
    seed_stall_wind_flow(graph)
    seed_vibration_source_flow(graph)
    seed_hp_rotor_vibration_flow(graph)
    seed_n1_exceedance_flow(graph)
    seed_shutdown_indications_flow(graph)
    seed_cabin_fumes_flow(graph)
    seed_egt_high_flow(graph)
    seed_vibration_fod_flow(graph)


def seed_stall_wind_flow(graph: nx.Graph) -> None:
    topic = "发动机喘振/失速外部运行条件检查"
    check_wind = "确认喘振或失速是否发生在地面侧风或顺风条件下"
    wind_present = "存在侧风或顺风"
    operate_into_wind = "迎风运行发动机并复现原推力和负载"
    no_problem = "迎风验证后未再出现运行问题"
    monitor = "继续使用发动机并监控后续航班"
    problem_remains = "迎风验证时仍有运行问题"
    continue_isolation = "继续执行喘振/失速故障隔离"
    answer = """手册首先要求确认喘振或失速是否发生在地面侧风或顺风条件下。

如果当时存在侧风或顺风，应让发动机**迎风运行**，并使用故障发生时相同的推力级别和发动机负载，观察是否仍有运行问题：
- 如果不再出现问题，可以继续使用发动机，并在后续航班中监控。
- 如果仍有问题，则继续后续故障隔离。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-002"""
    add_curated_flow(
        graph,
        group="chapter71_stall_external_conditions",
        source_id="Chapter_71_Power_Plant-chunk-002",
        topic=topic,
        topic_description="发动机喘振或失速与地面侧风、顺风条件有关时的验证流程。",
        query_keywords="喘振|失速|外部运行条件|侧风|顺风|迎风|surge|stall|crosswind|tailwind",
        min_keyword_hits=2,
        answer=answer,
        nodes=[
            (check_wind, "procedure", "检查故障是否发生在地面侧风或顺风条件下。", "step"),
            (wind_present, "result", "故障发生时存在侧风或顺风。", "condition"),
            (operate_into_wind, "action", "按原推力级别和发动机负载迎风运行发动机。", "action"),
            (no_problem, "result", "迎风运行后不再出现运行问题。", "condition"),
            (monitor, "action", "发动机继续投入使用，并监控后续航班。", "action"),
            (problem_remains, "result", "迎风运行时仍然出现运行问题。", "condition"),
            (continue_isolation, "procedure", "继续执行喘振或失速的后续故障隔离步骤。", "action"),
        ],
        edges=[
            (topic, check_wind, "start", "首先核对外部风向条件。"),
            (check_wind, wind_present, "YES", "确认存在侧风或顺风。"),
            (wind_present, operate_into_wind, "next", "迎风复现故障发生时的运行条件。"),
            (operate_into_wind, no_problem, "NO_PROBLEM", "验证后故障不再出现。"),
            (no_problem, monitor, "next", "继续使用并监控后续航班。"),
            (operate_into_wind, problem_remains, "PROBLEM", "验证时仍有运行问题。"),
            (problem_remains, continue_isolation, "next", "继续后续故障隔离。"),
        ],
    )


def seed_vibration_source_flow(graph: nx.Graph) -> None:
    topic = "发动机高振动源与AVM传感器判断"
    flight_history = "检查AVM飞行历史并记录振动源和发动机转速"
    fan_hpc = "Fan和HPC振动高"
    bearing_avm = "检查1号轴承传感器与AVM之间的通路"
    hpt_lpt = "HPT和LPT振动高"
    ffccv_avm = "检查FFCCV传感器与AVM之间的通路"
    avm_procedure = "执行AVM系统问题故障隔离"
    answer = """先检查 AVM 飞行历史（AMM TASK 77-31-00-970-803-F00），记录高振动来源及当时的发动机转速。

- **Fan 和 HPC 振动高**：可能是 **No. 1 bearing sensor（1号轴承传感器）与 AVM 单元之间**的问题。
- **HPT 和 LPT 振动高**：可能是 **FFCCV sensor（风扇框架压气机机匣振动传感器）与 AVM 单元之间**的问题。

两种情况都应进入 **Fault Isolation Procedure - AVM System Problem**。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-004"""
    add_curated_flow(
        graph,
        group="chapter71_vibration_source_avm",
        source_id="Chapter_71_Power_Plant-chunk-004",
        topic=topic,
        topic_description="依据 Fan/HPC 或 HPT/LPT 振动来源判断相关传感器和 AVM 通路。",
        query_keywords="fan|hpc|hpt|lpt|振动传感器|监控系统|avm|ffccv|1号轴承",
        min_keyword_hits=3,
        answer=answer,
        nodes=[
            (flight_history, "procedure", "执行 AMM TASK 77-31-00-970-803-F00 并记录振动源及转速。", "step"),
            (fan_hpc, "result", "AVM 飞行历史显示 Fan 和 HPC 振动高。", "condition"),
            (bearing_avm, "procedure", "检查 No. 1 bearing sensor 与 AVM 单元之间的电路或部件。", "action"),
            (hpt_lpt, "result", "AVM 飞行历史显示 HPT 和 LPT 振动高。", "condition"),
            (ffccv_avm, "procedure", "检查 FFCCV sensor 与 AVM 单元之间的电路或部件。", "action"),
            (avm_procedure, "procedure", "执行 Fault Isolation Procedure - AVM System Problem。", "action"),
        ],
        edges=[
            (topic, flight_history, "start", "先用 AVM 飞行历史识别振动来源。"),
            (flight_history, fan_hpc, "Fan/HPC", "振动来源位于 Fan 和 HPC。"),
            (fan_hpc, bearing_avm, "next", "检查1号轴承传感器到 AVM 的通路。"),
            (bearing_avm, avm_procedure, "next", "进入 AVM 系统问题隔离流程。"),
            (flight_history, hpt_lpt, "HPT/LPT", "振动来源位于 HPT 和 LPT。"),
            (hpt_lpt, ffccv_avm, "next", "检查 FFCCV 传感器到 AVM 的通路。"),
            (ffccv_avm, avm_procedure, "next", "进入 AVM 系统问题隔离流程。"),
        ],
    )


def seed_hp_rotor_vibration_flow(graph: nx.Graph) -> None:
    topic = "HP转子振动大于等于3单位的检查流程"
    condition = "HP转子振动大于或等于3个单位"
    hpc_scope = "孔探HPC第3、5和6级叶片"
    hpt_scope = "孔探HPT叶片"
    damage = "孔探发现损伤超出允许范围"
    replace_damage = "HP转子孔探超限后更换发动机"
    survey = "执行Test 7振动调查"
    survey_ok = "振动调查结果在允许范围内"
    return_service = "发动机恢复使用"
    n2_bad = "N2振动水平不在允许范围内"
    replace_n2 = "N2振动超限后更换发动机"
    answer = """当 HP 转子振动大于或等于 3 个单位时：

1. 对 **HPC 第3、5、6级叶片**执行孔探检查（AMM TASK 72-00-00-200-804-F00）。
2. 对 **HPT 叶片**执行孔探检查（AMM TASK 72-00-00-200-807-F00）。
3. 如果发现超出允许范围的损伤，应更换发动机。
4. 执行 **Test 7 - Vibration Survey（AMM TASK 71-00-00-700-814-F00）**。

振动调查在允许范围内时可将发动机恢复使用；如果 N2 振动水平不在允许范围内，也应更换发动机。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-007"""
    add_curated_flow(
        graph,
        group="chapter71_hp_rotor_vibration",
        source_id="Chapter_71_Power_Plant-chunk-007",
        topic=topic,
        topic_description="HP 转子振动达到3个单位后的 HPC/HPT 孔探和振动调查流程。",
        query_keywords="hp 转子|hp转子|3 个单位|3个单位|孔探|振动测试|vibration survey|hpc叶片|hpt叶片|n2振动",
        min_keyword_hits=3,
        answer=answer,
        nodes=[
            (condition, "result", "HP 转子振动记录大于或等于3个单位。", "condition"),
            (hpc_scope, "procedure", "执行 HP Compressor Blades Borescope Inspection。", "step"),
            (hpt_scope, "procedure", "执行 HPT Blades Borescope Inspection。", "step"),
            (damage, "result", "孔探发现损伤不在允许范围内。", "condition"),
            (replace_damage, "action", "执行发动机拆卸和安装任务。", "action"),
            (survey, "procedure", "执行 AMM TASK 71-00-00-700-814-F00。", "step"),
            (survey_ok, "result", "振动调查结果在允许范围内。", "condition"),
            (return_service, "action", "将发动机恢复使用。", "action"),
            (n2_bad, "result", "N2 振动水平不在允许范围内。", "condition"),
            (replace_n2, "action", "执行发动机拆卸和安装任务。", "action"),
        ],
        edges=[
            (topic, condition, "start", "确认 HP 转子振动达到处理阈值。"),
            (condition, hpc_scope, "next", "检查 HPC 指定级叶片。"),
            (hpc_scope, hpt_scope, "next", "继续检查 HPT 叶片。"),
            (hpt_scope, damage, "OUT_OF_LIMITS", "发现超限损伤。"),
            (damage, replace_damage, "next", "更换发动机。"),
            (condition, survey, "next", "执行 Test 7 振动调查。"),
            (survey, survey_ok, "IN_LIMITS", "振动调查合格。"),
            (survey_ok, return_service, "next", "恢复发动机使用。"),
            (survey, n2_bad, "N2_OUT_OF_LIMITS", "N2 振动不合格。"),
            (n2_bad, replace_n2, "next", "更换发动机。"),
        ],
    )


def seed_n1_exceedance_flow(graph: nx.Graph) -> None:
    topic = "N1超限与误报警判断"
    get_data = "读取并记录FMCS CDU上的EXCEEDANCES数据"
    compare = "比较PEAK值与RED值"
    nuisance = "PEAK小于RED值一半"
    reset = "判定为误报警并复位超限记录"
    confirmed = "确认存在N1超限"
    inspect = "执行发动机超限和高应力后检查"
    unsat = "N1超限检查结果不合格"
    replace = "N1超限检查不合格后更换发动机"
    answer = """先在 FMCS CDU 上执行 **Engine Exceedance Page Check（AMM TASK 71-00-00-740-801-F00）**，读取并记录 EXCEEDANCES 数据。

- 如果 **PEAK 值小于 RED 值的一半**，该超限属于误报警（nuisance indication），不需要继续故障隔离，复位超限记录即可。
- 如果确认存在 N1 超限，下一步执行 **Inspection After Engine Operations Above the Limits and High Engine Stress（AMM TASK 71-00-00-800-804-F00）**。

该检查不合格时应更换发动机；检查合格则继续后续故障隔离，包括 EEC BITE Procedure。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-011"""
    add_curated_flow(
        graph,
        group="chapter71_n1_exceedance",
        source_id="Chapter_71_Power_Plant-chunk-011",
        topic=topic,
        topic_description="通过 PEAK 和 RED 数值判断 N1 超限是否为误报警。",
        query_keywords="n1|peak|red|误报警|超限|exceedance|nuisance",
        min_keyword_hits=4,
        answer=answer,
        nodes=[
            (get_data, "procedure", "执行 AMM TASK 71-00-00-740-801-F00。", "step"),
            (compare, "procedure", "比较超限记录的 PEAK 和 RED 数值。", "step"),
            (nuisance, "result", "PEAK 值小于 RED 值的一半。", "condition"),
            (reset, "action", "不再继续隔离并复位超限记录。", "action"),
            (confirmed, "result", "EXCEEDANCES 显示确认存在 N1 超限。", "condition"),
            (inspect, "procedure", "执行 AMM TASK 71-00-00-800-804-F00。", "step"),
            (unsat, "result", "发动机超限和高应力后检查不合格。", "condition"),
            (replace, "action", "执行发动机拆卸和安装任务。", "action"),
        ],
        edges=[
            (topic, get_data, "start", "先读取超限数据。"),
            (get_data, compare, "next", "记录后比较 PEAK 与 RED。"),
            (compare, nuisance, "PEAK<RED/2", "满足误报警判据。"),
            (nuisance, reset, "next", "复位记录，无需继续隔离。"),
            (compare, confirmed, "N1_EXCEEDANCE", "确认存在 N1 超限。"),
            (confirmed, inspect, "next", "执行超限和高应力后检查。"),
            (inspect, unsat, "NOT_SATISFACTORY", "检查不合格。"),
            (unsat, replace, "next", "更换发动机。"),
        ],
    )


def seed_shutdown_indications_flow(graph: nx.Graph) -> None:
    topic = "发动机关车后参数持续显示故障隔离"
    eec_powered = "关车后EEC仍未断电"
    causes = "检查备用电源继电器、启动杆继电器和启动开关回路"
    fmcs_check = "打开FMCS断路器至少10秒并观察CDS参数"
    blanks = "打开FMCS断路器后EEC数据变为空白"
    fmcs_fault = "转入FMCS故障排查"
    still_shows = "打开FMCS断路器后参数仍然显示"
    continue_power = "继续检查备用电源继电器及其线路"
    answer = """这些参数在关车后仍然显示，说明启动杆已在 CUTOFF、启动开关已在 OFF 时，**EEC 仍未断电**。

可能原因包括备用电源继电器、发动机启动杆继电器、发动机启动开关或启动杆开关模块等。

手册首先打开 FMCS 相关断路器至少 10 秒并观察 CDS：
- 如果 EEC 数据变为空白，说明问题来自 FMCS，应排查 FMCS。
- 如果参数仍然显示，则继续检查备用电源继电器及相关线路。

之所以先检查 FMCS，是因为这项检查非常快速、简单；虽然 FMCS 故障概率很低，但若确实存在，可以节省大量后续排故和更换部件的时间。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-019
- Chapter_71_Power_Plant-chunk-020"""
    source = "Chapter_71_Power_Plant-chunk-019<SEP>Chapter_71_Power_Plant-chunk-020"
    add_curated_flow(
        graph,
        group="chapter71_shutdown_indications",
        source_id=source,
        topic=topic,
        topic_description="发动机关车后 EGT、燃油流量、滑油压力和滑油温度仍显示的隔离流程。",
        query_keywords="发动机关闭后|关车后|egt|燃油流量|滑油压力|滑油温度|fmcs|仍然显示",
        min_keyword_hits=4,
        answer=answer,
        nodes=[
            (eec_powered, "fault", "发动机关车后 EEC 继续获得电源。", "condition"),
            (causes, "procedure", "可能原因包括备用电源继电器、启动杆继电器、启动开关和启动杆开关模块。", "step"),
            (fmcs_check, "procedure", "打开 FMCS 断路器至少10秒并观察 CDS 上的 EEC 参数。", "step"),
            (blanks, "result", "打开 FMCS 断路器后 EEC 数据变为空白。", "condition"),
            (fmcs_fault, "action", "判断 FMCS 存在问题并执行 FMCS 排故。", "action"),
            (still_shows, "result", "打开 FMCS 断路器后 EEC 参数仍显示。", "condition"),
            (continue_power, "procedure", "继续检查备用电源继电器及相关线路。", "action"),
        ],
        edges=[
            (topic, eec_powered, "indicates", "持续显示说明 EEC 未断电。"),
            (eec_powered, causes, "possible_causes", "检查 EEC 供电控制部件。"),
            (topic, fmcs_check, "start", "优先进行快速 FMCS 检查。"),
            (fmcs_check, blanks, "BLANK", "EEC 数据随 FMCS 断路器打开而消失。"),
            (blanks, fmcs_fault, "next", "转入 FMCS 故障排查。"),
            (fmcs_check, still_shows, "STILL_SHOWS", "参数仍然显示。"),
            (still_shows, continue_power, "next", "继续检查备用电源回路。"),
        ],
    )


def seed_cabin_fumes_flow(graph: nx.Graph) -> None:
    topic = "客舱烟雾或异味故障隔离"
    causes = "客舱烟雾或异味的四类可能原因"
    lubricant = "维护时润滑剂误入发动机气路或引气系统"
    overservice = "滑油滞留导致发动机滑油加注过量"
    rinse = "清洗液水洗后发动机气路或引气系统冲洗不正确"
    internal_leak = "发动机内部滑油泄漏"
    high_consumption = "同时报告发动机滑油消耗过高"
    oil_task = "执行79-05 TASK 801滑油消耗过高故障隔离"
    answer = """手册列出的主要可能原因有：

1. 之前维护时润滑剂误入发动机气路或飞机引气系统。
2. 滑油滞留导致发动机滑油加注过量。
3. 使用清洗液水洗后，发动机气路冲洗或引气系统冲洗不正确。
4. 发动机内部滑油泄漏。

如果同时报告发动机滑油消耗过高，应优先执行 **Engine Oil Consumption is High - Fault Isolation（79-05 TASK 801）**，检查因滑油滞留导致的油箱过量加注问题。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-003"""
    add_curated_flow(
        graph,
        group="chapter71_cabin_fumes",
        source_id="Chapter_71_Power_Plant-chunk-003",
        topic=topic,
        topic_description="客舱或驾驶舱烟雾、异味的可能原因及滑油消耗过高时的优先任务。",
        query_keywords="客舱|烟雾|异味|可能原因|滑油消耗过高|high oil consumption|fumes|smoke",
        min_keyword_hits=3,
        answer=answer,
        nodes=[
            (causes, "cause", "手册列出四类主要可能原因。", "step"),
            (lubricant, "cause", "润滑剂在维护过程中误入气路或引气系统。", "cause"),
            (overservice, "cause", "滑油滞留造成油箱过量加注。", "cause"),
            (rinse, "cause", "清洗后冲洗操作不正确。", "cause"),
            (internal_leak, "cause", "发动机内部发生滑油泄漏。", "cause"),
            (high_consumption, "result", "同时报告滑油消耗量快速下降。", "condition"),
            (oil_task, "procedure", "执行 Engine Oil Consumption is High - Fault Isolation，79-05 TASK 801。", "action"),
        ],
        edges=[
            (topic, causes, "possible_causes", "检查手册列出的可能原因。"),
            (causes, lubricant, "cause", "可能原因之一。"),
            (causes, overservice, "cause", "可能原因之一。"),
            (causes, rinse, "cause", "可能原因之一。"),
            (causes, internal_leak, "cause", "可能原因之一。"),
            (topic, high_consumption, "if_reported", "同时存在滑油消耗过高。"),
            (high_consumption, oil_task, "priority", "优先执行79-05 TASK 801。"),
        ],
    )


def seed_egt_high_flow(graph: nx.Graph) -> None:
    topic = "发动机EGT持续偏高故障隔离"
    determine = "根据飞行员报告和发动机状态监控判断故障性质"
    indication = "确认是EGT指示问题而非发动机运行问题"
    indication_task = "执行77-05 TASK 801 EGT指示故障隔离"
    operational = "不能确认仅为指示问题"
    eec_bite = "执行73-00 TASK 801 EEC BITE"
    messages = "检查HPTACC、T3、TCC、VBV、TBV和VSV维护信息"
    tests = "继续执行EEC TEST和执行机构测试"
    systems = "检查VBV、发动机防冰和发动机引气分配系统"
    answer = """先根据飞行员报告或发动机状态监控系统报告判断：

- 如果明确属于**指示问题**而不是发动机实际运行问题，执行 **Engine EGT Indication High, Low, Blank or Fluctuates - Fault Isolation（77-05 TASK 801）**。
- 如果不能确认只是指示问题，则执行 **EEC BITE Procedure（73-00 TASK 801）**，查找 HPTACC、T3、TCC、VBV、TBV 和 VSV 维护信息并采取纠正措施。

后续还包括 EEC TEST、Test 12 - Actuators Test，以及对 VBV、发动机防冰开关/DEU 输入、发动机引气分配系统、气动泄漏和引气交输功能的检查。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-017
- Chapter_71_Power_Plant-chunk-018"""
    source = "Chapter_71_Power_Plant-chunk-017<SEP>Chapter_71_Power_Plant-chunk-018"
    add_curated_flow(
        graph,
        group="chapter71_egt_high",
        source_id=source,
        topic=topic,
        topic_description="区分 EGT 指示故障与发动机运行故障，并检查相关控制和引气系统。",
        query_keywords="egt|持续偏高|指示系统故障|指示问题|实际运行故障|发动机运行问题|检查哪些系统|hptacc|vbv|tbv|vsv",
        min_keyword_hits=3,
        answer=answer,
        nodes=[
            (determine, "procedure", "依据飞行员报告和发动机状态监控报告判断故障性质。", "step"),
            (indication, "result", "确认 EGT 异常仅是指示问题。", "condition"),
            (indication_task, "procedure", "执行 Engine EGT Indication High, Low, Blank or Fluctuates，77-05 TASK 801。", "action"),
            (operational, "result", "不能确认故障仅来自指示系统。", "condition"),
            (eec_bite, "procedure", "执行 EEC BITE Procedure，73-00 TASK 801。", "step"),
            (messages, "procedure", "查找 HPTACC、T3、TCC、VBV、TBV 和 VSV 维护信息。", "step"),
            (tests, "procedure", "执行 EEC TEST 和 Test 12 - Actuators Test。", "step"),
            (systems, "procedure", "检查 VBV、防冰开关、DEU 输入、引气分配和气动泄漏。", "step"),
        ],
        edges=[
            (topic, determine, "start", "先判断是指示问题还是运行问题。"),
            (determine, indication, "INDICATION", "确认仅为指示故障。"),
            (indication, indication_task, "next", "转入77-05 TASK 801。"),
            (determine, operational, "NOT_INDICATION_ONLY", "不能排除实际运行故障。"),
            (operational, eec_bite, "next", "执行 EEC BITE。"),
            (eec_bite, messages, "next", "检查相关维护信息。"),
            (messages, tests, "next", "继续控制系统测试。"),
            (tests, systems, "next", "继续检查相关机械和引气系统。"),
        ],
    )


def seed_vibration_fod_flow(graph: nx.Graph) -> None:
    topic = "高振动检查发现鸟击FOD或金属颗粒后的处理"
    visual = "检查发动机进气道和排气区域"
    found = "高振动检查发现鸟击、FOD损伤或金属颗粒"
    task = "执行71-05 TASK 801鸟击FOD吸冰故障隔离"
    answer = """在高发动机振动检查中，如果进气道或排气区域发现鸟击、FOD 损伤或金属颗粒，应转入：

**Birdstrike/FOD/Ice Ingestion in Engine - Fault Isolation（71-05 TASK 801）**。

### References
- graph_chunk_entity_relation.graphml
- Chapter_71_Power_Plant-chunk-006"""
    add_curated_flow(
        graph,
        group="chapter71_vibration_fod_transition",
        source_id="Chapter_71_Power_Plant-chunk-006",
        topic=topic,
        topic_description="高振动目视检查发现鸟击、FOD 或金属颗粒后的流程跳转。",
        query_keywords="高振动检查|鸟击|fod|金属颗粒|故障隔离流程|71-05 task 801",
        min_keyword_hits=3,
        answer=answer,
        nodes=[
            (visual, "procedure", "目视检查发动机进气道和排气区域。", "step"),
            (found, "result", "发现鸟击、FOD 损伤或金属颗粒。", "condition"),
            (task, "procedure", "执行 Birdstrike/FOD/Ice Ingestion in Engine - Fault Isolation，71-05 TASK 801。", "action"),
        ],
        edges=[
            (topic, visual, "start", "高振动流程首先检查进气道和排气区域。"),
            (visual, found, "PROBLEM_FOUND", "发现鸟击、FOD 或金属颗粒。"),
            (found, task, "next", "转入71-05 TASK 801。"),
        ],
    )


def seed_chapter71_flows(graph: nx.Graph) -> None:
    seed_birdstrike_flow(graph)
    seed_vibration_flow(graph)
    seed_additional_flows(graph)


def seed_graph(graph_path: Path) -> tuple[int, int]:
    if not graph_path.exists():
        raise FileNotFoundError(f"GraphML not found: {graph_path}")

    graph = nx.read_graphml(graph_path)
    if not graph.is_directed():
        graph = nx.DiGraph(graph)

    seed_chapter71_flows(graph)

    temporary_path = graph_path.with_suffix(".graphml.tmp")
    nx.write_graphml(graph, temporary_path)
    temporary_path.replace(graph_path)
    return graph.number_of_nodes(), graph.number_of_edges()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    args = parser.parse_args()
    nodes, edges = seed_graph(args.graph)
    print(f"Seeded curated Chapter 71 QA graph: {nodes} nodes, {edges} edges")


if __name__ == "__main__":
    main()
