from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

import lightrag.prompt as lightrag_prompt

from raganything.prompt import PROMPTS as RAGANYTHING_PROMPTS

PROFILE_DEFAULT = "default"
PROFILE_FIM = "fim"

_PROFILE_PROMPT_KEYS = (
    "entity_extraction",
    "entity_continue_extraction",
    "entity_extraction_system_prompt",
    "entity_extraction_user_prompt",
    "entity_continue_extraction_user_prompt",
    "entity_extraction_examples",
    "entity_extraction_json_system_prompt",
    "entity_extraction_json_user_prompt",
    "entity_continue_extraction_json_user_prompt",
    "entity_extraction_json_examples",
)

_ORIGINAL_PROMPTS = {
    key: deepcopy(lightrag_prompt.PROMPTS[key])
    for key in _PROFILE_PROMPT_KEYS
    if key in lightrag_prompt.PROMPTS
}


def _get_raganything_prompt(key: str, default: Any = "") -> Any:
    return RAGANYTHING_PROMPTS.get(key, default)


def normalize_profile_name(profile_name: str | None) -> str:
    if not profile_name:
        return PROFILE_DEFAULT
    return str(profile_name).strip().lower() or PROFILE_DEFAULT


def reset_extraction_profile() -> None:
    for key, value in _ORIGINAL_PROMPTS.items():
        lightrag_prompt.PROMPTS[key] = deepcopy(value)


def _prepare_fim_prompt_template(template: str) -> str:
    return template.replace("{record_delimiter}", "newline")


def _escape_literal_format_braces(template: str) -> str:
    """Make JSON examples safe for LightRAG's str.format prompt rendering."""
    placeholders = (
        "input_text",
        "entity_types",
        "entity_types_guidance",
        "tuple_delimiter",
        "completion_delimiter",
        "examples",
        "language",
        "max_total_records",
        "max_entity_records",
        "heading_context_block",
    )
    escaped = template.replace("{", "{{").replace("}", "}}")
    for placeholder in placeholders:
        escaped = escaped.replace("{{" + placeholder + "}}", "{" + placeholder + "}")
    return escaped


def _split_fim_extraction_prompt(template: str) -> tuple[str, str]:
    prepared = _prepare_fim_prompt_template(template)
    marker = "#############################\n---Real Data---\n#############################"
    if marker not in prepared:
        return (
            _escape_literal_format_braces(prepared).replace(
                "{input_text}",
                "The user message will provide the input text.",
            ),
            "Entity type guidance:\n{entity_types_guidance}\n\nText:\n{input_text}\n\nOutput:",
        )

    system_prompt, user_prompt = prepared.split(marker, 1)
    system_prompt = (
        system_prompt.rstrip()
        + "\n\n---Task Boundary---\n"
        + "The user message supplies Entity_types and Text. Extract entities and "
        + "relationships only from that user-provided text."
    )
    return (
        _escape_literal_format_braces(system_prompt),
        _escape_literal_format_braces(f"{marker}{user_prompt}".strip()),
    )


def _prepare_fim_continue_user_prompt(template: str) -> str:
    prepared = _prepare_fim_prompt_template(template)
    if "{input_text}" in prepared:
        return _escape_literal_format_braces(prepared)

    output_marker = "---Output---"
    source_text_block = "---Source Text---\n{input_text}\n\n"
    if output_marker in prepared:
        return _escape_literal_format_braces(
            prepared.replace(output_marker, source_text_block + output_marker, 1)
        )

    return _escape_literal_format_braces(
        f"{prepared.rstrip()}\n\n{source_text_block}---Output---"
    )


def _prepare_fim_examples() -> list[str]:
    return [
        _escape_literal_format_braces(example.replace("{record_delimiter}", "\n"))
        for example in _get_raganything_prompt("fim_entity_extraction_examples", [])
    ]


def _prepare_legacy_fim_examples() -> list[str]:
    return [
        _escape_literal_format_braces(example)
        for example in _get_raganything_prompt("fim_entity_extraction_examples", [])
    ]


def _fim_entity_types_guidance() -> str:
    return "\n".join(
        f"- {entity_type}"
        for entity_type in _get_raganything_prompt("FIM_ENTITY_TYPES", [])
    )


_STEP_ID_PATTERN = re.compile(r"^\s*step\s*([0-9]+[A-Za-z]?)\b", re.IGNORECASE)
_PLACEHOLDER_TEXT_VALUES = {
    "source_entity",
    "target_entity",
    "relationship_description",
    "relationship_keywords",
    "entity_name",
    "entity_type",
    "unknown",
    "unknown_entity",
}


def _canonicalize_step_entity_name(entity_name: str) -> str:
    text = str(entity_name or "").strip()
    match = _STEP_ID_PATTERN.match(text)
    if not match:
        return text
    return f"Step{match.group(1).upper()}"


def _normalize_extracted_text_value(value: str) -> str:
    return str(value or "").strip().strip('"').strip("'")


def _is_placeholder_extracted_text(value: str) -> bool:
    text = _normalize_extracted_text_value(value)
    if not text:
        return True

    lowered = text.lower()
    if lowered in _PLACEHOLDER_TEXT_VALUES:
        return True

    if lowered.startswith("<") and lowered.endswith(">"):
        inner = lowered[1:-1].strip()
        if not inner:
            return True
        if inner in _PLACEHOLDER_TEXT_VALUES:
            return True
        if any(token in inner for token in _PLACEHOLDER_TEXT_VALUES):
            return True

    return False


def _sanitize_extracted_text(
    operate_module: Any, value: str, *, remove_inner_quotes: bool = False
) -> str:
    sanitizer = getattr(operate_module, "sanitize_and_normalize_extracted_text", None)
    if callable(sanitizer):
        return sanitizer(value, remove_inner_quotes=remove_inner_quotes)

    cleaned = value
    clean_str = getattr(operate_module, "clean_str", None)
    if callable(clean_str):
        cleaned = clean_str(cleaned)

    normalizer = getattr(operate_module, "normalize_extracted_info", None)
    if callable(normalizer):
        return normalizer(cleaned, is_entity=remove_inner_quotes)

    return str(cleaned).strip().strip('"').strip("'")


def _extract_timestamp_and_file_path(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[int | None, str]:
    timestamp = kwargs.get("timestamp")
    file_path = kwargs.get("file_path", "unknown_source")

    if len(args) == 1:
        if isinstance(args[0], str):
            file_path = args[0]
        else:
            timestamp = args[0]
    elif len(args) >= 2:
        timestamp = args[0]
        file_path = args[1]

    return timestamp, file_path


def _parse_relation_weight(operate_module: Any, raw_value: str) -> float:
    value = str(raw_value or "").strip().strip('"').strip("'")
    is_float = getattr(operate_module, "is_float_regex", None)
    if callable(is_float) and is_float(value):
        return float(value)

    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def _install_lightrag_extraction_compatibility_patch() -> None:
    try:
        import lightrag.operate as lightrag_operate
    except Exception:
        return

    if getattr(lightrag_operate, "_raganything_extraction_patch_installed", False):
        return

    original_entity_handler = getattr(
        lightrag_operate, "_handle_single_entity_extraction", None
    )
    original_relationship_handler = getattr(
        lightrag_operate, "_handle_single_relationship_extraction", None
    )

    if not callable(original_entity_handler) or not callable(
        original_relationship_handler
    ):
        return

    def _patched_entity_handler(
        record_attributes: list[str], chunk_key: str, *args: Any, **kwargs: Any
    ):
        result = original_entity_handler(
            record_attributes, chunk_key, *args, **kwargs
        )
        if not result:
            return result

        entity_name = _normalize_extracted_text_value(
            result.get("entity_name", result.get("name", ""))
        )
        entity_type = _normalize_extracted_text_value(
            result.get("entity_type", result.get("type", ""))
        )
        entity_description = _normalize_extracted_text_value(
            result.get("entity_description", result.get("description", ""))
        )

        if entity_type == "step":
            entity_name = _canonicalize_step_entity_name(entity_name)

        if _is_placeholder_extracted_text(entity_name):
            return None

        result["entity_name"] = entity_name
        result["name"] = entity_name
        if entity_type:
            result["entity_type"] = entity_type
            result["type"] = entity_type
        if entity_description:
            result["entity_description"] = entity_description
            result["description"] = entity_description

        return result

    def _patched_relationship_handler(
        record_attributes: list[str], chunk_key: str, *args: Any, **kwargs: Any
    ):
        relation_marker = str(record_attributes[0]).lower() if record_attributes else ""
        if not record_attributes or (
            "relation" not in relation_marker and "relationship" not in relation_marker
        ):
            return original_relationship_handler(
                record_attributes, chunk_key, *args, **kwargs
            )

        if len(record_attributes) not in (5, 6):
            return original_relationship_handler(
                record_attributes, chunk_key, *args, **kwargs
            )

        timestamp, file_path = _extract_timestamp_and_file_path(args, kwargs)

        try:
            source = _sanitize_extracted_text(
                lightrag_operate, record_attributes[1], remove_inner_quotes=True
            )
            target = _sanitize_extracted_text(
                lightrag_operate, record_attributes[2], remove_inner_quotes=True
            )

            if not source or not target or source == target:
                return None
            if _is_placeholder_extracted_text(source) or _is_placeholder_extracted_text(
                target
            ):
                return None

            if len(record_attributes) == 6:
                if "relationship" in relation_marker and "relation" != relation_marker:
                    edge_description = _sanitize_extracted_text(
                        lightrag_operate, record_attributes[3]
                    )
                    edge_keywords = _sanitize_extracted_text(
                        lightrag_operate,
                        record_attributes[4],
                        remove_inner_quotes=True,
                    )
                else:
                    edge_keywords = _sanitize_extracted_text(
                        lightrag_operate,
                        record_attributes[3],
                        remove_inner_quotes=True,
                    )
                    edge_description = _sanitize_extracted_text(
                        lightrag_operate, record_attributes[4]
                    )
                weight = _parse_relation_weight(lightrag_operate, record_attributes[5])
            else:
                edge_keywords = _sanitize_extracted_text(
                    lightrag_operate,
                    record_attributes[3],
                    remove_inner_quotes=True,
                )
                edge_description = _sanitize_extracted_text(
                    lightrag_operate, record_attributes[4]
                )
                weight = _parse_relation_weight(lightrag_operate, record_attributes[-1])

            edge_keywords = edge_keywords.replace("，", ",")
            if _is_placeholder_extracted_text(edge_keywords):
                edge_keywords = ""
            if _is_placeholder_extracted_text(edge_description):
                edge_description = ""

            result = {
                "src_id": _canonicalize_step_entity_name(source),
                "tgt_id": _canonicalize_step_entity_name(target),
                "source_entity": _canonicalize_step_entity_name(source),
                "target_entity": _canonicalize_step_entity_name(target),
                "weight": weight,
                "description": edge_description,
                "keywords": edge_keywords,
                "source_id": chunk_key,
                "file_path": file_path,
            }
            if timestamp is not None:
                result["timestamp"] = timestamp
            return result

        except Exception:
            return original_relationship_handler(
                record_attributes, chunk_key, *args, **kwargs
            )

    lightrag_operate._handle_single_entity_extraction = _patched_entity_handler
    lightrag_operate._handle_single_relationship_extraction = (
        _patched_relationship_handler
    )
    lightrag_operate._raganything_extraction_patch_installed = True


def apply_extraction_profile(profile_name: str | None) -> str:
    profile = normalize_profile_name(profile_name)
    reset_extraction_profile()
    _install_lightrag_extraction_compatibility_patch()

    if profile == PROFILE_DEFAULT:
        return profile
    if profile != PROFILE_FIM:
        raise ValueError(f"Unsupported extraction profile: {profile}")

    fim_system_prompt, fim_user_prompt = _split_fim_extraction_prompt(
        _get_raganything_prompt("fim_entity_extraction", "")
    )
    fim_continue_prompt = _prepare_fim_continue_user_prompt(
        _get_raganything_prompt("fim_entity_continue_extraction", "")
    )

    if "entity_extraction_system_prompt" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_extraction_system_prompt"] = fim_system_prompt
    if "entity_extraction_user_prompt" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_extraction_user_prompt"] = fim_user_prompt
    if "entity_continue_extraction_user_prompt" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_continue_extraction_user_prompt"] = (
            fim_continue_prompt
        )
    if "entity_extraction_examples" in lightrag_prompt.PROMPTS:
        if "entity_extraction_system_prompt" in lightrag_prompt.PROMPTS:
            lightrag_prompt.PROMPTS["entity_extraction_examples"] = (
                _prepare_fim_examples()
            )
        else:
            lightrag_prompt.PROMPTS["entity_extraction_examples"] = (
                _prepare_legacy_fim_examples()
            )
    if "entity_extraction_json_system_prompt" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_extraction_json_system_prompt"] = (
            fim_system_prompt
        )
    if "entity_extraction_json_examples" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_extraction_json_examples"] = (
            _prepare_fim_examples()
        )
    if "entity_extraction" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_extraction"] = (
            _escape_literal_format_braces(
                _prepare_fim_prompt_template(
                    _get_raganything_prompt("fim_entity_extraction", "")
                )
            )
        )
    if "entity_continue_extraction" in lightrag_prompt.PROMPTS:
        lightrag_prompt.PROMPTS["entity_continue_extraction"] = (
            _escape_literal_format_braces(
                _prepare_fim_prompt_template(
                    _get_raganything_prompt("fim_entity_continue_extraction", "")
                )
            )
        )
    return profile


def prepare_addon_params(
    addon_params: dict[str, Any] | None,
    *,
    extraction_profile: str | None = None,
    graph_directed: bool | None = None,
) -> dict[str, Any]:
    prepared = dict(addon_params or {})
    profile = normalize_profile_name(
        extraction_profile or prepared.get("extraction_profile")
    )
    prepared["extraction_profile"] = profile

    if graph_directed is not None and "graph_directed" not in prepared:
        prepared["graph_directed"] = graph_directed

    if profile == PROFILE_FIM:
        prepared["entity_types"] = list(RAGANYTHING_PROMPTS["FIM_ENTITY_TYPES"])
        prepared.setdefault("entity_types_guidance", _fim_entity_types_guidance())
        prepared.setdefault("graph_directed", True)

    return prepared


def configure_lightrag_runtime(
    lightrag: Any,
    *,
    extraction_profile: str | None = None,
    graph_directed: bool | None = None,
) -> dict[str, Any]:
    addon_params = prepare_addon_params(
        getattr(lightrag, "addon_params", None),
        extraction_profile=extraction_profile,
        graph_directed=graph_directed,
    )
    lightrag.addon_params = addon_params
    apply_extraction_profile(addon_params.get("extraction_profile"))
    _upgrade_graph_storage_direction(
        getattr(lightrag, "chunk_entity_relation_graph", None),
        addon_params.get("graph_directed", False),
    )
    return addon_params


def _upgrade_graph_storage_direction(graph_storage: Any, directed: bool) -> None:
    if graph_storage is None:
        return

    try:
        import networkx as nx
    except Exception:
        return

    graph_storage.global_config.setdefault("addon_params", {})
    graph_storage.global_config["addon_params"]["graph_directed"] = bool(directed)

    graph = getattr(graph_storage, "_graph", None)
    if graph is None:
        return

    if directed and not graph.is_directed():
        graph_storage._graph = nx.DiGraph(graph)
    elif not directed and graph.is_directed():
        graph_storage._graph = nx.Graph(graph)
