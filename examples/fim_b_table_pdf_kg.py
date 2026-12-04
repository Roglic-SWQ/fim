#!/usr/bin/env python
"""
Minimal FIM-B table-heavy PDF knowledge graph extraction script.

Reference: examples/raganything_example.py
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "FIM-B"
DEFAULT_MINERU_MODEL_ROOT = PROJECT_ROOT / "mineru_models" / "PDF-Extract-Kit-1.0"
DEFAULT_MINERU_CONFIG = PROJECT_ROOT / "mineru_models" / "mineru_local_config.json"
DEFAULT_YOLO_CONFIG_DIR = PROJECT_ROOT / "mineru_models" / "ultralytics_config"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIM = 1536

sys.path.append(str(PROJECT_ROOT))

from raganything import RAGAnything, RAGAnythingConfig  # noqa: E402
from raganything.lightrag_profiles import (  # noqa: E402
    PROFILE_FIM,
    apply_extraction_profile,
    prepare_addon_params,
)


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def require_env(name: str) -> str:
    value = env(name)
    if value is None:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def llm_model_name() -> str:
    return require_env("LLM_MODEL")


def llm_base_url() -> str | None:
    return env("LLM_BINDING_HOST")


def llm_api_key() -> str:
    return require_env("LLM_BINDING_API_KEY")


def embedding_model_name() -> str:
    return env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def embedding_base_url() -> str | None:
    return env("EMBEDDING_BINDING_HOST") or llm_base_url()


def embedding_api_key() -> str:
    return env("EMBEDDING_BINDING_API_KEY") or llm_api_key()


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def is_cuda_memory_error(exc: Exception) -> bool:
    text = str(exc).lower()
    markers = (
        "cuda out of memory",
        "outofmemoryerror",
        "out of memory",
        "cublas",
        "cudnn",
        "cuda error",
        "not enough memory",
        "memory allocation",
        "onnxruntime",
    )
    return any(marker in text for marker in markers)


def setup_mineru_local_models(model_root: Path, config_path: Path) -> Path:
    model_root = model_root.resolve()
    config_path = config_path.resolve()

    # MinerU 2.x used the first layout below; MinerU 3.x (including 3.4.5)
    # uses the second one.  Keep both layouts valid because the CLI parser and
    # the model cache can be upgraded independently of this example script.
    model_layouts = {
        "legacy MinerU layout": [
            model_root / "models" / "Layout" / "YOLO" / "doclayout_yolo_docstructbench_imgsz1280_2501.pt",
            model_root / "models" / "OCR" / "paddleocr_torch",
            model_root / "models" / "ReadingOrder" / "layout_reader",
            model_root / "models" / "TabRec" / "SlanetPlus" / "slanet-plus.onnx",
            model_root / "models" / "TabRec" / "UnetStructure" / "unet.onnx",
            model_root / "models" / "TabCls" / "paddle_table_cls" / "PP-LCNet_x1_0_table_cls.onnx",
            model_root / "models" / "OriCls" / "paddle_orientation_classification" / "PP-LCNet_x1_0_doc_ori.onnx",
        ],
        "MinerU 3.x pipeline layout": [
            model_root / "models" / "Layout" / "PP-DocLayoutV2" / "model.safetensors",
            model_root / "models" / "Layout" / "PP-DocLayoutV2" / "config.json",
            model_root / "models" / "OCR" / "paddleocr_torch",
            model_root / "models" / "TabRec" / "SlanetPlus" / "slanet-plus.onnx",
            model_root / "models" / "TabRec" / "UnetStructure" / "unet.onnx",
            model_root / "models" / "TabCls" / "paddle_table_cls" / "PP-LCNet_x1_0_table_cls.onnx",
            model_root / "models" / "MFR" / "unimernet_hf_small_2503" / "model.safetensors",
            model_root / "models" / "MFR" / "pp_formulanet_plus_m" / "PP-FormulaNet_plus-M.pth",
        ],
    }

    missing_by_layout = {}
    for layout_name, required_paths in model_layouts.items():
        missing = [str(path) for path in required_paths if not path.exists()]
        if not missing:
            break
        missing_by_layout[layout_name] = missing
    else:
        details = []
        for layout_name, missing in missing_by_layout.items():
            details.append(f"[{layout_name}]\n" + "\n".join(missing))
        raise FileNotFoundError(
            "MinerU local model files are incomplete. Checked supported layouts:\n"
            + "\n".join(details)
        )

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "config_version": "1.3.2",
        "models-dir": {
            "pipeline": str(model_root),
        },
    }
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    os.environ["MINERU_MODEL_SOURCE"] = "local"
    os.environ["MINERU_TOOLS_CONFIG_JSON"] = str(config_path)
    DEFAULT_YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(DEFAULT_YOLO_CONFIG_DIR)
    return config_path


def device_candidates(device: str, disable_cpu_fallback: bool) -> list[str]:
    if device != "auto":
        return [device]
    if cuda_available():
        return ["cuda"] if disable_cpu_fallback else ["cuda", "cpu"]
    return ["cpu"]


def build_lightrag_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs = {
        "llm_model_name": llm_model_name(),
        "llm_model_max_async": args.llm_max_async,
        "default_llm_timeout": args.llm_timeout,
        "enable_llm_cache": True,
        "enable_llm_cache_for_entity_extract": True,
        "addon_params": prepare_addon_params(
            None,
            extraction_profile=args.extraction_profile,
            graph_directed=True,
        ),
    }
    if args.extraction_profile == PROFILE_FIM:
        kwargs.update(
            {
                "entity_extraction_use_json": True,
                "entity_extract_max_gleaning": 0,
                "entity_extract_max_records": int(
                    env("FIM_MAX_EXTRACTION_RECORDS", "20")
                ),
                "entity_extract_max_entities": int(
                    env("FIM_MAX_EXTRACTION_ENTITIES", "12")
                ),
            }
        )
    return kwargs


def sanitize_doc_status_for_lightrag(rag_dir: Path) -> int:
    """Move RAGAnything-only doc status keys into metadata before LightRAG resume."""
    doc_status_file = rag_dir / "kv_store_doc_status.json"
    if not doc_status_file.exists():
        return 0

    from dataclasses import fields
    from lightrag.base import DocProcessingStatus

    allowed_keys = {field.name for field in fields(DocProcessingStatus)}
    data = json.loads(doc_status_file.read_text(encoding="utf-8"))
    changed = 0

    for doc_id, status_data in data.items():
        if not isinstance(status_data, dict):
            continue

        extra = {
            key: value
            for key, value in status_data.items()
            if key not in allowed_keys
        }
        if not extra:
            continue

        metadata = status_data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}

        raganything_extra = metadata.get("raganything_extra_status")
        if not isinstance(raganything_extra, dict):
            raganything_extra = {}
        raganything_extra.update(extra)
        metadata["raganything_extra_status"] = raganything_extra
        status_data["metadata"] = metadata

        for key in extra:
            status_data.pop(key, None)

        logging.info(
            "Moved unsupported doc_status keys for %s into metadata: %s",
            doc_id,
            ", ".join(sorted(extra)),
        )
        changed += 1

    if changed:
        doc_status_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return changed


async def fim_b_llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> str:
    if kwargs.get("response_format") == {"type": "json_object"}:
        kwargs.setdefault("max_tokens", int(env("FIM_EXTRACT_MAX_TOKENS", "4096")))
        kwargs.setdefault("temperature", 0)
    return await openai_complete_if_cache(
        llm_model_name(),
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=llm_api_key(),
        base_url=llm_base_url(),
        **kwargs,
    )


async def fim_b_embedding_func(texts: list[str]):
    # Call the undecorated implementation here.  lightrag's public
    # ``openai_embed`` wrapper assumes its historical 1536-dimension default,
    # while local BGE-M3 returns 1024 dimensions; the outer EmbeddingFunc is
    # configured from the probed model dimension below.
    return await openai_embed.func(
        texts,
        model=embedding_model_name(),
        api_key=embedding_api_key(),
        base_url=embedding_base_url(),
    )


async def test_model_connections() -> int:
    llm_response = await fim_b_llm_model_func(
        "Reply with exactly: OK",
        max_tokens=8,
        temperature=0,
    )
    if "OK" not in llm_response:
        raise RuntimeError(f"Unexpected LLM connectivity response: {llm_response!r}")

    embeddings = await fim_b_embedding_func(["ping"])
    embedding_dim = len(embeddings[0])
    print(f"LLM connection OK: {llm_model_name()}")
    print(f"Embedding connection OK: {embedding_model_name()} dim={embedding_dim}")
    return embedding_dim


def configure_logging(output_root: Path, verbose: bool = False) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    log_file = output_root / "fim_b_table_pdf_kg.log"

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    set_verbose_debug(verbose)
    print(f"Log file: {log_file}")


def count_content_blocks(parse_dir: Path) -> dict[str, Any]:
    counts: dict[str, int] = {}
    content_list_files = []

    for content_file in parse_dir.rglob("*_content_list.json"):
        content_list_files.append(str(content_file))
        try:
            items = json.loads(content_file.read_text(encoding="utf-8"))
        except Exception as exc:
            counts[f"unreadable:{content_file.name}"] = 1
            logging.warning("Could not read %s: %s", content_file, exc)
            continue

        for item in items:
            item_type = item.get("type", "unknown") if isinstance(item, dict) else "unknown"
            counts[item_type] = counts.get(item_type, 0) + 1

    return {
        "content_list_files": content_list_files,
        "block_counts": counts,
    }


def write_run_summary(
    output_root: Path,
    pdf_path: Path | None,
    parse_dir: Path,
    rag_dir: Path,
    embedding_dim: int,
    mineru_model_root: Path,
    device_used: str | None,
) -> Path:
    graph_file = rag_dir / "graph_chunk_entity_relation.graphml"
    summary = {
        "source_pdf": str(pdf_path) if pdf_path else None,
        "output_root": str(output_root),
        "parse_output_dir": str(parse_dir),
        "rag_working_dir": str(rag_dir),
        "graph_file": str(graph_file),
        "graph_file_exists": graph_file.exists(),
        "llm_model": llm_model_name(),
        "llm_base_url": llm_base_url(),
        "embedding_model": embedding_model_name(),
        "embedding_dim": embedding_dim,
        "mineru_model_root": str(mineru_model_root),
        "mineru_device_used": device_used,
        **count_content_blocks(parse_dir),
    }
    summary_file = output_root / "run_summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_file


def require_graph_file(rag_dir: Path) -> Path:
    graph_file = rag_dir / "graph_chunk_entity_relation.graphml"
    if not graph_file.exists():
        raise RuntimeError(
            "LightRAG processing did not produce graph_chunk_entity_relation.graphml. "
            "Check kv_store_doc_status.json and fim_b_table_pdf_kg.log for the real failure."
        )
    return graph_file


def require_doc_processed(rag_dir: Path, doc_id: str) -> None:
    doc_status_file = rag_dir / "kv_store_doc_status.json"
    if not doc_status_file.exists():
        raise RuntimeError(f"LightRAG doc status file is missing: {doc_status_file}")

    data = json.loads(doc_status_file.read_text(encoding="utf-8"))
    status_data = data.get(doc_id)
    if not isinstance(status_data, dict):
        raise RuntimeError(f"LightRAG doc status is missing for doc_id={doc_id!r}")

    status = status_data.get("status", "unknown")
    if str(status).lower() == "processed":
        return

    error_msg = status_data.get("error_msg", "")
    raise RuntimeError(
        f"LightRAG document {doc_id!r} is not processed: status={status!r}"
        + (f", error_msg={error_msg!r}" if error_msg else "")
    )


async def queue_failed_doc_retry(lightrag) -> str:
    from lightrag.kg.shared_storage import (
        commit_manual_retry_request,
        get_namespace_data,
        get_namespace_lock,
        get_pipeline_ingress,
    )

    request_id = uuid4().hex
    pipeline_status = await get_namespace_data(
        "pipeline_status", workspace=lightrag.workspace
    )
    pipeline_status_lock = get_namespace_lock(
        "pipeline_status", workspace=lightrag.workspace
    )
    ingress = await get_pipeline_ingress(lightrag.workspace)
    state: dict[str, Any] = {}
    refusal = await commit_manual_retry_request(
        pipeline_status,
        pipeline_status_lock,
        ingress,
        request_id,
        state,
    )
    if refusal:
        message = getattr(refusal, "message", str(refusal))
        raise RuntimeError(f"Could not queue failed-document retry: {message}")
    return request_id


async def run(args: argparse.Namespace) -> None:
    output_root = args.output_root.resolve()
    parse_dir = output_root / "mineru_parse"
    rag_dir = output_root / "rag_storage"
    parse_dir.mkdir(parents=True, exist_ok=True)
    rag_dir.mkdir(parents=True, exist_ok=True)

    configure_logging(output_root, args.verbose)
    apply_extraction_profile(args.extraction_profile)
    if not args.resume_text_only:
        mineru_config = setup_mineru_local_models(
            args.mineru_model_root, args.mineru_config
        )
        print(f"MinerU local model root: {args.mineru_model_root.resolve()}")
        print(f"MinerU config: {mineru_config}")

    embedding_dim = await test_model_connections()

    if args.check_only:
        summary_file = write_run_summary(
            output_root,
            None,
            parse_dir,
            rag_dir,
            embedding_dim,
            args.mineru_model_root.resolve(),
            None,
        )
        print(f"Check-only summary: {summary_file}")
        return

    if args.resume_text_only:
        sanitized_count = sanitize_doc_status_for_lightrag(rag_dir)
        if sanitized_count:
            print(f"Sanitized LightRAG doc status records: {sanitized_count}")

        config = RAGAnythingConfig(
            working_dir=str(rag_dir),
            parser=args.parser,
            parse_method=args.parse_method,
            parser_output_dir=str(parse_dir),
            enable_image_processing=args.enable_images,
            enable_table_processing=True,
            enable_equation_processing=args.enable_equations,
            display_content_stats=True,
            context_window=args.context_window,
            max_context_tokens=args.max_context_tokens,
        )

        rag = RAGAnything(
            config=config,
            llm_model_func=fim_b_llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=args.max_embed_tokens,
                func=fim_b_embedding_func,
            ),
            lightrag_kwargs=build_lightrag_kwargs(args),
        )

        try:
            init_result = await rag._ensure_lightrag_initialized()
            if not init_result.get("success"):
                raise RuntimeError(init_result.get("error", "LightRAG init failed"))

            status_before = await rag.lightrag.get_processing_status()
            print(f"LightRAG status before resume: {status_before}")
            print(
                "Resuming LightRAG text entity extraction "
                f"(max_async={args.llm_max_async}, timeout={args.llm_timeout}s)"
            )
            if int(status_before.get("failed", 0) or 0) > 0:
                request_id = await queue_failed_doc_retry(rag.lightrag)
                print(f"Queued LightRAG failed-document retry: {request_id}")
            await rag.lightrag.apipeline_process_enqueue_documents()
            status_after = await rag.lightrag.get_processing_status()
            print(f"LightRAG status after resume: {status_after}")
        finally:
            await rag.finalize_storages()

        graph_file = require_graph_file(rag_dir)
        require_doc_processed(rag_dir, args.doc_id)

        summary_file = write_run_summary(
            output_root,
            None,
            parse_dir,
            rag_dir,
            embedding_dim,
            args.mineru_model_root.resolve(),
            None,
        )
        print(f"FIM-B text extraction resume complete: {output_root}")
        print(f"Run summary: {summary_file}")
        print(f"Knowledge graph: {graph_file}")
        return

    pdf_path = args.pdf.resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path}")

    devices = device_candidates(args.device, args.disable_cpu_fallback)
    device_used = None
    last_error: Exception | None = None

    for index, device in enumerate(devices):
        os.environ["MINERU_DEVICE_MODE"] = device
        os.environ["MINERU_FORMULA_ENABLE"] = str(args.enable_equations).lower()
        os.environ["MINERU_TABLE_ENABLE"] = "true"
        os.environ.pop("MINERU_VIRTUAL_VRAM_SIZE", None)
        print(f"Starting MinerU/RAGAnything with device={device}")

        config = RAGAnythingConfig(
            working_dir=str(rag_dir),
            parser=args.parser,
            parse_method=args.parse_method,
            parser_output_dir=str(parse_dir),
            enable_image_processing=args.enable_images,
            enable_table_processing=True,
            enable_equation_processing=args.enable_equations,
            display_content_stats=True,
            context_window=args.context_window,
            max_context_tokens=args.max_context_tokens,
        )

        rag = RAGAnything(
            config=config,
            llm_model_func=fim_b_llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=args.max_embed_tokens,
                func=fim_b_embedding_func,
            ),
            lightrag_kwargs=build_lightrag_kwargs(args),
        )

        parser_kwargs: dict[str, Any] = {
            "table": True,
            "formula": args.enable_equations,
            "device": device,
            "backend": args.backend,
        }
        for name in ("lang", "source", "start_page", "end_page"):
            value = getattr(args, name)
            if value is not None:
                parser_kwargs[name] = value

        try:
            process_ok = await rag.process_document_complete(
                file_path=str(pdf_path),
                output_dir=str(parse_dir),
                parse_method=args.parse_method,
                doc_id=args.doc_id,
                display_stats=True,
                **parser_kwargs,
            )
            if not process_ok:
                raise RuntimeError("RAGAnything document processing returned False")
            device_used = device
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            should_retry_cpu = (
                device.startswith("cuda")
                and index + 1 < len(devices)
                and is_cuda_memory_error(exc)
            )
            if should_retry_cpu:
                logging.warning(
                    "CUDA/GPU memory-related failure detected. Retrying with CPU. Error: %s",
                    exc,
                )
            else:
                raise
        finally:
            await rag.finalize_storages()

    if last_error is not None:
        raise last_error

    graph_file = require_graph_file(rag_dir)
    require_doc_processed(rag_dir, args.doc_id)

    summary_file = write_run_summary(
        output_root,
        pdf_path,
        parse_dir,
        rag_dir,
        embedding_dim,
        args.mineru_model_root.resolve(),
        device_used,
    )
    print(f"FIM-B extraction complete: {output_root}")
    print(f"Run summary: {summary_file}")
    print(f"Knowledge graph: {graph_file}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a table-focused knowledge graph from a PDF into output/FIM-B."
    )
    parser.add_argument("pdf", nargs="?", type=Path, help="Path to the PDF to process")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root directory. Default: output/FIM-B",
    )
    parser.add_argument(
        "--parser",
        choices=("mineru", "docling"),
        default=env("PARSER", "mineru"),
        help="Document parser to use. Default: mineru",
    )
    parser.add_argument(
        "--parse-method",
        choices=("auto", "ocr", "txt"),
        default=env("PARSE_METHOD", "auto"),
        help="MinerU parse method. Use ocr for scanned PDFs.",
    )
    parser.add_argument(
        "--mineru-model-root",
        type=Path,
        default=DEFAULT_MINERU_MODEL_ROOT,
        help="Local MinerU pipeline model root. Default: mineru_models/PDF-Extract-Kit-1.0",
    )
    parser.add_argument(
        "--mineru-config",
        type=Path,
        default=DEFAULT_MINERU_CONFIG,
        help="MinerU local config JSON path. Default: mineru_models/mineru_local_config.json",
    )
    parser.add_argument("--lang", help="OCR language hint passed to MinerU, e.g. ch or en")
    parser.add_argument(
        "--device",
        default=env("MINERU_DEVICE_MODE", "auto"),
        help="MinerU device: auto, cpu, cuda, cuda:0, etc. Default: auto.",
    )
    parser.add_argument(
        "--backend",
        default="pipeline",
        help="MinerU backend. Keep pipeline for the local small-model parser.",
    )
    parser.add_argument("--source", help="Optional MinerU model source")
    parser.add_argument("--start-page", type=int, help="0-based first page to process")
    parser.add_argument("--end-page", type=int, help="0-based last page to process")
    parser.add_argument(
        "--enable-images",
        action="store_true",
        help="Also process image blocks. Off by default to keep table PDF extraction minimal.",
    )
    parser.add_argument(
        "--enable-equations",
        action="store_true",
        help="Also parse and process equation blocks.",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=int(env("CONTEXT_WINDOW", "1")),
        help="Neighboring page/chunk context window for table analysis.",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=int(env("MAX_CONTEXT_TOKENS", "2000")),
        help="Max context tokens for each table analysis prompt.",
    )
    parser.add_argument(
        "--max-embed-tokens",
        type=int,
        default=int(env("MAX_EMBED_TOKENS", "8192")),
        help="Max tokens per embedding call.",
    )
    parser.add_argument(
        "--doc-id",
        default="FIM-B",
        help="Document id used inside LightRAG storage. Default: FIM-B",
    )
    parser.add_argument(
        "--extraction-profile",
        choices=("default", "fim"),
        default=PROFILE_FIM,
        help="Entity extraction profile. Default: fim.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only test LLM/embedding connectivity and create output/FIM-B summary.",
    )
    parser.add_argument(
        "--resume-text-only",
        action="store_true",
        help=(
            "Resume LightRAG text entity extraction from existing rag_storage failed/"
            "pending documents without running MinerU parsing again."
        ),
    )
    parser.add_argument(
        "--llm-max-async",
        type=int,
        default=int(env("MAX_ASYNC", "4")),
        help="Max concurrent LightRAG LLM calls. Default: 4.",
    )
    parser.add_argument(
        "--llm-timeout",
        type=int,
        default=int(env("LLM_TIMEOUT", "600")),
        help="LightRAG LLM function timeout in seconds. Default: 600.",
    )
    parser.add_argument(
        "--disable-cpu-fallback",
        action="store_true",
        help="Do not retry with CPU when CUDA/GPU memory errors occur.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser


def main() -> None:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    args = build_arg_parser().parse_args()

    if not args.check_only and not args.resume_text_only and args.pdf is None:
        raise SystemExit(
            "PDF path is required unless --check-only or --resume-text-only is used."
        )

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
