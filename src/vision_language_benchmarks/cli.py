from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vision_language_benchmarks.atomic import atomic_write_json
from vision_language_benchmarks.datasets.prepare import prepare_dataset
from vision_language_benchmarks.embedding_dimensions import resolve_embedding_dimension
from vision_language_benchmarks.errors import BenchmarkError
from vision_language_benchmarks.evaluation.runner import run_benchmark
from vision_language_benchmarks.hardware import doctor_report
from vision_language_benchmarks.paths import PROJECT_ROOT, RESULTS_ROOT
from vision_language_benchmarks.registry import (
    DATASETS,
    MODELS,
    RETRIEVAL_VARIANTS,
    ProtocolName,
    RetrievalVariant,
    canonical_language,
    dataset_registry_dict,
    get_dataset,
    get_model,
    language_is_supported,
    model_registry_dict,
    normalize_retrieval_variant,
)
from vision_language_benchmarks.reporting.aggregate import generate_reports, load_results
from vision_language_benchmarks.reporting.lifecycle import build_result_lifecycle
from vision_language_benchmarks.reproducibility import (
    reproducibility_report,
    require_clean_source_preflight,
)

SUITES: dict[str, dict[str, Any]] = {
    "core-en": {
        "models": (
            "openai_clip_b32",
            "embeddinggemma2",
            "openclip_b32_laion2b",
            "openclip_l14_laion2b",
            "siglip2_base_224",
        ),
        "datasets": ("cifar10", "cifar100", "mscoco_captions"),
        "languages": ("en",),
        "protocol": "p0",
    },
    "core-ja": {
        "models": (
            "embeddinggemma2",
            "rinna_ja_clip_b16",
            "openclip_multilingual_b32",
            "siglip2_base_224",
        ),
        "datasets": ("crossmodal3600",),
        "languages": ("en", "ja"),
        "protocol": "p2",
    },
}


def _write_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "Unknown"
    size = float(value)
    for unit in ("bytes", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:,.0f} {unit}" if unit == "bytes" else f"{size:.2f} {unit}"
        size /= 1024
    raise ValueError("Could not format checkpoint size.")


def _dataset_download_estimate(dataset_key: str) -> str:
    if dataset_key in {"cifar10", "cifar100"}:
        return "The preparation check budgets 200 MiB for the archive and extraction."
    if dataset_key == "mscoco_captions":
        return "Approximately 5 GiB for the 5K test images, plus annotation files."
    if dataset_key == "crossmodal3600":
        return (
            "The official page lists 302 MiB of images, 17 MiB of captions, and a 1.3 MiB "
            "image-attribution CSV; temporary extraction space is also required."
        )
    if dataset_key.startswith("vidore_v3_"):
        return (
            "Downloads the pinned English corpus, query, and qrels parquet files from "
            "Hugging Face; non-English ViDoRe configs are not downloaded."
        )
    return "No download size is available; this dataset is currently blocked."


def _run_plan(
    model_key: str,
    dataset_key: str,
    *,
    protocol: ProtocolName,
    language: str,
    precision: str,
    device: str,
    batch_size: int,
    seed: int,
    output: Path,
    confirm_data_terms: bool = False,
    retrieval_variant: RetrievalVariant | None = None,
    embedding_dimension: int | None = None,
) -> dict[str, Any]:
    model = get_model(model_key)
    dataset = get_dataset(dataset_key)
    if dataset.key.startswith("vidore_v3_") and protocol != "p2":
        raise ValueError("ViDoRe v3 document retrieval requires the P2 protocol.")
    resolved_embedding_dimension = resolve_embedding_dimension(
        model.key,
        embedding_dimension,
    )
    normalized_language = canonical_language(language)
    resolved_retrieval_variant = normalize_retrieval_variant(dataset_key, retrieval_variant)
    if dataset.key == "crossmodal3600" and protocol != "p2":
        raise ValueError("XM3600 retrieval variants are an additional dimension of P2.")
    model_access = (
        "blocked"
        if model.weight_license_status in {"blocked", "unverified"}
        else "available"
    )
    model_access_reason = (
        (
            model.weight_license_reason
            or f"Model weights for {model.name!r} are not verified for use."
        )
        if model_access == "blocked"
        else None
    )
    if dataset.access_status == "blocked" or dataset.license_status == "blocked":
        access = "blocked"
        access_reason = dataset.access_reason
    elif (
        dataset.license_status == "requires_user_confirmation"
        and not confirm_data_terms
    ):
        access = "requires_data_terms_confirmation"
        access_reason = (
            f"Review {dataset.source}; pass --confirm-data-terms only if authorized "
            "to use this dataset."
        )
    elif normalized_language not in dataset.languages:
        access = "unsupported_language"
        access_reason = (
            f"{dataset.key} does not provide {normalized_language}; "
            f"available: {', '.join(dataset.languages)}."
        )
    elif not language_is_supported(model, normalized_language):
        access = "unsupported_model_language"
        access_reason = f"{model.name} does not support {normalized_language}."
    elif dataset.task not in model.supported_tasks:
        access = "unsupported_task"
        access_reason = f"{model.name} does not support {dataset.task}."
    else:
        access = "available"
        access_reason = None
    return {
        "model": {
            "key": model.key,
            "name": model.name,
            "repository": model.hf_repository or model.model_id,
            "revision": model.checkpoint_revision or model.repository_revision,
            "pretrained_tag": model.pretrained_tag,
            "license": model.license,
            "weight_license_status": model.weight_license_status,
            "weight_license_reason": model.weight_license_reason,
            "architecture": model.architecture,
            "global_embedding_dimension": model.global_embedding_dimension,
            "experimental_languages": list(model.experimental_languages),
            "expected_checkpoint_components": [
                asdict(component) for component in model.expected_checkpoint_components
            ],
            "access": model_access,
            "access_reason": model_access_reason,
            "supported_languages": list(model.languages),
            "checkpoint_filename": model.checkpoint_filename,
            "checkpoint_size_bytes": model.checkpoint_size_bytes,
            "checkpoint_size_human": _format_bytes(model.checkpoint_size_bytes),
            "download_size": (
                f"{_format_bytes(model.checkpoint_size_bytes)} for the pinned checkpoint "
                "file; configuration and tokenizer files may add more. Cached files are reused."
                if model.checkpoint_size_bytes is not None
                else "Unknown; cached files are reused, but the uncached checkpoint size "
                "has not been established."
            ),
            "tokenizer_repository": (
                model.tokenizer_repository or f"open_clip:{model.model_id}"
            ),
            "tokenizer_revision": model.tokenizer_revision,
            "tokenizer_license": model.tokenizer_license,
        },
        "dataset": {
            "key": dataset.key,
            "name": dataset.name,
            "split": dataset.split,
            "task": dataset.task,
            "expected_images": dataset.expected_images,
            "expected_texts": dataset.expected_texts,
            "expected_text_counts_by_language": dict(
                dataset.expected_text_counts_by_language
            ),
            "expected_text_candidates": dataset.expected_text_count(
                normalized_language,
                resolved_retrieval_variant,
            ),
            "download_estimate": _dataset_download_estimate(dataset.key),
            "license": dataset.license,
            "license_status": dataset.license_status,
            "access": access,
            "access_reason": access_reason,
        },
        "evaluation": {
            "protocol": protocol,
            "language": normalized_language,
            "retrieval_variant": resolved_retrieval_variant,
            "precision": precision,
            "device": device,
            "batch_size": batch_size,
            "seed": seed,
            "output": str(output),
            "embedding_dimension": resolved_embedding_dimension,
        },
    }


def _authorize_downloads(plan: dict[str, Any], yes: bool) -> bool:
    _write_json(plan)
    if yes:
        return True
    if not sys.stdin.isatty():
        print(
            "No download or evaluation started. Review the plan and pass --yes to authorize it.",
            file=sys.stderr,
        )
        return False
    answer = input("Proceed with any required downloads and evaluation? [y/N] ").strip().lower()
    return answer in {"y", "yes"}


def _command_doctor(args: argparse.Namespace) -> int:
    hardware = doctor_report(args.device)
    if not args.reproducibility:
        _write_json(hardware)
        return 0 if hardware["ok"] else 2

    preflight = reproducibility_report(
        PROJECT_ROOT,
        args.output,
        expected_source_commit_sha=args.expected_source_commit,
        uv_executable=args.uv_executable,
    )
    configuration: dict[str, Any] = {
        "ok": False,
        "error": "Pass both --model and --dataset to validate a benchmark configuration.",
    }
    if args.model is not None and args.dataset is not None:
        try:
            plan = _run_plan(
                args.model,
                args.dataset,
                protocol=args.protocol,
                language=args.language,
                precision=args.precision,
                device=args.device,
                batch_size=args.batch_size,
                seed=args.seed,
                output=args.output,
                confirm_data_terms=args.confirm_data_terms,
                retrieval_variant=args.retrieval_variant,
                embedding_dimension=args.embedding_dimension,
            )
        except (BenchmarkError, ValueError) as error:
            configuration = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        else:
            configuration = {
                "ok": (
                    plan["dataset"]["access"] == "available"
                    and plan["model"]["access"] == "available"
                ),
                "model": plan["model"],
                "dataset": plan["dataset"],
                "evaluation": plan["evaluation"],
            }
            if not configuration["ok"]:
                configuration["error"] = (
                    plan["model"]["access_reason"]
                    if plan["model"]["access"] != "available"
                    else plan["dataset"]["access_reason"]
                )

    cuda_ok = args.device == "cuda" and bool(
        hardware.get("torch", {}).get("cuda_available")
    )
    report = {
        "ok": bool(preflight["ok"] and configuration["ok"] and cuda_ok),
        "hardware": hardware,
        "reproducibility": preflight,
        "requested_configuration": configuration,
        "cuda_required": True,
        "cuda_available": cuda_ok,
    }
    _write_json(report)
    return 0 if report["ok"] else 2


def _command_list(args: argparse.Namespace) -> int:
    _write_json(model_registry_dict() if args.kind == "models" else dataset_registry_dict())
    return 0


def _command_prepare(args: argparse.Namespace) -> int:
    dataset = get_dataset(args.dataset)
    plan = {
        "dataset": dataset.name,
        "key": dataset.key,
        "split": dataset.split,
        "expected_images": dataset.expected_images,
        "expected_texts": dataset.expected_texts,
        "expected_text_counts_by_language": dict(dataset.expected_text_counts_by_language),
        "download_estimate": _dataset_download_estimate(dataset.key),
        "license": dataset.license,
        "license_status": dataset.license_status,
        "access_status": dataset.access_status,
        "access_reason": dataset.access_reason or None,
    }
    if dataset.access_status == "blocked" or dataset.license_status == "blocked":
        _write_json(plan)
        return 2
    if dataset.license_status == "requires_user_confirmation" and not args.confirm_data_terms:
        _write_json({"preparation": plan})
        print(
            "No dataset download started. Review the source terms and pass "
            "--confirm-data-terms only if you are authorized to use this dataset.",
            file=sys.stderr,
        )
        return 2
    if not _authorize_downloads({"preparation": plan}, args.yes):
        return 2
    record = prepare_dataset(
        dataset.key,
        progress=_progress,
        confirm_data_terms=args.confirm_data_terms,
    )
    _write_json(record)
    return 0


def _command_run(args: argparse.Namespace) -> int:
    if args.strict_reproducibility:
        if args.device == "cpu":
            raise ValueError("Strict reproducibility requires a CUDA device.")
        if args.allow_cpu_fallback:
            raise ValueError("Strict reproducibility does not allow CPU fallback.")
    dataset = get_dataset(args.dataset)
    if args.split is not None and args.split != dataset.split:
        raise ValueError(
            f"Dataset {dataset.key!r} uses split {dataset.split!r}, not {args.split!r}."
        )
    plan = _run_plan(
        args.model,
        args.dataset,
        protocol=args.protocol,
        language=args.language,
        precision=args.precision,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        output=args.output,
        confirm_data_terms=args.confirm_data_terms,
        retrieval_variant=args.retrieval_variant,
        embedding_dimension=args.embedding_dimension,
    )
    if args.strict_reproducibility:
        if (
            plan["dataset"]["access"] != "available"
            or plan["model"]["access"] != "available"
        ):
            access_reason = (
                plan["model"]["access_reason"]
                if plan["model"]["access"] != "available"
                else plan["dataset"]["access_reason"]
            )
            raise ValueError(
                "Strict reproducibility requires an available model and dataset: "
                f"{access_reason}"
            )
        require_clean_source_preflight(
            PROJECT_ROOT,
            args.output,
            args.expected_source_commit,
            uv_executable=args.uv_executable,
        )
    if args.dry_run:
        _write_json({"dry_run": True, **plan})
        return 0
    if (
        plan["dataset"]["access"] == "available"
        and plan["model"]["access"] == "available"
        and not _authorize_downloads(plan, args.yes)
    ):
        return 2
    result = run_benchmark(
        args.model,
        args.dataset,
        protocol=args.protocol,
        language=args.language,
        precision=args.precision,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        results_root=args.output,
        resume=args.resume,
        force=args.force,
        allow_cpu_fallback=args.allow_cpu_fallback,
        confirm_data_terms=args.confirm_data_terms,
        retrieval_variant=args.retrieval_variant,
        embedding_dimension=args.embedding_dimension,
        strict_reproducibility=args.strict_reproducibility,
        expected_source_commit_sha=args.expected_source_commit,
        uv_executable=args.uv_executable,
        progress=_progress,
    )
    _write_json(result)
    return _result_exit_code(result)


def _suite_plans(args: argparse.Namespace) -> list[dict[str, Any]]:
    suite = SUITES[args.name]
    model_keys = args.models or suite["models"]
    dataset_keys = args.datasets or suite["datasets"]
    languages = args.languages or suite["languages"]
    protocol: ProtocolName = args.protocol or suite["protocol"]
    plans: list[dict[str, Any]] = []
    for model_key in model_keys:
        get_model(model_key)
    for dataset_key in dataset_keys:
        get_dataset(dataset_key)
    for model_key in model_keys:
        for dataset_key in dataset_keys:
            for language in languages:
                plans.append(
                    _run_plan(
                        model_key,
                        dataset_key,
                        protocol=protocol,
                        language=language,
                        precision=args.precision,
                        device=args.device,
                        batch_size=args.batch_size,
                        seed=args.seed,
                        output=args.output,
                        confirm_data_terms=args.confirm_data_terms,
                        retrieval_variant=args.retrieval_variant,
                        embedding_dimension=args.embedding_dimension,
                    )
                )
    return plans


def _command_suite(args: argparse.Namespace) -> int:
    if args.strict_reproducibility:
        if args.device == "cpu":
            raise ValueError("Strict reproducibility requires a CUDA device.")
        if args.allow_cpu_fallback:
            raise ValueError("Strict reproducibility does not allow CPU fallback.")
    plans = _suite_plans(args)
    if args.strict_reproducibility:
        unavailable = [
            plan
            for plan in plans
            if (
                plan["dataset"]["access"] != "available"
                or plan["model"]["access"] != "available"
            )
        ]
        if unavailable:
            access_reason = (
                unavailable[0]["model"]["access_reason"]
                if unavailable[0]["model"]["access"] != "available"
                else unavailable[0]["dataset"]["access_reason"]
            )
            raise ValueError(
                "Strict reproducibility requires every suite configuration to be "
                "available; blocked configuration: "
                f"{unavailable[0]['model']['key']} / {unavailable[0]['dataset']['key']} "
                f"/ {unavailable[0]['evaluation']['language']} "
                f"({access_reason})."
            )
        require_clean_source_preflight(
            PROJECT_ROOT,
            args.output,
            args.expected_source_commit,
            uv_executable=args.uv_executable,
        )
    if args.dry_run:
        _write_json({"dry_run": True, "suite": args.name, "plans": plans})
        return 0
    _write_json({"suite": args.name, "plans": plans})
    requires_authorization = any(
        plan["dataset"]["access"] == "available"
        and plan["model"]["access"] == "available"
        for plan in plans
    )
    if requires_authorization and not args.yes:
        if not sys.stdin.isatty():
            print(
                "No suite started. Review all plans and pass --yes to authorize downloads.",
                file=sys.stderr,
            )
            return 2
        answer = input("Proceed with the suite and any required downloads? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            return 2
    suite = SUITES[args.name]
    model_keys = args.models or suite["models"]
    dataset_keys = args.datasets or suite["datasets"]
    languages = args.languages or suite["languages"]
    protocol: ProtocolName = args.protocol or suite["protocol"]
    results = [
        run_benchmark(
            model_key,
            dataset_key,
            protocol=protocol,
            language=language,
            precision=args.precision,
            device=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
            results_root=args.output,
            resume=args.resume,
            force=args.force,
            allow_cpu_fallback=args.allow_cpu_fallback,
            confirm_data_terms=args.confirm_data_terms,
            retrieval_variant=args.retrieval_variant,
            embedding_dimension=args.embedding_dimension,
            strict_reproducibility=args.strict_reproducibility,
            expected_source_commit_sha=args.expected_source_commit,
            uv_executable=args.uv_executable,
            progress=_progress,
        )
        for model_key in model_keys
        for dataset_key in dataset_keys
        for language in languages
    ]
    _write_json(
        {
            "suite": args.name,
            "results": [
                {
                    "run_id": item["benchmark_metadata"]["run_id"],
                    "model": item["model"],
                    "dataset": item["dataset"],
                    "language": item["language"],
                    "status": item["status"],
                    "reason": item["benchmark_metadata"]["reason_if_not_success"],
                }
                for item in results
            ],
        }
    )
    codes = [_result_exit_code(result) for result in results]
    return 1 if 1 in codes else 2 if any(code == 2 for code in codes) else 0


def _result_exit_code(result: dict[str, Any]) -> int:
    status = result["status"]
    if status == "completed":
        return 0
    return 1 if status == "failed" else 2


def _command_report(args: argparse.Namespace) -> int:
    files = generate_reports(
        args.input,
        args.output,
        publishable=args.publishable,
        lifecycle_path=args.lifecycle,
        expected_source_commit_sha=args.expected_source_commit,
        baseline_input_path=args.baseline_input,
        baseline_lifecycle_path=args.baseline_lifecycle,
        comparison_input_paths=tuple(args.comparison_input or ()),
        comparison_lifecycle_paths=tuple(args.comparison_lifecycle or ()),
    )
    _write_json({name: str(path) for name, path in files.items()})
    return 0


def _command_lifecycle(args: argparse.Namespace) -> int:
    results = [
        result
        for input_path in args.input
        for result in load_results(input_path)
    ]
    lifecycle = build_result_lifecycle(
        results,
        args.frozen_source_commit,
        tuple(args.attempt_manifest or ()),
    )
    atomic_write_json(args.output, lifecycle)
    _write_json(
        {
            "output": str(args.output),
            "result_count": len(lifecycle["entries"]),
            "attempt_count": len(lifecycle["attempts"]),
            "state_counts": lifecycle["state_counts"],
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vlbench",
        description="Reproducible vision-language model benchmark tooling.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Inspect Python, CUDA, GPU, storage, and auth.")
    doctor.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    doctor.add_argument(
        "--reproducibility",
        action="store_true",
        help="Verify a clean committed source, ignored staging, uv.lock, CUDA, and config.",
    )
    doctor.add_argument("--model", choices=tuple(sorted(MODELS)))
    doctor.add_argument("--dataset", choices=tuple(sorted(DATASETS)))
    doctor.add_argument("--language", default="en")
    doctor.add_argument("--protocol", choices=("p0", "p1", "p2"), default="p0")
    doctor.add_argument(
        "--retrieval-variant",
        choices=RETRIEVAL_VARIANTS,
        help="XM3600 caption selection to validate.",
    )
    doctor.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    doctor.add_argument("--batch-size", type=int, default=16)
    doctor.add_argument("--embedding-dimension", type=int)
    doctor.add_argument("--seed", type=int, default=0)
    doctor.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "benchmark-staging" / "doctor",
    )
    doctor.add_argument("--expected-source-commit")
    doctor.add_argument("--uv-executable", type=Path)
    doctor.add_argument("--confirm-data-terms", action="store_true")
    doctor.set_defaults(handler=_command_doctor)

    listing = commands.add_parser("list", help="List registered models or datasets.")
    listing.add_argument("kind", choices=("models", "datasets"))
    listing.set_defaults(handler=_command_list)

    datasets = commands.add_parser("datasets", help="Prepare benchmark datasets.")
    dataset_commands = datasets.add_subparsers(dest="dataset_command", required=True)
    prepare = dataset_commands.add_parser("prepare", help="Download and verify a dataset.")
    prepare.add_argument("--dataset", choices=tuple(sorted(DATASETS)), required=True)
    prepare.add_argument(
        "--yes",
        action="store_true",
        help="Authorize any required network downloads after reviewing the plan.",
    )
    prepare.add_argument(
        "--confirm-data-terms",
        action="store_true",
        help="Confirm you reviewed and are authorized to use a dataset with unverified terms.",
    )
    prepare.set_defaults(handler=_command_prepare)

    run = commands.add_parser("run", help="Run one model/dataset evaluation.")
    run.add_argument("--model", choices=tuple(sorted(MODELS)), required=True)
    run.add_argument("--dataset", choices=tuple(sorted(DATASETS)), required=True)
    run.add_argument("--split", help="Assert the registry's pinned dataset split.")
    run.add_argument("--language", default="en")
    run.add_argument("--protocol", choices=("p0", "p1", "p2"), default="p0")
    run.add_argument(
        "--retrieval-variant",
        choices=RETRIEVAL_VARIANTS,
        help="XM3600 caption selection; defaults to all_captions for backwards compatibility.",
    )
    run.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    run.add_argument("--device", default="cuda")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--embedding-dimension", type=int)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--output", type=Path, default=RESULTS_ROOT)
    run_reuse = run.add_mutually_exclusive_group()
    run_reuse.add_argument("--resume", action="store_true")
    run_reuse.add_argument("--force", action="store_true")
    run.add_argument("--allow-cpu-fallback", action="store_true")
    run.add_argument(
        "--strict-reproducibility",
        action="store_true",
        help="Require a clean frozen source revision and ignored staging output.",
    )
    run.add_argument(
        "--expected-source-commit",
        help="Full 40-character Git SHA required by --strict-reproducibility.",
    )
    run.add_argument("--uv-executable", type=Path)
    run.add_argument(
        "--confirm-data-terms",
        action="store_true",
        help="Confirm you reviewed and are authorized to use a dataset with unverified terms.",
    )
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--yes",
        action="store_true",
        help="Authorize any required network downloads after reviewing the plan.",
    )
    run.set_defaults(handler=_command_run)

    suite = commands.add_parser("suite", help="Run a predefined benchmark suite.")
    suite.add_argument("--name", choices=tuple(sorted(SUITES)), required=True)
    suite.add_argument("--models", nargs="+", choices=tuple(sorted(MODELS)))
    suite.add_argument("--datasets", nargs="+", choices=tuple(sorted(DATASETS)))
    suite.add_argument("--languages", nargs="+")
    suite.add_argument("--protocol", choices=("p0", "p1", "p2"))
    suite.add_argument(
        "--retrieval-variant",
        choices=RETRIEVAL_VARIANTS,
        help="XM3600 caption selection; defaults to all_captions for backwards compatibility.",
    )
    suite.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    suite.add_argument("--device", default="cuda")
    suite.add_argument("--batch-size", type=int, default=16)
    suite.add_argument("--embedding-dimension", type=int)
    suite.add_argument("--seed", type=int, default=0)
    suite.add_argument("--output", type=Path, default=RESULTS_ROOT)
    suite_reuse = suite.add_mutually_exclusive_group()
    suite_reuse.add_argument("--resume", action="store_true")
    suite_reuse.add_argument("--force", action="store_true")
    suite.add_argument("--allow-cpu-fallback", action="store_true")
    suite.add_argument(
        "--strict-reproducibility",
        action="store_true",
        help="Require a clean frozen source revision and ignored staging output.",
    )
    suite.add_argument(
        "--expected-source-commit",
        help="Full 40-character Git SHA required by --strict-reproducibility.",
    )
    suite.add_argument("--uv-executable", type=Path)
    suite.add_argument(
        "--confirm-data-terms",
        action="store_true",
        help="Confirm review and authorization for datasets with unverified terms.",
    )
    suite.add_argument("--dry-run", action="store_true")
    suite.add_argument(
        "--yes",
        action="store_true",
        help="Authorize all displayed suite downloads and evaluations.",
    )
    suite.set_defaults(handler=_command_suite)

    report = commands.add_parser("report", help="Regenerate summaries and plots from raw JSON.")
    report.add_argument("--input", type=Path, default=RESULTS_ROOT / "raw")
    report.add_argument("--output", type=Path, default=RESULTS_ROOT)
    report.add_argument(
        "--publishable",
        action="store_true",
        help="Exclude superseded results and reject dirty or mismatched active records.",
    )
    report.add_argument("--lifecycle", type=Path)
    report.add_argument("--expected-source-commit")
    report.add_argument(
        "--baseline-input",
        type=Path,
        help="Raw historical results for a published EmbeddingGemma 768D comparison.",
    )
    report.add_argument(
        "--baseline-lifecycle",
        type=Path,
        help="Lifecycle manifest matching --baseline-input.",
    )
    report.add_argument(
        "--comparison-input",
        type=Path,
        action="append",
        default=[],
        help="Eligible historical runs for matched model comparisons; repeat with lifecycle.",
    )
    report.add_argument(
        "--comparison-lifecycle",
        type=Path,
        action="append",
        default=[],
        help="Lifecycle manifest matching one --comparison-input; repeat in the same order.",
    )
    report.set_defaults(handler=_command_report)

    lifecycle = commands.add_parser(
        "lifecycle",
        help="Classify raw measurements and attempts for publication.",
    )
    lifecycle.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Raw result file or directory; repeat to combine sources.",
    )
    lifecycle.add_argument(
        "--frozen-source-commit",
        required=True,
        help="Full source commit SHA used by clean active measurements.",
    )
    lifecycle.add_argument(
        "--attempt-manifest",
        type=Path,
        action="append",
        help="Ignored run manifest containing failed, blocked, skipped, or incomplete attempts.",
    )
    lifecycle.add_argument(
        "--output",
        type=Path,
        default=RESULTS_ROOT / "validation" / "result-lifecycle.json",
    )
    lifecycle.set_defaults(handler=_command_lifecycle)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (BenchmarkError, OSError, ValueError) as error:
        print(f"vlbench: error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
