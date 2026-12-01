from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from vision_language_benchmarks.datasets.vidore_v3 import VIDORE_V3_SPECS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "results" / "granite-vision-r2-vidore-v3" / "raw"
DEFAULT_LIFECYCLE_PATH = (
    ROOT
    / "results"
    / "granite-vision-r2-vidore-v3"
    / "validation"
    / "result-lifecycle.json"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "assets"
SOURCE_COMMIT = "5e92afaf33f0eedf604a96744f5351cc1f5a7836"
MODEL_ORDER = (
    "openvlclip_granite_vision_r2",
    "openvlclip_granite_vision_r2_maxsim",
    "embeddinggemma2",
    "openvlclip_clipstral",
)
MODEL_LABELS = {
    "openvlclip_granite_vision_r2": "Granite Vision R2 · dense",
    "openvlclip_granite_vision_r2_maxsim": "Granite Vision R2 · MaxSim",
    "embeddinggemma2": "EmbeddingGemma 2",
    "openvlclip_clipstral": "Mistral Multimodal Embed 1B",
}
MODEL_COLORS = {
    "openvlclip_granite_vision_r2": "#4e79a7",
    "openvlclip_granite_vision_r2_maxsim": "#59a14f",
    "embeddinggemma2": "#f28e2b",
    "openvlclip_clipstral": "#e15759",
}


def _read_results(
    raw_dir: Path,
    lifecycle_path: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw result directory was not found: {raw_dir}")
    lifecycle = json.loads(lifecycle_path.read_text(encoding="utf-8"))
    if lifecycle.get("frozen_source_commit_sha") != SOURCE_COMMIT:
        raise ValueError(f"Unexpected frozen source commit in {lifecycle_path}")
    entries = lifecycle.get("entries")
    if not isinstance(entries, list):
        raise ValueError(f"Invalid lifecycle entries in {lifecycle_path}")
    lifecycle_states = {
        entry["run_id"]: entry["state"]
        for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("run_id"), str)
        and isinstance(entry.get("state"), str)
    }
    active_run_ids = {
        run_id for run_id, state in lifecycle_states.items() if state == "active"
    }

    results: dict[tuple[str, str], dict[str, Any]] = {}
    checksums: dict[str, str] = {}
    expected = {
        (dataset_key, model_key)
        for dataset_key in VIDORE_V3_SPECS
        for model_key in MODEL_ORDER
    }

    for path in sorted(raw_dir.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        metadata = result["benchmark_metadata"]
        configuration = metadata["run_configuration"]
        run_id = metadata["run_id"]
        state = lifecycle_states.get(run_id)
        if state is None:
            raise ValueError(f"Result has no lifecycle entry: {path}")
        if state != "active":
            continue
        model_key = configuration["model_key"]
        dataset_key = configuration["dataset_key"]
        key = (dataset_key, model_key)

        if key not in expected:
            raise ValueError(f"Unexpected ViDoRe condition in {path.name}: {key}")
        if key in results:
            raise ValueError(f"Duplicate ViDoRe condition in {path.name}: {key}")
        if result.get("status") != "completed" or metadata.get("status") != "completed":
            raise ValueError(f"Non-completed result cannot be plotted: {path}")
        if metadata.get("working_tree_dirty") is not False:
            raise ValueError(f"Result was not measured from a clean source tree: {path}")
        if metadata.get("source_commit_sha") != SOURCE_COMMIT:
            raise ValueError(f"Unexpected benchmark source commit in {path}")
        if metadata.get("reproducibility_mode") != "strict":
            raise ValueError(f"Result does not use strict reproducibility: {path}")
        if (
            configuration.get("protocol") != "p2"
            or configuration.get("precision") != "fp32"
            or configuration.get("device") != "cuda"
            or configuration.get("seed") != 0
            or result.get("language") != "en"
        ):
            raise ValueError(f"Unexpected evaluation condition in {path}")

        spec = VIDORE_V3_SPECS[dataset_key]
        if (
            metadata.get("image_count") != spec.page_count
            or metadata.get("text_count") != spec.query_count
        ):
            raise ValueError(f"Unexpected page/query count in {path}")
        checksum = metadata.get("dataset_checksum")
        if not isinstance(checksum, str) or not checksum:
            raise ValueError(f"Missing dataset checksum in {path}")
        previous_checksum = checksums.setdefault(dataset_key, checksum)
        if previous_checksum != checksum:
            raise ValueError(f"Dataset checksums differ for {dataset_key}")

        score = result.get("metrics", {}).get("ndcg_at_10")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(float(score))
            or not 0.0 <= float(score) <= 1.0
        ):
            raise ValueError(f"Invalid nDCG@10 value in {path}")
        results[key] = result

    if set(results) != expected:
        missing = sorted(expected - set(results))
        raise ValueError(f"Expected all {len(expected)} runs; missing {missing}")
    result_run_ids = {
        result["benchmark_metadata"]["run_id"] for result in results.values()
    }
    if result_run_ids != active_run_ids:
        raise ValueError(
            "The lifecycle's active runs do not match the complete ViDoRe condition matrix."
        )
    return results


def _create_figure(results: dict[tuple[str, str], dict[str, Any]]) -> Figure:
    dataset_keys = list(VIDORE_V3_SPECS)
    figure, axis = plt.subplots(figsize=(15, 8))
    positions = list(range(len(dataset_keys)))
    bar_height = 0.19

    for model_index, model_key in enumerate(MODEL_ORDER):
        offsets = [
            position + (model_index - (len(MODEL_ORDER) - 1) / 2) * bar_height
            for position in positions
        ]
        values = [
            float(results[(dataset_key, model_key)]["metrics"]["ndcg_at_10"]) * 100
            for dataset_key in dataset_keys
        ]
        bars = axis.barh(
            offsets,
            values,
            height=bar_height,
            label=MODEL_LABELS[model_key],
            color=MODEL_COLORS[model_key],
        )
        axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)

    labels = [
        VIDORE_V3_SPECS[key].name.replace("ViDoRe v3 — ", "")
        for key in dataset_keys
    ]
    axis.set_yticks(positions, labels=labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 110)
    axis.set_xlabel("nDCG@10 (%)")
    axis.set_title("ViDoRe v3 · English query-to-page retrieval · P2 / FP32")
    axis.grid(axis="x", linestyle=":", alpha=0.5)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", frameon=False)
    figure.text(
        0.5,
        0.015,
        "All eight pinned English test sets · seed 0 · "
        f"benchmark source {SOURCE_COMMIT[:12]}",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    figure.subplots_adjust(left=0.35, right=0.97, bottom=0.1, top=0.92)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a validated ViDoRe v3 model-comparison chart."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--lifecycle", type=Path, default=DEFAULT_LIFECYCLE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    results = _read_results(args.raw_dir, args.lifecycle)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure = _create_figure(results)
    for suffix in ("png", "svg"):
        path = args.output_dir / f"granite-vision-r2-vidore-v3-ndcg.{suffix}"
        save_options: dict[str, Any] = {
            "dpi": 180,
            "bbox_inches": "tight",
            "facecolor": "white",
        }
        if suffix == "svg":
            save_options["metadata"] = {"Date": None}
        figure.savefig(path, **save_options)
        if suffix == "svg":
            svg_lines = path.read_text(encoding="utf-8").splitlines()
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(line.rstrip() for line in svg_lines) + "\n")
        print(f"Generated {path}")
    plt.close(figure)
    print(f"Validated {len(results)} complete, source-pinned measurements.")


if __name__ == "__main__":
    main()
