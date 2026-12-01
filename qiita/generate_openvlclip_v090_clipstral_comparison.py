from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPARISON_CSV = (
    ROOT
    / "results"
    / "openvlclip-v0.9.0-clipstral"
    / "model-comparison.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "assets"
MODEL_ORDER = ("openvlclip_clipstral", "embeddinggemma2")
MODEL_LABELS = {
    "openvlclip_clipstral": "Clipstral (1024D)",
    "embeddinggemma2": "EmbeddingGemma 2 (768D)",
}
MODEL_COLORS = {
    "openvlclip_clipstral": "#4e79a7",
    "embeddinggemma2": "#f28e2b",
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Matched comparison CSV was not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _select_pair(
    rows: list[dict[str, str]],
    description: str,
    **criteria: str,
) -> dict[str, dict[str, str]]:
    matches = [
        row
        for row in rows
        if row.get("model_key") in MODEL_ORDER
        and all(row.get(field) == value for field, value in criteria.items())
    ]
    by_model = {row["model_key"]: row for row in matches}
    if len(matches) != len(MODEL_ORDER) or set(by_model) != set(MODEL_ORDER):
        raise ValueError(
            f"Expected one Clipstral and one Gemma row for {description}; "
            f"found {len(matches)}."
        )
    if len({row["dataset_checksum"] for row in matches}) != 1:
        raise ValueError(f"Dataset checksums differ in {description}.")
    return by_model


def _fraction(row: dict[str, str], field: str) -> float:
    value = float(row[field])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"Invalid fraction in {field}: {row[field]}")
    return value


def _validate_rows(rows: list[dict[str, str]]) -> None:
    for dataset in ("cifar10", "cifar100"):
        for protocol in ("p0", "p1"):
            matches = _select_pair(
                rows,
                f"{dataset} {protocol}",
                dataset_key=dataset,
                task="classification",
                protocol=protocol,
                language="en",
                precision="fp32",
                split="test",
            )
            for model_key, row in matches.items():
                expected_dimension = "1024" if model_key == "openvlclip_clipstral" else "768"
                if row["embedding_dimension"] != expected_dimension:
                    raise ValueError(
                        f"Unexpected embedding dimension for {model_key}: "
                        f"{row['embedding_dimension']}"
                    )
                if row["image_count"] != "10000":
                    raise ValueError(f"Unexpected CIFAR image count for {model_key}.")
                if row["acc1_total_count"] != "10000" or row["acc5_total_count"] != "10000":
                    raise ValueError(f"Unexpected CIFAR metric counts for {model_key}.")
                _fraction(row, "acc1_fraction")
                _fraction(row, "acc5_fraction")

    for language in ("en", "ja"):
        matches = _select_pair(
            rows,
            f"XM3600 {language}",
            dataset_key="crossmodal3600",
            task="retrieval",
            protocol="p2",
            language=language,
            retrieval_variant="official_first_caption",
            precision="fp32",
            split="all 3,600 images",
        )
        for model_key, row in matches.items():
            if row["image_count"] != "3600" or row["text_count"] != "3600":
                raise ValueError(f"Unexpected XM3600 candidate count for {model_key}.")
            for field in (
                "image_retrieval_recall@1_fraction",
                "text_retrieval_recall@1_fraction",
            ):
                if row[f"{field.removesuffix('_fraction')}_queries"] != "3600":
                    raise ValueError(f"Unexpected query count in {field} for {model_key}.")
                _fraction(row, field)


def _style_axis(axis: plt.Axes) -> None:
    axis.set_xlim(0, 100)
    axis.set_xticks(range(0, 101, 20))
    axis.grid(axis="x", linestyle=":", alpha=0.55)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _save_classification_graph(
    rows: list[dict[str, str]],
    output_dir: Path,
) -> tuple[Path, Path]:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    positions = list(range(len(MODEL_ORDER)))
    for row_index, protocol in enumerate(("p0", "p1")):
        for column_index, dataset in enumerate(("cifar10", "cifar100")):
            axis = axes[row_index, column_index]
            matches = _select_pair(
                rows,
                f"{dataset} {protocol} classification graph",
                dataset_key=dataset,
                task="classification",
                protocol=protocol,
                language="en",
                precision="fp32",
                split="test",
            )
            values = [_fraction(matches[key], "acc1_fraction") * 100 for key in MODEL_ORDER]
            bars = axis.barh(
                positions,
                values,
                color=[MODEL_COLORS[key] for key in MODEL_ORDER],
                height=0.62,
                edgecolor="white",
                linewidth=0.8,
            )
            for bar, value in zip(bars, values, strict=True):
                axis.text(
                    min(value + 0.8, 97),
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}%",
                    va="center",
                    ha="left",
                    fontsize=9,
                )
            axis.set_title(f"{dataset.upper()} · {protocol.upper()} · Top-1")
            axis.set_xlabel("Accuracy (%)")
            axis.set_yticks(positions)
            _style_axis(axis)

    for row_index in range(2):
        axes[row_index, 0].set_yticklabels([MODEL_LABELS[key] for key in MODEL_ORDER])
        axes[row_index, 1].tick_params(axis="y", left=False, labelleft=False)
    axes[0, 0].invert_yaxis()
    figure.suptitle("Clipstral and EmbeddingGemma 2 · CIFAR test split", y=0.98)
    figure.text(
        0.5,
        0.015,
        "P0 uses the common 18-template protocol; P1 uses each model's "
        "classification input policy.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    figure.subplots_adjust(left=0.28, right=0.98, bottom=0.12, top=0.9, hspace=0.28)

    png_path = output_dir / "openvlclip-v090-clipstral-gemma-cifar-top1.png"
    svg_path = output_dir / "openvlclip-v090-clipstral-gemma-cifar-top1.svg"
    figure.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return png_path, svg_path


def _save_retrieval_graph(
    rows: list[dict[str, str]],
    output_dir: Path,
) -> tuple[Path, Path]:
    directions = (
        ("image_retrieval_recall@1_fraction", "Text → Image"),
        ("text_retrieval_recall@1_fraction", "Image → Text"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    positions = list(range(len(MODEL_ORDER)))
    for row_index, language in enumerate(("en", "ja")):
        matches = _select_pair(
            rows,
            f"XM3600 {language} retrieval graph",
            dataset_key="crossmodal3600",
            task="retrieval",
            protocol="p2",
            language=language,
            retrieval_variant="official_first_caption",
            precision="fp32",
            split="all 3,600 images",
        )
        for column_index, (field, direction) in enumerate(directions):
            axis = axes[row_index, column_index]
            values = [_fraction(matches[key], field) * 100 for key in MODEL_ORDER]
            bars = axis.barh(
                positions,
                values,
                color=[MODEL_COLORS[key] for key in MODEL_ORDER],
                height=0.62,
                edgecolor="white",
                linewidth=0.8,
            )
            for bar, value in zip(bars, values, strict=True):
                axis.text(
                    min(value + 0.8, 97),
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}%",
                    va="center",
                    ha="left",
                    fontsize=9,
                )
            axis.set_title(f"XM3600 {language.upper()} · {direction} · Recall@1")
            axis.set_xlabel("Recall@1 (%)")
            axis.set_yticks(positions)
            _style_axis(axis)

    for row_index in range(2):
        axes[row_index, 0].set_yticklabels([MODEL_LABELS[key] for key in MODEL_ORDER])
        axes[row_index, 1].tick_params(axis="y", left=False, labelleft=False)
    axes[0, 0].invert_yaxis()
    figure.suptitle("Clipstral and EmbeddingGemma 2 · XM3600 P2", y=0.98)
    figure.text(
        0.5,
        0.015,
        "All 3,600 images and official_first_caption candidates; Japanese results are exploratory.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    figure.subplots_adjust(left=0.28, right=0.98, bottom=0.12, top=0.9, hspace=0.28)

    png_path = output_dir / "openvlclip-v090-clipstral-gemma-xm3600-recall1.png"
    svg_path = output_dir / "openvlclip-v090-clipstral-gemma-xm3600-recall1.svg"
    figure.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return png_path, svg_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate matched Clipstral and EmbeddingGemma comparison graphs."
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_COMPARISON_CSV,
        help="Path to the validated model-comparison.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated PNG and SVG charts.",
    )
    args = parser.parse_args()
    rows = _read_rows(args.comparison_csv)
    _validate_rows(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for path in (
        *_save_classification_graph(rows, args.output_dir),
        *_save_retrieval_graph(rows, args.output_dir),
    ):
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
