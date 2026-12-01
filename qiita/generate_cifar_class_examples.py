from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from vision_language_benchmarks.datasets.prepare import load_cifar_dataset

OUTPUT_DIR = Path(__file__).resolve().parent / "assets"
CLASS_LABELS = ("airplane", "automobile", "bird")


def generate_examples() -> tuple[Path, Path]:
    dataset = load_cifar_dataset("cifar10")
    examples = []
    for label in CLASS_LABELS:
        class_index = dataset.classes.index(label)
        image_index = dataset.targets.index(class_index)
        image, target = dataset[image_index]
        if dataset.classes[target] != label:
            raise ValueError(f"Unexpected label at CIFAR-10 test index {image_index}.")
        examples.append((label, image_index, image))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(examples), figsize=(7, 2.8))
    figure.patch.set_facecolor("white")

    for axis, (label, image_index, image) in zip(axes, examples, strict=True):
        axis.imshow(image, interpolation="bicubic")
        axis.set_title(
            f"{label}\nCIFAR-10 test index {image_index}",
            fontsize=11,
            fontweight="bold",
            color="#26384f",
        )
        axis.set_axis_off()

    figure.suptitle("Three real images from the CIFAR-10 test split", fontsize=13, y=0.98)
    figure.subplots_adjust(left=0.04, right=0.96, bottom=0.04, top=0.78, wspace=0.16)

    png_path = OUTPUT_DIR / "cifar-class-label-examples.png"
    svg_path = OUTPUT_DIR / "cifar-class-label-examples.svg"
    figure.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return png_path, svg_path


if __name__ == "__main__":
    png, svg = generate_examples()
    print(f"Generated {png}")
    print(f"Generated {svg}")
