# Vision-Language Benchmark Report

This report is regenerated from schema-validated raw JSON. Only completed runs contribute numeric metrics; failed, skipped, and blocked runs are listed separately. No values are estimated or fabricated.

## Conditions

- Validated result files: 6
- Completed measurements: 6
- Skipped runs: 0
- Failed runs: 0
- Blocked runs: 0
- Source commit(s): 94ab53e70fc77ef426f83c9634215232583d9eac
- Runtime profile(s): NVIDIA GeForce RTX 4070 Ti SUPER (17170956288 bytes, driver 610.88, PyTorch 2.14.1+cu130, CUDA 13.0, fp32)
- Protocols and precisions are kept in separate tables and chart files.
- Accuracy and recall values in JSON are fractions; report tables display percentages.
- Checkpoint sizes are pinned weight-file sizes; tokenizer and configuration files may add to the download. Peak memory is reported as allocated / reserved GiB.
- Each completed table row links to its schema-validated raw result JSON.

## Measurement lifecycle

- Frozen benchmark source commit: `94ab53e70fc77ef426f83c9634215232583d9eac`
- Active validated measurements: 6
- Retained historical measurements: 0
- Superseded measurements excluded from primary results: 0
- Failed attempts: 0
- Incomplete attempts: 0
- Invalid measurements: 0
- Blocked runs: 0
- Skipped runs: 0
- Per-run lifecycle assignments are recorded in [result-lifecycle.json](validation/result-lifecycle.json).

## English zero-shot classification

### P0 · FP32

| Model | Embedding dim | Parameters | Checkpoint | Dataset | Split | Images | Classes | Requested / image / text batch | Top-1 (correct/total) | Top-5 (correct/total) | Images/s | Median (ms) | Peak allocated / reserved (GiB) | OOM retries | Raw result |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | 1241.6 M | 2.31 GiB | CIFAR-10 | test | 10,000 | 10 | 16 / 16 / 16 | 23.12% (2,312/10,000) | 68.72% (6,872/10,000) | 19.3 | 821.32 | 5.67 / 6.05 | 0 | [067ea9135fccb588](raw/067ea9135fccb588.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | 1241.6 M | 2.31 GiB | CIFAR-100 | test | 10,000 | 100 | 16 / 16 / 16 | 5.78% (578/10,000) | 20.98% (2,098/10,000) | 19.8 | 808.97 | 5.67 / 6.05 | 0 | [882096d352e9c23a](raw/882096d352e9c23a.json) |

### P1 · FP32

| Model | Embedding dim | Parameters | Checkpoint | Dataset | Split | Images | Classes | Requested / image / text batch | Top-1 (correct/total) | Top-5 (correct/total) | Images/s | Median (ms) | Peak allocated / reserved (GiB) | OOM retries | Raw result |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | 1241.6 M | 2.31 GiB | CIFAR-10 | test | 10,000 | 10 | 16 / 16 / 16 | 18.04% (1,804/10,000) | 70.02% (7,002/10,000) | 19.7 | 809.79 | 5.67 / 6.05 | 0 | [1b44ad1443615d55](raw/1b44ad1443615d55.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | 1241.6 M | 2.31 GiB | CIFAR-100 | test | 10,000 | 100 | 16 / 16 / 16 | 5.09% (509/10,000) | 18.98% (1,898/10,000) | 19.7 | 809.37 | 5.67 / 6.05 | 0 | [376fe601cd9d72e7](raw/376fe601cd9d72e7.json) |

## Japanese/English official-compatible XM3600 retrieval (`official_first_caption`)

### EN · P2 · FP32

| Model | Embedding dim | Parameters | Checkpoint | Dataset | Split | Language | Retrieval variant | Images / captions | Requested / image / text batch | T→I R@1 (hits/queries) | T→I R@5 (hits/queries) | T→I R@10 (hits/queries) | I→T R@1 (hits/queries) | I→T R@5 (hits/queries) | I→T R@10 (hits/queries) | Images/s | Texts/s | Median (ms) | Peak allocated / reserved (GiB) | OOM retries | Raw result |
|---|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | 1241.6 M | 2.31 GiB | Crossmodal-3600 (XM3600) | all 3,600 images | en | official_first_caption | 3,600 / 3,600 | 16 / 16 / 16 | 54.28% (1,954/3,600) | 79.17% (2,850/3,600) | 86.64% (3,119/3,600) | 57.47% (2,069/3,600) | 82.28% (2,962/3,600) | 88.86% (3,199/3,600) | 22.8 | 464.0 | 325.73 | 5.19 / 5.70 | 0 | [1810d144bb5de162](raw/1810d144bb5de162.json) |

### JA · P2 · FP32

| Model | Embedding dim | Parameters | Checkpoint | Dataset | Split | Language | Retrieval variant | Images / captions | Requested / image / text batch | T→I R@1 (hits/queries) | T→I R@5 (hits/queries) | T→I R@10 (hits/queries) | I→T R@1 (hits/queries) | I→T R@5 (hits/queries) | I→T R@10 (hits/queries) | Images/s | Texts/s | Median (ms) | Peak allocated / reserved (GiB) | OOM retries | Raw result |
|---|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | 1241.6 M | 2.31 GiB | Crossmodal-3600 (XM3600) | all 3,600 images | ja | official_first_caption | 3,600 / 3,600 | 16 / 16 / 16 | 77.47% (2,789/3,600) | 93.58% (3,369/3,600) | 96.72% (3,482/3,600) | 81.97% (2,951/3,600) | 96.44% (3,472/3,600) | 98.33% (3,540/3,600) | 22.9 | 260.0 | 352.78 | 5.19 / 5.70 | 0 | [99432b3d146b8a38](raw/99432b3d146b8a38.json) |

## Japanese zero-shot classification

No completed measured runs are available.

## XM3600 all-caption retrieval (`all_captions`)

No completed measured runs are available.

## Matched English/Japanese retrieval

### Crossmodal-3600 (XM3600) · P2 · FP32 · official_first_caption

| Model | Embedding dim | Split | Images | Captions (EN / JA) | T→I R@1 (EN → JA; Δ pp) | T→I R@5 (EN → JA; Δ pp) | T→I R@10 (EN → JA; Δ pp) | I→T R@1 (EN → JA; Δ pp) | I→T R@5 (EN → JA; Δ pp) | I→T R@10 (EN → JA; Δ pp) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024 | all 3,600 images | 3,600 | 3,600 / 3,600 | 54.28% → 77.47% (+23.19 pp) | 79.17% → 93.58% (+14.42 pp) | 86.64% → 96.72% (+10.08 pp) | 57.47% → 81.97% (+24.50 pp) | 82.28% → 96.44% (+14.17 pp) | 88.86% → 98.33% (+9.47 pp) |

## Model throughput and VRAM

Throughput is computed from model inference only; model downloads, initialization, dataset preparation, and report generation are excluded.

| Model | Dataset | Task | Language | Protocol | Retrieval variant | Precision | Images/s | Texts/s | Median (ms) | Peak allocated / reserved (GiB) | Raw result |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | CIFAR-10 | classification | en | p0 | — | fp32 | 19.3 | 619.2 | 821.32 | 5.67 / 6.05 | [067ea9135fccb588](raw/067ea9135fccb588.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | CIFAR-10 | classification | en | p1 | — | fp32 | 19.7 | 514.5 | 809.79 | 5.67 / 6.05 | [1b44ad1443615d55](raw/1b44ad1443615d55.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | CIFAR-100 | classification | en | p0 | — | fp32 | 19.8 | 651.1 | 808.97 | 5.67 / 6.05 | [882096d352e9c23a](raw/882096d352e9c23a.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | CIFAR-100 | classification | en | p1 | — | fp32 | 19.7 | 629.8 | 809.37 | 5.67 / 6.05 | [376fe601cd9d72e7](raw/376fe601cd9d72e7.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | Crossmodal-3600 (XM3600) | retrieval | en | p2 | official_first_caption | fp32 | 22.8 | 464.0 | 325.73 | 5.19 / 5.70 | [1810d144bb5de162](raw/1810d144bb5de162.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | Crossmodal-3600 (XM3600) | retrieval | ja | p2 | official_first_caption | fp32 | 22.9 | 260.0 | 352.78 | 5.19 / 5.70 | [99432b3d146b8a38](raw/99432b3d146b8a38.json) |

## Matched historical model comparisons

Rows are matched to each new benchmark run by dataset checksum, split, task, protocol, language, precision, sample/candidate counts, and retrieval variant. Only lifecycle-eligible completed historical results are included. Matching protocol labels do not imply identical model-side preprocessing or instructions.
P0 keeps the common 18-template candidate-text protocol; P1 remains model-specific.
Machine-readable rows: [model-comparison.csv](model-comparison.csv); selection details: [model-comparison-audit.json](validation/model-comparison-audit.json).

### CIFAR10 · P0 · EN · FP32

| Model | Top-1 (correct/total) | Top-5 (correct/total) | Images/s | Peak allocated/reserved (GiB) | Embedding/vector bytes | FP32 image+text payload | Package | Source commit | Raw result |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 23.12% (2,312/10,000) | 68.72% (6,872/10,000) | 19.33 | 5.67 / 6.05 | 1,024D · 4,096 B/vector | 39.77 MiB | openvlclip==0.9.0 | 94ab53e70fc7 | [067ea9135fccb588](raw/067ea9135fccb588.json) |
| EmbeddingGemma 2 | 94.66% (9,466/10,000) | 99.84% (9,984/10,000) | 10.21 | 4.97 / 5.90 | 768D · 3,072 B/vector | 29.82 MiB | openclip-gemma==0.4.0 | a9909fbe1b15 | [b8214ecb970362c9](../mrl-openclip-gemma-v0.4.0/raw/b8214ecb970362c9.json) |

### CIFAR10 · P1 · EN · FP32

| Model | Top-1 (correct/total) | Top-5 (correct/total) | Images/s | Peak allocated/reserved (GiB) | Embedding/vector bytes | FP32 image+text payload | Package | Source commit | Raw result |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 18.04% (1,804/10,000) | 70.02% (7,002/10,000) | 19.72 | 5.67 / 6.05 | 1,024D · 4,096 B/vector | 39.10 MiB | openvlclip==0.9.0 | 94ab53e70fc7 | [1b44ad1443615d55](raw/1b44ad1443615d55.json) |
| EmbeddingGemma 2 | 92.58% (9,258/10,000) | 99.64% (9,964/10,000) | 10.18 | 4.97 / 5.88 | 768D · 3,072 B/vector | 29.33 MiB | openclip-gemma==0.4.0 | a9909fbe1b15 | [6950817bdd99d973](../mrl-openclip-gemma-v0.4.0/raw/6950817bdd99d973.json) |

### CIFAR100 · P0 · EN · FP32

| Model | Top-1 (correct/total) | Top-5 (correct/total) | Images/s | Peak allocated/reserved (GiB) | Embedding/vector bytes | FP32 image+text payload | Package | Source commit | Raw result |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 5.78% (578/10,000) | 20.98% (2,098/10,000) | 19.76 | 5.67 / 6.05 | 1,024D · 4,096 B/vector | 46.09 MiB | openvlclip==0.9.0 | 94ab53e70fc7 | [882096d352e9c23a](raw/882096d352e9c23a.json) |
| EmbeddingGemma 2 | 76.08% (7,608/10,000) | 92.92% (9,292/10,000) | 10.19 | 4.97 / 5.94 | 768D · 3,072 B/vector | 34.57 MiB | openclip-gemma==0.4.0 | a9909fbe1b15 | [b08c9f0fbe719961](../mrl-openclip-gemma-v0.4.0/raw/b08c9f0fbe719961.json) |

### CIFAR100 · P1 · EN · FP32

| Model | Top-1 (correct/total) | Top-5 (correct/total) | Images/s | Peak allocated/reserved (GiB) | Embedding/vector bytes | FP32 image+text payload | Package | Source commit | Raw result |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 5.09% (509/10,000) | 18.98% (1,898/10,000) | 19.74 | 5.67 / 6.05 | 1,024D · 4,096 B/vector | 39.45 MiB | openvlclip==0.9.0 | 94ab53e70fc7 | [376fe601cd9d72e7](raw/376fe601cd9d72e7.json) |
| EmbeddingGemma 2 | 62.84% (6,284/10,000) | 84.04% (8,404/10,000) | 10.25 | 4.97 / 5.90 | 768D · 3,072 B/vector | 29.59 MiB | openclip-gemma==0.4.0 | a9909fbe1b15 | [820f9a84ba7355e3](../mrl-openclip-gemma-v0.4.0/raw/820f9a84ba7355e3.json) |

### CROSSMODAL3600 · P2 · EN · FP32 · official_first_caption

| Model | T→I R@1 | T→I R@5 | T→I R@10 | I→T R@1 | I→T R@5 | I→T R@10 | Images/s | Texts/s | Peak allocated/reserved (GiB) | Embedding/vector bytes | FP32 image+text payload | Package | Source commit | Raw result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 54.28% (1,954/3,600) | 79.17% (2,850/3,600) | 86.64% (3,119/3,600) | 57.47% (2,069/3,600) | 82.28% (2,962/3,600) | 88.86% (3,199/3,600) | 22.76 | 464.00 | 5.19 / 5.70 | 1,024D · 4,096 B/vector | 28.12 MiB | openvlclip==0.9.0 | 94ab53e70fc7 | [1810d144bb5de162](raw/1810d144bb5de162.json) |
| EmbeddingGemma 2 | 58.61% (2,110/3,600) | 82.06% (2,954/3,600) | 89.19% (3,211/3,600) | 59.50% (2,142/3,600) | 85.17% (3,066/3,600) | 91.28% (3,286/3,600) | 7.52 | 208.51 | 4.29 / 6.31 | 768D · 3,072 B/vector | 21.09 MiB | openclip-gemma==0.4.0 | a9909fbe1b15 | [02b17361f1a3a0ef](../mrl-openclip-gemma-v0.4.0/raw/02b17361f1a3a0ef.json) |

### CROSSMODAL3600 · P2 · JA · FP32 · official_first_caption · exploratory

| Model | T→I R@1 | T→I R@5 | T→I R@10 | I→T R@1 | I→T R@5 | I→T R@10 | Images/s | Texts/s | Peak allocated/reserved (GiB) | Embedding/vector bytes | FP32 image+text payload | Package | Source commit | Raw result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 77.47% (2,789/3,600) | 93.58% (3,369/3,600) | 96.72% (3,482/3,600) | 81.97% (2,951/3,600) | 96.44% (3,472/3,600) | 98.33% (3,540/3,600) | 22.92 | 259.96 | 5.19 / 5.70 | 1,024D · 4,096 B/vector | 28.12 MiB | openvlclip==0.9.0 | 94ab53e70fc7 | [99432b3d146b8a38](raw/99432b3d146b8a38.json) |
| EmbeddingGemma 2 | 80.14% (2,885/3,600) | 95.03% (3,421/3,600) | 97.50% (3,510/3,600) | 79.61% (2,866/3,600) | 95.28% (3,430/3,600) | 97.61% (3,514/3,600) | 7.54 | 204.05 | 4.29 / 6.31 | 768D · 3,072 B/vector | 21.09 MiB | openclip-gemma==0.4.0 | a9909fbe1b15 | [5e1276cab5ecb4e8](../mrl-openclip-gemma-v0.4.0/raw/5e1276cab5ecb4e8.json) |

### Interpretation and comparability notes

- Each recall/accuracy percentage includes the exact hit count and query denominator.
- The payload column is derived as `(image count + text/prompt count) × embedding dimension × 4 bytes`; it is an FP32 vector payload calculation, not a measured on-disk file size, and excludes indexes/metadata.
- Equal embedding dimensions do not make model spaces interchangeable. Storage calculations describe vector payload only, not cross-model index compatibility.
- Legacy raw results that do not record an embedding dimension are left blank for storage calculations rather than inferred from the model name.
- Throughput and memory are actual recorded values. The historical campaigns used the same GPU and FP32 here, but batch sizes, software revisions, and source commits differ; consult the CSV and raw records for details.
- Japanese captions were evaluated as supplied, without translation. Japanese XM3600 retrieval is exploratory and is not evidence of Japanese semantic quality.

## Non-successful runs

No unsuccessful-run JSON records are included in the published raw set. See the machine-readable run status for blocked evaluations and access constraints.

## Validation and reproducibility

Each raw result is schema-validated before aggregation. Per-run JSON records retain status-appropriate provenance. Checkpoint fingerprints, dataset checksums, candidate IDs, and metrics are available only when a run reaches those stages; runs blocked earlier intentionally leave them unset.
- Validation artifacts: [result-lifecycle.json](validation/result-lifecycle.json), [model-comparison-audit.json](validation/model-comparison-audit.json).

## Known limitations

- Official numerical parity applies only to the exact combinations documented in the available validation records. It does not establish parity for other models, languages, datasets, precisions, or retrieval variants.
- Training-data contamination cannot be ruled out unless a model's pretraining corpus is independently verified.
- Dataset-specific access and attribution requirements remain in force; model use remains subject to applicable component terms. See [model-and-dataset-licenses.md](../../docs/model-and-dataset-licenses.md). DINO.txt use in this local benchmark is covered by the specific determination linked above; this is not a commercial-deployment or dataset-rights grant.
- Missing metrics remain missing. Unsupported languages and unavailable datasets are not represented as zero scores.

## Reproduction

### Execute benchmark inference

The following `vlbench run` commands execute model inference and create new raw runs. They do not regenerate this report. Use the recorded clean source revision and review dataset terms before execution.

```powershell
uv sync --locked --group dev --extra cuda --extra openvlclip09
uv run --locked vlbench doctor --device cuda
uv run --locked vlbench run --model openvlclip_clipstral --dataset cifar10 --split test --protocol p0 --language en --precision fp32 --device cuda --batch-size 16 --seed 0 --strict-reproducibility --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --yes --output .cache/benchmark-staging/openvlclip-v0.9.0-clipstral
uv run --locked vlbench run --model openvlclip_clipstral --dataset cifar10 --split test --protocol p1 --language en --precision fp32 --device cuda --batch-size 16 --seed 0 --strict-reproducibility --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --yes --output .cache/benchmark-staging/openvlclip-v0.9.0-clipstral
uv run --locked vlbench run --model openvlclip_clipstral --dataset cifar100 --split test --protocol p0 --language en --precision fp32 --device cuda --batch-size 16 --seed 0 --strict-reproducibility --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --yes --output .cache/benchmark-staging/openvlclip-v0.9.0-clipstral
uv run --locked vlbench run --model openvlclip_clipstral --dataset cifar100 --split test --protocol p1 --language en --precision fp32 --device cuda --batch-size 16 --seed 0 --strict-reproducibility --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --yes --output .cache/benchmark-staging/openvlclip-v0.9.0-clipstral
uv run --locked vlbench run --model openvlclip_clipstral --dataset crossmodal3600 --split 'all 3,600 images' --protocol p2 --language en --precision fp32 --device cuda --batch-size 16 --seed 0 --retrieval-variant official_first_caption --strict-reproducibility --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --yes --output .cache/benchmark-staging/openvlclip-v0.9.0-clipstral
uv run --locked vlbench run --model openvlclip_clipstral --dataset crossmodal3600 --split 'all 3,600 images' --protocol p2 --language ja --precision fp32 --device cuda --batch-size 16 --seed 0 --retrieval-variant official_first_caption --strict-reproducibility --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --yes --output .cache/benchmark-staging/openvlclip-v0.9.0-clipstral
```

### Regenerate this report only (no inference)

This command reads existing raw JSON and regenerates summaries, plots, and validation outputs; it does not load model weights or run inference.

```powershell
uv run --locked vlbench report --input results/openvlclip-v0.9.0-clipstral/raw --output results/openvlclip-v0.9.0-clipstral --publishable --lifecycle results/openvlclip-v0.9.0-clipstral/validation/result-lifecycle.json --expected-source-commit 94ab53e70fc77ef426f83c9634215232583d9eac --comparison-input results/mrl-openclip-gemma-v0.4.0/raw --comparison-lifecycle results/mrl-openclip-gemma-v0.4.0/validation/result-lifecycle.json
```

Use the exact model revision, dataset checksum, split, protocol, language, precision, batch size, seed, source commit, and lockfile hash recorded in each raw result when reproducing a measurement.

## Figures

- Classification Accuracy: [PNG](plots/classification_accuracy.png) · [SVG](plots/classification_accuracy.svg)
- Classification Accuracy P1: [PNG](plots/classification_accuracy_p1.png) · [SVG](plots/classification_accuracy_p1.svg)
- Model Comparison Classification Accuracy: [PNG](plots/model_comparison_classification_accuracy.png) · [SVG](plots/model_comparison_classification_accuracy.svg)
- Model Comparison Classification Accuracy P1: [PNG](plots/model_comparison_classification_accuracy_p1.png) · [SVG](plots/model_comparison_classification_accuracy_p1.svg)
- Model Comparison Performance Comparison: [PNG](plots/model_comparison_performance_comparison.png) · [SVG](plots/model_comparison_performance_comparison.svg)
- Model Comparison Performance Comparison P1: [PNG](plots/model_comparison_performance_comparison_p1.png) · [SVG](plots/model_comparison_performance_comparison_p1.svg)
- Model Comparison Xm3600 Official Retrieval: [PNG](plots/model_comparison_xm3600_official_retrieval.png) · [SVG](plots/model_comparison_xm3600_official_retrieval.svg)
- Performance Comparison: [PNG](plots/performance_comparison.png) · [SVG](plots/performance_comparison.svg)
- Performance Comparison P1: [PNG](plots/performance_comparison_p1.png) · [SVG](plots/performance_comparison_p1.svg)
- Xm3600 Language Comparison Official First Caption: [PNG](plots/xm3600_language_comparison_official_first_caption.png) · [SVG](plots/xm3600_language_comparison_official_first_caption.svg)
- Xm3600 Official Retrieval: [PNG](plots/xm3600_official_retrieval.png) · [SVG](plots/xm3600_official_retrieval.svg)
