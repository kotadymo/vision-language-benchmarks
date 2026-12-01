# Vision-Language Benchmark Report

This report is regenerated from schema-validated raw JSON. Only completed runs contribute numeric metrics; failed, skipped, and blocked runs are listed separately. No values are estimated or fabricated.

## Conditions

- Validated result files: 32
- Completed measurements: 32
- Skipped runs: 0
- Failed runs: 0
- Blocked runs: 0
- Source commit(s): 5e92afaf33f0eedf604a96744f5351cc1f5a7836
- Runtime profile(s): NVIDIA GeForce RTX 4070 Ti SUPER (17170956288 bytes, driver 610.88, PyTorch 2.14.1+cu130, CUDA 13.0, fp32)
- Protocols and precisions are kept in separate tables and chart files.
- Accuracy and recall values in JSON are fractions; report tables display percentages.
- Checkpoint sizes are pinned weight-file sizes; tokenizer and configuration files may add to the download. Peak memory is reported as allocated / reserved GiB.
- Each completed table row links to its schema-validated raw result JSON.

## Measurement lifecycle

- Frozen benchmark source commit: `5e92afaf33f0eedf604a96744f5351cc1f5a7836`
- Active validated measurements: 32
- Retained historical measurements: 0
- Superseded measurements excluded from primary results: 0
- Failed attempts: 2
- Incomplete attempts: 0
- Invalid measurements: 0
- Blocked runs: 0
- Skipped runs: 0
- Per-run lifecycle assignments are recorded in [result-lifecycle.json](validation/result-lifecycle.json).

## English zero-shot classification

No completed measured runs are available.

## Japanese/English official-compatible XM3600 retrieval (`official_first_caption`)

No completed measured runs are available.

## Japanese zero-shot classification

No completed measured runs are available.

## XM3600 all-caption retrieval (`all_captions`)

No completed measured runs are available.

## Matched English/Japanese retrieval

No unique, condition-matched English/Japanese result pairs are available.

## ViDoRe v3 English document retrieval

nDCG@10 is macro-averaged over English queries using graded qrels. Every comparison uses the same pinned corpus, query order, and candidate pages; the retrieval direction is text query → page image.

### ViDoRe v3 — Computer Science · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 1,360 | 215 | 73.64% | 5.6 | 279.4 | 2858.75 | 7.42 / 8.97 | 8 × 32 | [8309d9051c768b3f](raw/8309d9051c768b3f.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 1,360 | 215 | 61.58% | 5.6 | 388.7 | 2851.04 | 7.25 / 8.43 | — | [02be13732c05e58e](raw/02be13732c05e58e.json) |
| EmbeddingGemma 2 | 768D dense cosine | 1,360 | 215 | 62.82% | 10.1 | 152.9 | 1575.80 | 4.98 / 5.82 | — | [efb18aaada154563](raw/efb18aaada154563.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 1,360 | 215 | 51.91% | 24.8 | 325.7 | 644.23 | 5.49 / 5.79 | — | [d318c8b0f6d51e8e](raw/d318c8b0f6d51e8e.json) |

### ViDoRe v3 — Energy · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 2,225 | 308 | 61.09% | 5.0 | 356.5 | 3184.91 | 7.81 / 9.42 | 8 × 32 | [80909662625e16e7](raw/80909662625e16e7.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 2,225 | 308 | 50.63% | 5.0 | 374.3 | 3173.71 | 8.00 / 9.41 | — | [5a87704112cba4a3](raw/5a87704112cba4a3.json) |
| EmbeddingGemma 2 | 768D dense cosine | 2,225 | 308 | 41.40% | 10.0 | 152.5 | 1583.01 | 4.98 / 7.01 | — | [61bcd24745ed094c](raw/61bcd24745ed094c.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 2,225 | 308 | 34.25% | 27.1 | 320.1 | 586.89 | 5.42 / 5.70 | — | [900f03cfd9220d9f](raw/900f03cfd9220d9f.json) |

### ViDoRe v3 — Finance (English) · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 2,942 | 309 | 62.18% | 5.6 | 355.9 | 2861.90 | 7.75 / 8.97 | 8 × 32 | [5cd9aa4300609454](raw/5cd9aa4300609454.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 2,942 | 309 | 50.86% | 5.6 | 405.9 | 2851.07 | 7.92 / 9.50 | — | [6ab20e0f15af3cb8](raw/6ab20e0f15af3cb8.json) |
| EmbeddingGemma 2 | 768D dense cosine | 2,942 | 309 | 47.66% | 10.1 | 151.0 | 1581.45 | 4.98 / 5.82 | — | [8682e8c3ab9d5135](raw/8682e8c3ab9d5135.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 2,942 | 309 | 33.93% | 24.8 | 314.3 | 643.44 | 5.49 / 5.80 | — | [09f0c240e8ed43f2](raw/09f0c240e8ed43f2.json) |

### ViDoRe v3 — Finance (French documents, English queries) · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 2,384 | 320 | 41.86% | 4.8 | 324.0 | 3191.86 | 8.23 / 10.17 | 8 × 32 | [75f86f9b8899c90a](raw/75f86f9b8899c90a.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 2,384 | 320 | 31.57% | 4.8 | 404.9 | 3187.96 | 8.39 / 10.16 | — | [f79beb5d9e53334b](raw/f79beb5d9e53334b.json) |
| EmbeddingGemma 2 | 768D dense cosine | 2,384 | 320 | 24.79% | 10.1 | 165.8 | 1583.49 | 4.98 / 5.82 | — | [dea9b6f7569c5d4d](raw/dea9b6f7569c5d4d.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 2,384 | 320 | 11.72% | 26.6 | 291.6 | 586.88 | 5.49 / 6.31 | — | [0b725bd1d942317f](raw/0b725bd1d942317f.json) |

### ViDoRe v3 — Human Resources · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 1,110 | 318 | 63.27% | 5.0 | 340.1 | 3182.11 | 7.19 / 8.80 | 8 × 32 | [60a9df6bc5f5ddb5](raw/60a9df6bc5f5ddb5.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 1,110 | 318 | 51.66% | 5.0 | 403.8 | 3154.97 | 7.01 / 8.22 | — | [574a1522c8501a06](raw/574a1522c8501a06.json) |
| EmbeddingGemma 2 | 768D dense cosine | 1,110 | 318 | 45.97% | 10.0 | 160.6 | 1580.02 | 4.98 / 5.82 | — | [acc92fc24b8fcab2](raw/acc92fc24b8fcab2.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 1,110 | 318 | 34.69% | 26.9 | 309.2 | 587.18 | 5.42 / 5.70 | — | [25056f43fb81934a](raw/25056f43fb81934a.json) |

### ViDoRe v3 — Industrial · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 5,244 | 283 | 53.11% | 5.1 | 343.4 | 2872.17 | 8.91 / 10.15 | 8 × 32 | [40e485cefdd0af1a](raw/40e485cefdd0af1a.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 5,244 | 283 | 34.85% | 5.1 | 405.7 | 2864.89 | 8.63 / 10.04 | — | [0b8123944c6a3da7](raw/0b8123944c6a3da7.json) |
| EmbeddingGemma 2 | 768D dense cosine | 5,244 | 283 | 39.68% | 10.1 | 156.4 | 1579.49 | 4.98 / 5.83 | — | [2fa1ea8aea5e8803](raw/2fa1ea8aea5e8803.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 5,244 | 283 | 24.03% | 25.2 | 321.1 | 644.64 | 5.49 / 6.69 | — | [29a56d1595aa519e](raw/29a56d1595aa519e.json) |

### ViDoRe v3 — Pharmaceuticals · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 2,313 | 364 | 65.44% | 4.5 | 326.0 | 3376.91 | 7.38 / 8.60 | 8 × 32 | [b558ad2052413465](raw/b558ad2052413465.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 2,313 | 364 | 55.90% | 4.5 | 390.5 | 3373.66 | 7.42 / 8.58 | — | [afececaff7147df8](raw/afececaff7147df8.json) |
| EmbeddingGemma 2 | 768D dense cosine | 2,313 | 364 | 55.26% | 10.0 | 162.2 | 1574.53 | 4.98 / 5.87 | — | [430f37845670d03f](raw/430f37845670d03f.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 2,313 | 364 | 49.83% | 30.4 | 326.2 | 536.59 | 5.42 / 6.03 | — | [5d07867629f1ac17](raw/5d07867629f1ac17.json) |

### ViDoRe v3 — Physics · P2 · FP32 · seed 0

| Model | Representation | Pages | Queries | nDCG@10 | Pages/s | Queries/s | Inference median (ms) | Peak allocated / reserved (GiB) | MaxSim scoring batch | Raw result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (MaxSim) | 128D token MaxSim | 1,674 | 302 | 43.46% | 4.9 | 355.7 | 3267.78 | 8.04 / 9.27 | 8 × 32 | [da9b5012ac718c53](raw/da9b5012ac718c53.json) |
| IBM Granite Embedding Vision R2 (dense) | 768D dense cosine | 1,674 | 302 | 36.25% | 4.9 | 412.5 | 3264.69 | 8.22 / 9.85 | — | [65c4937b9245bc1f](raw/65c4937b9245bc1f.json) |
| EmbeddingGemma 2 | 768D dense cosine | 1,674 | 302 | 39.71% | 10.1 | 156.7 | 1583.73 | 4.98 / 5.86 | — | [7e71280c75a49c3b](raw/7e71280c75a49c3b.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | 1,024D dense cosine | 1,674 | 302 | 30.14% | 36.7 | 336.4 | 434.49 | 5.24 / 5.47 | — | [4af3e5f63ac3e61d](raw/4af3e5f63ac3e61d.json) |

## Model throughput and VRAM

Throughput is computed from model inference only; model downloads, initialization, dataset preparation, and report generation are excluded.

| Model | Dataset | Task | Language | Protocol | Retrieval variant | Precision | Images/s | Texts/s | Median (ms) | Peak allocated / reserved (GiB) | Raw result |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---|
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Computer Science | retrieval | en | p2 | — | fp32 | 5.6 | 388.7 | 2851.04 | 7.25 / 8.43 | [02be13732c05e58e](raw/02be13732c05e58e.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Computer Science | retrieval | en | p2 | — | fp32 | 5.6 | 279.4 | 2858.75 | 7.42 / 8.97 | [8309d9051c768b3f](raw/8309d9051c768b3f.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Computer Science | retrieval | en | p2 | — | fp32 | 24.8 | 325.7 | 644.23 | 5.49 / 5.79 | [d318c8b0f6d51e8e](raw/d318c8b0f6d51e8e.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Computer Science | retrieval | en | p2 | — | fp32 | 10.1 | 152.9 | 1575.80 | 4.98 / 5.82 | [efb18aaada154563](raw/efb18aaada154563.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Energy | retrieval | en | p2 | — | fp32 | 5.0 | 374.3 | 3173.71 | 8.00 / 9.41 | [5a87704112cba4a3](raw/5a87704112cba4a3.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Energy | retrieval | en | p2 | — | fp32 | 10.0 | 152.5 | 1583.01 | 4.98 / 7.01 | [61bcd24745ed094c](raw/61bcd24745ed094c.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Energy | retrieval | en | p2 | — | fp32 | 5.0 | 356.5 | 3184.91 | 7.81 / 9.42 | [80909662625e16e7](raw/80909662625e16e7.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Energy | retrieval | en | p2 | — | fp32 | 27.1 | 320.1 | 586.89 | 5.42 / 5.70 | [900f03cfd9220d9f](raw/900f03cfd9220d9f.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Finance (English) | retrieval | en | p2 | — | fp32 | 24.8 | 314.3 | 643.44 | 5.49 / 5.80 | [09f0c240e8ed43f2](raw/09f0c240e8ed43f2.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Finance (English) | retrieval | en | p2 | — | fp32 | 5.6 | 355.9 | 2861.90 | 7.75 / 8.97 | [5cd9aa4300609454](raw/5cd9aa4300609454.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Finance (English) | retrieval | en | p2 | — | fp32 | 5.6 | 405.9 | 2851.07 | 7.92 / 9.50 | [6ab20e0f15af3cb8](raw/6ab20e0f15af3cb8.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Finance (English) | retrieval | en | p2 | — | fp32 | 10.1 | 151.0 | 1581.45 | 4.98 / 5.82 | [8682e8c3ab9d5135](raw/8682e8c3ab9d5135.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Finance (French documents, English queries) | retrieval | en | p2 | — | fp32 | 26.6 | 291.6 | 586.88 | 5.49 / 6.31 | [0b725bd1d942317f](raw/0b725bd1d942317f.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Finance (French documents, English queries) | retrieval | en | p2 | — | fp32 | 4.8 | 324.0 | 3191.86 | 8.23 / 10.17 | [75f86f9b8899c90a](raw/75f86f9b8899c90a.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Finance (French documents, English queries) | retrieval | en | p2 | — | fp32 | 10.1 | 165.8 | 1583.49 | 4.98 / 5.82 | [dea9b6f7569c5d4d](raw/dea9b6f7569c5d4d.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Finance (French documents, English queries) | retrieval | en | p2 | — | fp32 | 4.8 | 404.9 | 3187.96 | 8.39 / 10.16 | [f79beb5d9e53334b](raw/f79beb5d9e53334b.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Human Resources | retrieval | en | p2 | — | fp32 | 26.9 | 309.2 | 587.18 | 5.42 / 5.70 | [25056f43fb81934a](raw/25056f43fb81934a.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Human Resources | retrieval | en | p2 | — | fp32 | 5.0 | 403.8 | 3154.97 | 7.01 / 8.22 | [574a1522c8501a06](raw/574a1522c8501a06.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Human Resources | retrieval | en | p2 | — | fp32 | 5.0 | 340.1 | 3182.11 | 7.19 / 8.80 | [60a9df6bc5f5ddb5](raw/60a9df6bc5f5ddb5.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Human Resources | retrieval | en | p2 | — | fp32 | 10.0 | 160.6 | 1580.02 | 4.98 / 5.82 | [acc92fc24b8fcab2](raw/acc92fc24b8fcab2.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Industrial | retrieval | en | p2 | — | fp32 | 5.1 | 405.7 | 2864.89 | 8.63 / 10.04 | [0b8123944c6a3da7](raw/0b8123944c6a3da7.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Industrial | retrieval | en | p2 | — | fp32 | 25.2 | 321.1 | 644.64 | 5.49 / 6.69 | [29a56d1595aa519e](raw/29a56d1595aa519e.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Industrial | retrieval | en | p2 | — | fp32 | 10.1 | 156.4 | 1579.49 | 4.98 / 5.83 | [2fa1ea8aea5e8803](raw/2fa1ea8aea5e8803.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Industrial | retrieval | en | p2 | — | fp32 | 5.1 | 343.4 | 2872.17 | 8.91 / 10.15 | [40e485cefdd0af1a](raw/40e485cefdd0af1a.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Pharmaceuticals | retrieval | en | p2 | — | fp32 | 10.0 | 162.2 | 1574.53 | 4.98 / 5.87 | [430f37845670d03f](raw/430f37845670d03f.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Pharmaceuticals | retrieval | en | p2 | — | fp32 | 30.4 | 326.2 | 536.59 | 5.42 / 6.03 | [5d07867629f1ac17](raw/5d07867629f1ac17.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Pharmaceuticals | retrieval | en | p2 | — | fp32 | 4.5 | 390.5 | 3373.66 | 7.42 / 8.58 | [afececaff7147df8](raw/afececaff7147df8.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Pharmaceuticals | retrieval | en | p2 | — | fp32 | 4.5 | 326.0 | 3376.91 | 7.38 / 8.60 | [b558ad2052413465](raw/b558ad2052413465.json) |
| OpenVLCLIP Mistral Multimodal Embed 1B (Clipstral) | ViDoRe v3 — Physics | retrieval | en | p2 | — | fp32 | 36.7 | 336.4 | 434.49 | 5.24 / 5.47 | [4af3e5f63ac3e61d](raw/4af3e5f63ac3e61d.json) |
| IBM Granite Embedding Vision R2 (dense) | ViDoRe v3 — Physics | retrieval | en | p2 | — | fp32 | 4.9 | 412.5 | 3264.69 | 8.22 / 9.85 | [65c4937b9245bc1f](raw/65c4937b9245bc1f.json) |
| EmbeddingGemma 2 | ViDoRe v3 — Physics | retrieval | en | p2 | — | fp32 | 10.1 | 156.7 | 1583.73 | 4.98 / 5.86 | [7e71280c75a49c3b](raw/7e71280c75a49c3b.json) |
| IBM Granite Embedding Vision R2 (MaxSim) | ViDoRe v3 — Physics | retrieval | en | p2 | — | fp32 | 4.9 | 355.7 | 3267.78 | 8.04 / 9.27 | [da9b5012ac718c53](raw/da9b5012ac718c53.json) |

## Non-successful runs

No unsuccessful-run JSON records are included in the published raw set. See the machine-readable run status for blocked evaluations and access constraints.

## Validation and reproducibility

Each raw result is schema-validated before aggregation. Per-run JSON records retain status-appropriate provenance. Checkpoint fingerprints, dataset checksums, candidate IDs, and metrics are available only when a run reaches those stages; runs blocked earlier intentionally leave them unset.
- Validation artifacts: [result-lifecycle.json](validation/result-lifecycle.json).

## Known limitations

- Official numerical parity applies only to the exact combinations documented in the available validation records. It does not establish parity for other models, languages, datasets, precisions, or retrieval variants.
- Training-data contamination cannot be ruled out unless a model's pretraining corpus is independently verified.
- Dataset-specific access and attribution requirements remain in force; model use remains subject to applicable component terms. See [model-and-dataset-licenses.md](../../docs/model-and-dataset-licenses.md). DINO.txt use in this local benchmark is covered by the specific determination linked above; this is not a commercial-deployment or dataset-rights grant.
- Missing metrics remain missing. Unsupported languages and unavailable datasets are not represented as zero scores.

## Reproduction

### Execute benchmark inference

The following `vlbench run` commands execute model inference and create new raw runs. They do not regenerate this report. Use the recorded clean source revision and review dataset terms before execution.

This report includes models with different optional dependency extras. Reproduce each measurement in its own locked environment using the exact `run_configuration` in its raw JSON.

### Regenerate this report only (no inference)

This command reads existing raw JSON and regenerates summaries, plots, and validation outputs; it does not load model weights or run inference.

```powershell
uv run --locked vlbench report --input results/granite-vision-r2-vidore-v3/raw --output results/granite-vision-r2-vidore-v3 --publishable --lifecycle results/granite-vision-r2-vidore-v3/validation/result-lifecycle.json --expected-source-commit 5e92afaf33f0eedf604a96744f5351cc1f5a7836
```

Use the exact model revision, dataset checksum, split, protocol, language, precision, batch size, seed, source commit, and lockfile hash recorded in each raw result when reproducing a measurement.

## Figures

- Vidore V3 Ndcg At 10 P2 Fp32 Seed 0: [PNG](plots/vidore_v3_ndcg_at_10_p2_fp32_seed_0.png) · [SVG](plots/vidore_v3_ndcg_at_10_p2_fp32_seed_0.svg)
