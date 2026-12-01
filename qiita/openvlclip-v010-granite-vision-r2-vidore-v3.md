<!-- Qiitaへ投稿するときは、図をアップロードし、Qiitaが発行する画像URLに置き換えてください。 -->

# Mistralの影に隠れがちなIBM Granite Embedding Vision R2をViDoRe v3で比較

## はじめに

IBM Granite Embedding Vision R2とMistral Multimodal Embed 1B（Clipstral）は同じ日に発表されました。話題がMistralに集まり、少し影が薄くなってしまった、かわいそうなモデル……ということで、OpenVLCLIP v0.10.0にGranite Vision R2を追加し、実データセットで評価しました。

この記事ではGraniteの**dense**と**MaxSim**の2方式を、EmbeddingGemma 2とClipstralとともにViDoRe v3で比較します。ViDoRe v3は、PDFなどのページ画像をテキストクエリで検索するベンチマークです。

- [OpenVLCLIP v0.10.0](https://github.com/kotadymo/openvlclip/tree/v0.10.0)
- [IBM Granite Embedding Vision R2のモデルカード](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2)
- [EmbeddingGemma 2のモデルカード](https://huggingface.co/google/embeddinggemma-2)
- [Mistral Multimodal Embedの公式発表](https://mistral.ai/news/mistral-multimodal-embed/)
- [IBM Granite Vision R2の公式紹介](https://huggingface.co/blog/ibm-granite/granite-embedding-748m-vision-r2)
- [ベンチマーク結果とraw JSON](https://github.com/kotadymo/vision-language-benchmarks/tree/main/results/granite-vision-r2-vidore-v3)

## ベンチマーク条件

| 項目 | 条件 |
|---|---|
| データセット | ViDoRe v3の英語test split、8データセット |
| データ規模 | 合計19,252ページ、2,419クエリ。各データセット内の全ページを候補に使用 |
| タスク | 英語テキストクエリから文書ページ画像を検索 |
| プロトコル | P2、モデルごとの入力処理 |
| 指標 | graded qrelsを使ったクエリ平均nDCG@10（高いほど良い） |
| 実行環境 | CUDA FP32、seed 0、要求batch size 16 |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER（16 GiB） |

Granite Vision R2のdenseとMaxSimは、同じcheckpointから得る異なる表現です。denseは768次元の単一ベクトルを使ったcosine検索、MaxSimは128次元のtoken-levelベクトルを使ったlate-interaction検索です。MaxSimの128次元は単一の文書ベクトルではありません。

比較する4条件は次のとおりです。

| モデル・方式 | 表現 |
|---|---|
| IBM Granite Embedding Vision R2（MaxSim） | 128D token MaxSim |
| IBM Granite Embedding Vision R2（dense） | 768D dense cosine |
| EmbeddingGemma 2 | 768D dense cosine |
| Mistral Multimodal Embed 1B（Clipstral） | 1,024D dense cosine |

## ViDoRe v3の結果

下表は各データセットのnDCG@10（%）です。グラフは32条件すべての実測値から生成しました。

| データセット（ページ / クエリ） | Granite MaxSim | Granite dense | EmbeddingGemma 2 | Clipstral |
|---|---:|---:|---:|---:|
| [Computer Science](https://huggingface.co/datasets/vidore/vidore_v3_computer_science_mteb_format)（1,360 / 215） | **73.64** | 61.58 | 62.82 | 51.91 |
| [Energy](https://huggingface.co/datasets/vidore/vidore_v3_energy_mteb_format)（2,225 / 308） | **61.09** | 50.63 | 41.40 | 34.25 |
| [Finance English](https://huggingface.co/datasets/vidore/vidore_v3_finance_en_mteb_format)（2,942 / 309） | **62.18** | 50.86 | 47.66 | 33.93 |
| [Finance French docs / English queries](https://huggingface.co/datasets/vidore/vidore_v3_finance_fr_mteb_format)（2,384 / 320） | **41.86** | 31.57 | 24.79 | 11.72 |
| [Human Resources](https://huggingface.co/datasets/vidore/vidore_v3_hr_mteb_format)（1,110 / 318） | **63.27** | 51.66 | 45.97 | 34.69 |
| [Industrial](https://huggingface.co/datasets/vidore/vidore_v3_industrial_mteb_format)（5,244 / 283） | **53.11** | 34.85 | 39.68 | 24.03 |
| [Pharmaceuticals](https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals_mteb_format)（2,313 / 364） | **65.44** | 55.90 | 55.26 | 49.83 |
| [Physics](https://huggingface.co/datasets/vidore/vidore_v3_physics_mteb_format)（1,674 / 302） | **43.46** | 36.25 | 39.71 | 30.14 |
| **8データセットの単純平均** | **58.01** | **46.66** | **44.66** | **33.81** |

![ViDoRe v3英語クエリ検索における4条件のnDCG@10。](./assets/granite-vision-r2-vidore-v3-ndcg.png)

単純平均は各データセットのスコアを同じ重みで平均した値で、公式の統合スコアではありません。

### 結果から分かること

- Granite MaxSimは8データセットすべてで最も高いnDCG@10でした。Granite denseとの差は単純平均で約11.34ポイントです。特にIndustrialではMaxSimが53.11%、denseが34.85%でした。
- Granite denseの単純平均は46.66%、EmbeddingGemma 2は44.66%です。ただし、Computer Science・Industrial・PhysicsではEmbeddingGemma 2が上回っており、データセットによって順位は変わります。
- 今回のViDoRe条件ではClipstralのスコアは他の3条件より低い結果でした。これはこのタスク・入力条件での測定値であり、モデル全般の性能順位を示すものではありません。

Granite MaxSimではページのtoken-level表現とクエリを照合するため、単一ベクトルのcosine検索とは検索方式が異なります。今回の結果は、このベンチマークにおいてlate interactionが有効だったことを示していますが、他のデータセットや検索システムでも同じ差が出るとは限りません。

## 速度・メモリと比較上の注意

各runのページ・クエリ推論スループット、推論時間、ピークGPUメモリは[キャンペーンレポート](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/granite-vision-r2-vidore-v3/report.md)に掲載しています。モデルごとに表現や入力処理が異なるため、速度もデータセットごとの実測値を確認してください。推論速度にはモデルのダウンロードや初期化は含めていません。

- P2では各モデルのadapterと公式入力処理を利用しています。同じクエリ・候補ページ・評価指標で比較していますが、モデルに与える入力や内部表現まで同一ではありません。
- モデル間で埋め込み空間は共有されません。異なるモデルのベクトルを混ぜて類似度計算する比較ではありません。
- 事前学習データと評価データの重複は確認できず、混入リスクを完全には否定できません。
- ViDoRe v3のページデータはCC BY 4.0です。この記事には元データのページ画像を再掲載せず、測定値から作成したグラフのみを掲載しています。

## 再現情報

ベンチマークソースはcommit `5e92afaf33f0eedf604a96744f5351cc1f5a7836`、`uv.lock`のSHA-256は`fe94d207dc268bda0d847a4720b6e478d9245f4aea325e62e65a9dc740c24736`です。共通環境はPython 3.12.10、PyTorch 2.14.1+cu130、CUDA 13.0、NVIDIA GeForce RTX 4070 Ti SUPERです。

GraniteはOpenVLCLIP 0.10.0のモデル実装、ClipstralはOpenVLCLIP 0.9.0のモデル実装、EmbeddingGemma 2は実装version 0.4.0を使用しました。各モデルのcheckpoint revision、データセットrevisionとchecksum、前処理、実測値はraw JSONとmetadataに記録しています。公開済みのraw JSONを再測定で上書きしていません。

図はraw結果とlifecycleを検証して再生成できます。モデル重みの読み込みや推論は行いません。

```powershell
uv run --locked --group dev python qiita\generate_granite_vision_r2_vidore_v3.py
```

## 結果・再現用ファイル

- [キャンペーンレポート](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/granite-vision-r2-vidore-v3/report.md)
- [summary CSV](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/granite-vision-r2-vidore-v3/summary.csv)
- [metadata（データセットrevision・checksum・実行情報）](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/granite-vision-r2-vidore-v3/metadata.json)
- [raw JSON results](https://github.com/kotadymo/vision-language-benchmarks/tree/main/results/granite-vision-r2-vidore-v3/raw)
- [result lifecycle（active 32件・failed attempts 2件）](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/granite-vision-r2-vidore-v3/validation/result-lifecycle.json)
- [グラフ生成コード](https://github.com/kotadymo/vision-language-benchmarks/blob/main/qiita/generate_granite_vision_r2_vidore_v3.py)

## まとめ

今回のViDoRe v3英語検索では、Granite Vision R2のMaxSimが8データセットすべてで最も高いnDCG@10を記録しました。Granite denseもEmbeddingGemma 2を単純平均でわずかに上回りましたが、個々のデータセットでは順位が入れ替わっています。

「Mistralの影に隠れたモデル」という冗談から始めましたが、少なくとも今回の文書画像検索ではGranite Vision R2、とくにMaxSim方式が存在感を示す結果になりました。用途に応じて、検索精度だけでなくベクトル表現、インデックスサイズ、推論速度も併せて選ぶ必要があります。

## 参考資料

- [IBM Granite Embedding Vision R2 — Hugging Face model card](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2)
- [IBM Granite Embedding Vision R2 — 公式紹介記事](https://huggingface.co/blog/ibm-granite/granite-embedding-748m-vision-r2)
- [Mistral Multimodal Embed / Clipstral — 公式発表](https://mistral.ai/news/mistral-multimodal-embed/)
- [EmbeddingGemma 2 — Hugging Face model card](https://huggingface.co/google/embeddinggemma-2)
- [ViDoRe v3 datasets](https://huggingface.co/vidore)
- [OpenVLCLIP](https://github.com/kotadymo/openvlclip)
- [vision-language-benchmarks](https://github.com/kotadymo/vision-language-benchmarks)
