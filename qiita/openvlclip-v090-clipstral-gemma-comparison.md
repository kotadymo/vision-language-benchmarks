<!-- Qiitaへ投稿するときは、図をアップロードし、Qiitaが発行する画像URLに置き換えてください。 -->

# OpenVLCLIP v0.9.0のClipstralをEmbeddingGemma 2と比較 — CIFAR-10/100とXM3600で実測

## はじめに

ライブラリ名を`openclip-gemma`から**OpenVLCLIP**へ変更し、複数の画像・テキスト埋め込みモデルを共通のベンチマークで評価できるよう開発を続けています。v0.9.0では、Mistral AIの**Mistral Multimodal Embed 1B（Clipstral）**に対応しました。

この記事では、ClipstralとEmbeddingGemma 2をCIFAR-10/100のゼロショット分類、XM3600の英語・日本語画像検索で比較します。数値はすべて実際のtest split・全候補を使った測定結果です。

- [OpenVLCLIP v0.9.0](https://github.com/kotadymo/openvlclip/tree/v0.9.0)
- [Mistral Multimodal Embed 1B model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)
- [ベンチマーク実装と結果](https://github.com/kotadymo/vision-language-benchmarks)
- [Clipstral v0.9.0キャンペーン結果](https://github.com/kotadymo/vision-language-benchmarks/tree/main/results/openvlclip-v0.9.0-clipstral)
- [EmbeddingGemma 2の768Dベースライン](https://github.com/kotadymo/vision-language-benchmarks/tree/main/results/mrl-openclip-gemma-v0.4.0)

Clipstralの画像処理にはOpenVLCLIP公式のkeep-ratio前処理を使い、テキストは公式の`encode_texts()`経由でモデル所有のTokenizerに渡しています。Tokenizerや指示文を独自に再実装せず、モデルの公開APIに沿って評価しました。

## ベンチマーク条件

| 項目 | 条件 |
|---|---|
| 画像分類 | CIFAR-10 / CIFAR-100公式test split、各10,000枚 |
| 検索 | XM3600、英語・日本語、`official_first_caption`、各3,600画像・3,600 caption |
| 分類プロトコル | P0（CLIP Benchmark互換18テンプレート）とP1（モデル固有プロンプト） |
| 検索プロトコル | P2、Text-to-Image / Image-to-Text、Recall@1/5/10 |
| 実行精度 | CUDA FP32、seed 0 |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER（16 GiB） |
| バッチサイズ | 要求16、全条件で実測画像・テキストbatch size 16 |
| Clipstral | OpenVLCLIP 0.9.0、1,024次元 |
| EmbeddingGemma 2 | `openclip-gemma==0.4.0`、768次元のみ |

P0では全モデルに共通の18テンプレートを使います。P1はモデル固有の条件で、Clipstralでは`a photo of a {class}.`を使い、EmbeddingGemma 2では同モデルの分類用入力ポリシーを使います。P1同士でも入力文が同一という意味ではありません。

CIFAR-10のTop-1は正解クラスが1位になった割合、Top-5は上位5件以内に入った割合です。検索のRecall@Kは、正解の画像またはcaptionが上位K件以内に見つかったクエリの割合で、XM3600全3,600件を候補にします。

## CIFAR-10/100でゼロショット分類

CIFAR-10/100は32×32ピクセルのカラー画像からなるデータセットです。次の図はCIFAR-10公式test splitから選んだ実画像です。図の3枚だけを評価したのではなく、精度は各データセットの全10,000枚で測定しました。

![CIFAR-10公式test splitから選んだairplane、automobile、birdの実画像。](./assets/cifar-class-label-examples.png)

### P0：共通テンプレート

下表はTop-1 / Top-5正解率（%）です。

| モデル | 次元 | CIFAR-10 Top-1 / Top-5 | CIFAR-100 Top-1 / Top-5 |
|---|---:|---:|---:|
| **Mistral Multimodal Embed 1B（Clipstral）** | 1,024 | **23.12 / 68.72** | **5.78 / 20.98** |
| EmbeddingGemma 2 | 768 | 94.66 / 99.84 | 76.08 / 92.92 |

![CIFAR-10/100 P0のTop-1正解率。](./assets/openvlclip-v090-clipstral-gemma-cifar-top1.png)

今回のCIFAR条件では、EmbeddingGemma 2のTop-1が両データセットで高い結果でした。特にCIFAR-100では、P0でClipstralが5.78%、EmbeddingGemma 2が76.08%でした。これはこのモデル、プロンプト、データセット、実装条件における測定値であり、他のタスク全般の性能順位を示すものではありません。

### P1：モデル固有テンプレート

| モデル | CIFAR-10 Top-1 / Top-5 | CIFAR-100 Top-1 / Top-5 |
|---|---:|---:|
| **Mistral Multimodal Embed 1B（Clipstral）** | **18.04 / 70.02** | **5.09 / 18.98** |
| EmbeddingGemma 2（768D） | 92.58 / 99.64 | 62.84 / 84.04 |

P0とP1では使用するクラス説明のテンプレートが異なります。P1は各モデルの想定入力を使う評価であり、両モデルに同一の文章を与えた比較ではありません。

## XM3600で英語・日本語検索

XM3600では、各画像につき公式の先頭captionを1件使い、画像3,600件・caption 3,600件を候補にします。

- **Text-to-Image（T→I）**: captionから対応する画像を検索
- **Image-to-Text（I→T）**: 画像から対応するcaptionを検索

### 英語

| モデル | T→I R@1 / R@5 / R@10 | I→T R@1 / R@5 / R@10 |
|---|---:|---:|
| **Mistral Multimodal Embed 1B（Clipstral）** | **54.28 / 79.17 / 86.64** | **57.47 / 82.28 / 88.86** |
| EmbeddingGemma 2（768D） | 58.61 / 82.06 / 89.19 | 59.50 / 85.17 / 91.28 |

### 日本語

| モデル | T→I R@1 / R@5 / R@10 | I→T R@1 / R@5 / R@10 |
|---|---:|---:|
| **Mistral Multimodal Embed 1B（Clipstral）** | **77.47 / 93.58 / 96.72** | **81.97 / 96.44 / 98.33** |
| EmbeddingGemma 2（768D） | 80.14 / 95.03 / 97.50 | 79.61 / 95.28 / 97.61 |

![XM3600の英語・日本語P2におけるRecall@1。青はText-to-Image、橙はImage-to-Textです。](./assets/openvlclip-v090-clipstral-gemma-xm3600-recall1.png)

英語ではEmbeddingGemma 2が両方向のRecall@1で上回りました。日本語ではT→IでEmbeddingGemma 2、I→TではClipstralが上回っています。日本語captionは翻訳せずに評価していますが、Clipstralの日本語は実験的サポートです。これらの結果は探索的な値であり、日本語検索能力全般を示すものではありません。

## 結果を読むときの注意

- **埋め込み次元:** Clipstralは1,024D、EmbeddingGemma 2は768Dです。各モデルのベクトルは別々の埋め込み空間に属し、相互に混ぜて類似度計算できることを意味しません。
- **P0 / P1:** P0は共通の18テンプレート、P1はモデル固有入力です。異なる条件を同じランキングとして解釈しないでください。
- **検索時の入力:** Clipstralは公式`encode_texts()`を利用し、EmbeddingGemma 2は検索向けのタスク入力ポリシーを使います。Recallは同じcaption候補と方向で測定していますが、モデルに与える入力処理は異なります。
- **日本語:** 実験的サポートのため、XM3600日本語は探索的な結果として扱ってください。
- **速度・メモリ:** キャンペーンレポートには画像・テキスト推論速度、ピークGPUメモリ、batch sizeも記録しています。モデル実装や実測batch sizeが異なるため、速度の順位づけはしていません。

## 再現情報

Clipstralの測定は、OpenVLCLIP v0.9.0を使うベンチマークソースcommit `94ab53e70fc77ef426f83c9634215232583d9eac`、`uv.lock` SHA-256 `8eab5495014cf3bf42d0ece1760f5dc9b8ec092b858edf6e7b078d37a630c3ee`、Python 3.12.10、PyTorch 2.14.1+cu130、CUDA 13.0、seed 0、FP32で実施しました。OpenVLCLIP v0.9.0タグのソースcommitは`dbcf10a560f4d33c9fe4012b1ee2772504aee147`です。

Mistral checkpointは`mistralai/Mistral-Multimodal-Embed-1B`のrevision `4d0e936674cff0439f1727058fcf98fc15066090`に固定しています。`model.safetensors`のSHA-256は`e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641`です。EmbeddingGemma 2は`openclip-gemma==0.4.0`の768D条件を使用し、ベースラインのbenchmark source commitは`a9909fbe1b15dc66b44bca51a41651f8f3a5d30c`です。

CIFAR-10、CIFAR-100、XM3600のdataset checksumはそれぞれ`744e4b130af776f7a1c7a19427963e1f6d1c63984a1bb2bc2ceb4da2ba54c470`、`e5b40f8042fe89ad338c43b208464e0001bcb4ffba8a6827ed0da83562323a1f`、`ed934a9782286a688ca79d4594aec679ca4accb8d738186f986c831711545fce`です。各runのraw JSONには環境、checkpoint、前処理、データ件数、速度、GPUメモリ、結果を記録しています。

## 図の再生成

CIFAR-10の画像パネルは公式test splitの実画像から生成します。比較グラフはmatched comparison CSVから作成するため、モデル重みの読み込みやベンチマーク推論は行いません。

```powershell
uv run --locked --extra cuda python qiita\generate_cifar_class_examples.py
uv run --locked --group dev python qiita\generate_openvlclip_v090_clipstral_comparison.py
```

## 結果・再現用ファイル

- [Clipstralキャンペーンレポート](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/openvlclip-v0.9.0-clipstral/report.md)
- [summary CSV](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/openvlclip-v0.9.0-clipstral/summary.csv)
- [Gemmaとのmatched comparison CSV](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/openvlclip-v0.9.0-clipstral/model-comparison.csv)
- [Clipstralのraw JSON results](https://github.com/kotadymo/vision-language-benchmarks/tree/main/results/openvlclip-v0.9.0-clipstral/raw)
- [run status](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/openvlclip-v0.9.0-clipstral/run-status.json) · [result lifecycle](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/openvlclip-v0.9.0-clipstral/validation/result-lifecycle.json)
- [EmbeddingGemma 2ベースラインレポート](https://github.com/kotadymo/vision-language-benchmarks/blob/main/results/mrl-openclip-gemma-v0.4.0/report.md)

## まとめ

OpenVLCLIP v0.9.0では、MistralのClipstralを既存のベンチマークに追加しました。今回の測定では、CIFAR-10/100分類とXM3600英語検索でEmbeddingGemma 2が高い値を示し、日本語XM3600では検索方向によって傾向が異なりました。日本語の結果は実験的・探索的なものとして扱う必要があります。

モデル間の結果を比べる際は、スコアだけでなく、データセット、プロンプト条件、検索方向、埋め込み次元、モデルの前処理とcheckpoint revisionも確認してください。ベンチマーク実装とraw resultsを公開し、同じ条件で追試できるようにしています。

## 参考資料

- [OpenVLCLIP v0.9.0](https://github.com/kotadymo/openvlclip/tree/v0.9.0)
- [Mistral Multimodal Embed 1B model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)
- [EmbeddingGemma 2 model card](https://huggingface.co/google/embeddinggemma-2)
- [CIFAR-10 / CIFAR-100公式ページ](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Learning Multiple Layers of Features from Tiny Images（Alex Krizhevsky, 2009）](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)
- [Crossmodal-3600](https://google.github.io/crossmodal-3600/)

CIFAR-10の画像例は公式test splitから取得しています。データセットページが案内する技術報告を引用していますが、画像を記事へ再掲載する条件はモデル・コードのライセンスとは別に、公開前に確認してください。
