# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat は、LLM を学習するための最もシンプルな実験用ハーネスです。単一の GPU ノードで動作するように設計されており、コードは最小限で改造しやすく（hackable）、トークン化・事前学習・ファインチューニング・評価・推論・チャット UI といった LLM の主要な工程をすべてカバーします。たとえば、2019 年には学習に約 $43,000 かかった GPT-2 級の能力を持つ LLM を、わずか **$48（8×H100 GPU ノードで約 2 時間）** で自分で学習し、見慣れた ChatGPT ライクな Web UI で対話できます。スポットインスタンスを使えば、合計コストは約 $15 まで下がります。より一般には、nanochat は `--depth`（GPT トランスフォーマーの層数）という **1 つの複雑さのダイヤル** を設定するだけで、計算量最適（compute-optimal）なモデルのミニシリーズ全体を学習できるよう、そのまま使える状態で構成されています（GPT-2 級の能力はおおよそ depth 26 付近です）。トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など、その他のハイパーパラメータはすべて自動的に最適な形で計算されます。

このリポジトリに関する質問には、Devin/Cognition の [DeepWiki](https://deepwiki.com/karpathy/nanochat) で質問するか、[Discussions タブ](https://github.com/karpathy/nanochat/discussions)、または Discord の [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルの利用をおすすめします。

## 主な特徴

- **エンドツーエンド**: トークン化から事前学習、ファインチューニング、評価、推論、チャット UI まで、LLM の全工程を 1 つのリポジトリでカバーします。
- **単一ノードで完結**: 8×H100 ノードを想定していますが、A100・単一 GPU・CPU/MPS でも動作します。
- **最小・ハッカブル**: 巨大な設定オブジェクトやモデルファクトリ、if-then-else の塊がない、読みやすくフォークしやすい設計です。
- **深さ 1 本で自動最適化**: `--depth` から他のすべてのハイパーパラメータを導出し、計算量最適なモデルのミニシリーズを実現します。
- **明示的な精度管理**: `torch.amp.autocast` を使わず、グローバルな `COMPUTE_DTYPE` で混合精度を明示的に制御します。FP8 学習にも対応しています。
- **高速な学習技術**: Muon + AdamW オプティマイザ、Flash Attention 3、Value Embeddings、NVIDIA ClimbMix データセットなど、最新の高速化技術を取り入れています。
- **ChatGPT ライクな Web UI**: 学習後すぐにブラウザからモデルと対話できます。

## Time-to-GPT-2 リーダーボード

現在、開発の主な焦点は、最も計算量を要する事前学習ステージのチューニングにあります。modded-nanogpt リポジトリに触発され、進捗とコミュニティのコラボレーションを促すため、nanochat は「GPT-2 speedrun」のリーダーボードを維持しています。これは、DCLM の CORE スコアで測定される GPT-2 級の能力に到達するまでに要するウォールクロック時間を競うものです。[runs/speedrun.sh](runs/speedrun.sh) スクリプトは、常に GPT-2 級モデルを学習して対話するための基準となる方法を反映しています。現在のリーダーボードは以下のとおりです。

| # | 時間 | val_bpb | CORE | 説明 | 日付 | Commit | 貢献者 |
|---|------|---------|------|------|------|--------|--------|
| 0 | 168 時間 | - | 0.2565 | OpenAI オリジナルの GPT-2 チェックポイント | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 ベースライン（やや過学習） | 2026/01/29 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 やや学習不足 **+fp8** | 2026/02/02 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | 総バッチサイズを 1M トークンに増加 | 2026/02/05 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | データセットを NVIDIA ClimbMix に変更 | 2026/03/04 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | 2026/03/09 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | 2026/03/14 | a825e63 | @karpathy |

私たちが最も重視する指標は「time to GPT-2」、すなわち 8×H100 GPU ノードで GPT-2 (1.6B) の CORE 指標を上回るのに必要なウォールクロック時間です。GPT-2 の CORE スコアは 0.256525 です。2019 年、GPT-2 の学習には約 $43,000 かかりました。7 年間にわたるスタック全体の多くの進歩によって、これをはるかに速く、$100 を大きく下回るコストで実現できるようになったのは驚くべきことです（たとえば現在の約 $3/GPU/時 では、8×H100 ノードは約 $24/時 なので、2 時間で約 $48 です）。

リーダーボードの解釈方法や貢献方法についての詳細は [dev/LEADERBOARD.md](dev/LEADERBOARD.md) を参照してください。

## はじめに

### セットアップ

nanochat は依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用します。インストール方法:

```bash
uv sync --extra gpu    # CUDA (A100/H100 など) 向け
uv sync --extra cpu    # (または) CPU のみ / MPS 向け
source .venv/bin/activate
```

開発用（pytest、matplotlib、ipykernel、transformers などを追加）:

```bash
uv sync --extra gpu --group dev
```

### GPT-2 を再現して対話する

最も楽しめるのは、自分で GPT-2 を学習してそれと対話することです。その全パイプラインは単一ファイル [runs/speedrun.sh](runs/speedrun.sh) に含まれており、8×H100 GPU ノードで実行するように設計されています。お好みのプロバイダで新しい 8×H100 GPU ボックスを起動し（私は [Lambda](https://lambda.ai/service/gpu-cloud) を使っていて気に入っています）、学習スクリプトを開始します:

```bash
bash runs/speedrun.sh
```

実行には約 3 時間かかるため、screen セッション内で行うとよいでしょう。完了したら、ChatGPT ライクな Web UI で対話できます。ローカルの uv 仮想環境が有効になっていることを再度確認し（`source .venv/bin/activate` を実行）、サーブします:

```bash
python -m scripts.chat_web
```

そして表示された URL を開きます。正しくアクセスするよう注意してください。たとえば Lambda では、使用しているノードのパブリック IP とポートを指定します（例: [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/) など）。あとは、いつも ChatGPT と話すように、あなたの LLM と話しましょう！ 物語や詩を書いてもらったり、あなたが誰かを尋ねてハルシネーションを見たり、空はなぜ青いのか（あるいはなぜ緑なのか）を尋ねたりしてみてください。speedrun は 4e19 FLOPs の能力のモデルなので、幼稚園児と話しているような感覚です :)。

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

いくつか補足:

- このコードは Ampere の 8×A100 GPU ノードでも問題なく動作しますが、少し遅くなります。
- すべてのコードは `torchrun` を省略すれば単一 GPU でも問題なく動作し、ほぼ同一の結果が得られます（コードが自動的に勾配累積に切り替わります）。ただし 8 倍の時間がかかります。
- GPU の VRAM が 80GB 未満の場合は、一部のハイパーパラメータを調整しないと OOM / VRAM 不足になります。スクリプト内の `--device-batch-size` を探し、収まるまで小さくしてください（例: デフォルトの 32 から 16, 8, 4, 2, さらには 1 へ）。それ未満にする場合は、もう少し中身を理解して工夫する必要があります。
- コードのほとんどはかなり素直な PyTorch なので、PyTorch がサポートするもの（xpu, mps など）であれば動作するはずですが、私はこれらすべてのコードパスを実際に検証したわけではないので、荒削りな部分があるかもしれません。

## 研究者向け

研究者として nanochat の改善を手伝いたい場合、関心のある 2 つのスクリプトは [runs/scaling_laws.sh](runs/scaling_laws.sh) と [runs/miniseries.sh](runs/miniseries.sh) です。関連ドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。素早い実験（約 5 分の事前学習）には、12 層モデル（GPT-1 サイズ）の学習が私のお気に入りのスケールです。たとえば次のようにします:

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これは wandb（run 名 "d12"）を使い、CORE 指標は最終ステップでのみ実行し、中間チェックポイントのサンプリングと保存を行いません。私はコードを変更し、d12（や d16 など）を再実行して効果があったかを確認する、というイテレーションループが好みです。実行が有効かを見るため、私は wandb のプロットで次を監視します:

1. `val_bpb`（vocab サイズに依存しない bits per byte 単位の検証損失）を `step`、`total_training_time`、`total_training_flops` の関数として。
2. `core_metric`（DCLM CORE スコア）
3. VRAM 使用率、`train/mfu`（Model FLOPS 使用率）、`train/tok_per_sec`（学習スループット）

例は[こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)を参照してください。

重要なのは、nanochat が複雑さの 1 つのダイヤル——トランスフォーマーの深さ——を中心に書かれ、構成されているという点です。この 1 つの整数が他のすべてのハイパーパラメータ（幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）を自動的に決定し、学習されたモデルが計算量最適になるようにします。ユーザーはこれらについて考えたり設定したりする必要がなく、単に `--depth` を使ってより小さい／大きいモデルを要求するだけで、すべてが「うまく動く」のが狙いです。深さを掃引することで、さまざまなサイズの計算量最適モデルからなる nanochat ミニシリーズが得られます。GPT-2 の能力を持つモデル（現在最も関心が高いもの）は、現行コードではおおよそ d24〜d26 の範囲にあります。ただし、リポジトリへの変更候補は、すべての深さ設定で機能するよう、十分に原理的である必要があります。

## CPU / MPS での実行

[runs/runcpu.sh](runs/runcpu.sh) スクリプトは、CPU や Apple Silicon での実行のごく簡単な例を示しています。学習される LLM を大幅に縮小し、数十分の学習という妥当な時間内に収まるようにしています。この方法では強力な結果は得られません。

## 精度 / dtype

nanochat は `torch.amp.autocast` を使いません。代わりに、精度は単一のグローバル `COMPUTE_DTYPE`（`nanochat/common.py` で定義）で明示的に管理されます。デフォルトでは、これはお使いのハードウェアに基づいて自動検出されます:

| ハードウェア | デフォルト dtype | 理由 |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | ネイティブな bf16 テンソルコア |
| CUDA SM < 80 (V100, T4, ...) | `float32` | bf16 非対応。fp16 は `NANOCHAT_DTYPE=float16` で利用可（GradScaler 使用） |
| CPU / MPS | `float32` | 低精度テンソルコアなし |

`NANOCHAT_DTYPE` 環境変数でデフォルトを上書きできます:

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # fp32 を強制
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # bf16 を強制
```

仕組み: モデルの重みは（オプティマイザの精度のため）fp32 で保持されますが、独自の `Linear` レイヤーが順伝播中にそれらを `COMPUTE_DTYPE` にキャストします。埋め込みはメモリ節約のため直接 `COMPUTE_DTYPE` で保持されます。これにより、autocast と同じ混合精度の利点を、どの処理をどの精度で実行するかを完全に明示的に制御しながら得られます。

注: `float16` 学習では、勾配のアンダーフローを防ぐため `base_train.py` で `GradScaler` が自動的に有効になります。SFT もこれをサポートしますが、RL は現在サポートしていません。fp16 での推論はどこでも問題なく動作します。

## ガイド

役立つ情報が含まれるかもしれないガイドをいくつか公開しています（新しい順）:

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は最初の nanochat モデルのミニシリーズを解説しています。
- nanochat に新しい能力を追加するには、[Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164) を参照してください。
- nanochat をカスタマイズするには、Discussions の [Guide: infusing identity to your nanochat](https://github.com/karpathy/nanochat/discussions/139) を参照してください。合成データ生成と、そのデータを SFT ステージに混ぜ込むことで、nanochat の個性を調整する方法を解説しています。
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) は nanochat を紹介した最初の投稿ですが、現在では一部に古い情報を含み、モデルも現行の master より古く（結果も劣り）ます。

## ファイル構成

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # アイデンティティ用の合成データの例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データのシャード生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存/読み込み
│   ├── common.py                   # 各種の小さなユーティリティ、QoL
│   ├── core_eval.py                # ベースモデルの CORE スコア評価 (DCLM 論文)
│   ├── dataloader.py               # トークン化する分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード/読み込みユーティリティ
│   ├── engine.py                   # KV キャッシュを用いた効率的なモデル推論
│   ├── execution.py                # LLM がツールとして Python コードを実行できるようにする
│   ├── gpt.py                      # GPT の nn.Module トランスフォーマー
│   ├── logo.svg
│   ├── loss_eval.py                # 損失の代わりに bits per byte を評価
│   ├── optim.py                    # AdamW + Muon オプティマイザ (1GPU / 分散)
│   ├── report.py                   # nanochat レポート作成用ユーティリティ
│   ├── tokenizer.py                # GPT-4 スタイルの BPE トークナイザラッパー
│   └── ui.html                     # nanochat フロントエンドの HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPS での実行の小さな例
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── speedrun.sh                 # 約 $100 の nanochat d20 を学習
├── scripts
│   ├── base_eval.py                # ベースモデル: CORE スコア、bits per byte、サンプル
│   ├── base_train.py               # ベースモデル: 学習
│   ├── chat_cli.py                 # チャットモデル: CLI で対話
│   ├── chat_eval.py                # チャットモデル: タスク評価
│   ├── chat_rl.py                  # チャットモデル: 強化学習
│   ├── chat_sft.py                 # チャットモデル: SFT 学習
│   ├── chat_web.py                 # チャットモデル: Web UI で対話
│   ├── tok_eval.py                 # トークナイザ: 圧縮率の評価
│   └── tok_train.py                # トークナイザ: 学習
├── tasks
│   ├── arc.py                      # 多肢選択の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意の jsonl 会話から Task を作成
│   ├── gsm8k.py                    # 8K 件の小学校算数問題
│   ├── humaneval.py                # 名前は誤解を招くが、シンプルな Python コーディングタスク
│   ├── mmlu.py                     # 幅広いトピックの多肢選択問題
│   ├── smoltalk.py                 # HF の SmolTalk を統合したデータセット
│   └── spellingbee.py              # モデルにスペル/文字数え を教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

## コントリビューション

nanochat の目標は、$1000 未満の予算でエンドツーエンドに扱えるマイクロモデルの最先端を向上させることです。アクセシビリティとは、全体的なコストのことでもあり、認知的な複雑さのことでもあります。nanochat は、あらゆる設定が可能な LLM「フレームワーク」ではありません。巨大な設定オブジェクトも、モデルファクトリも、if-then-else の怪物もコードベースにはありません。これは、最初から最後まで実行して対話可能な ChatGPT モデルを生み出すために設計された、単一で凝集度が高く、最小限で、読みやすく、ハッカブルで、最大限にフォークしやすい「強力なベースライン」コードベースです。現在、個人的に最も面白いのは、GPT-2 までのレイテンシ（すなわち CORE スコアを 0.256525 より高くすること）を短縮することです。現在これには約 3 時間かかりますが、事前学習ステージを改善することでさらに短縮できます。

現在の AI ポリシー: 開示。PR を提出する際は、LLM が実質的に寄与した部分、および自分で書いていない、または完全には理解していない部分を申告してください。

## 謝辞

- 名前 (nanochat) は、事前学習のみを扱った私の以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT) に由来します。
- nanochat は、明確な指標とリーダーボードで nanoGPT リポジトリをゲーム化した [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも触発されており、事前学習について多くのアイデアと一部の実装を借用しています。
