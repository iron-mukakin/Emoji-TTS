# Irodori-TTS (フォーク版)

[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

English → [README.md](README.md)

> **本プロジェクトは [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) のフォーク版です。**
> 上流 **v5 Small**（voice/style 分割caption・インラインタグ・continuation）を推論・学習系の現行コアとして採用し、v1〜v4 系（v4-Small / v3-VoiceDesign 等）はレガシー経路（`irodori_tts/legacy_v4/`）として推論・学習・LoRA学習・マージまで全機能を維持しています。フォーク固有機能（LoRA学習・各種マージ・EMA・データセットツール・Gradio GUI拡張・版数管理）も継続して利用できます。
> モデルの重みは各Hugging Faceモデルカードのライセンスに従います。モデルは初回起動時に自動ダウンロードされます。

**Irodori-TTS** は Flow Matching ベースの音声合成モデルです。アーキテクチャと学習設計は [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) に準拠し、[DACVAE](https://github.com/facebookresearch/dacvae) の連続潜在表現を生成ターゲットとして使用します。

---

## 機能一覧

### v5（現行コア・上流準拠）

- **マルチバージョンモデル対応** — v1 / v2 / v3 / v2・v3-VoiceDesign / v4-Small / v4.1-Small / **v5-Small** まで同一コードで読込。チェックポイントに埋め込まれた config から世代を自動判定し、v5 は上流由来の `irodori_tts/` コア、v1〜v4 は `irodori_tts/legacy_v4/` へ振り分け（下表参照）
- **Voice caption / Style caption** — 声質と話し方（感情・話速・態度）を別々の自然文キャプションで指定（`--voice-caption` / `--style-caption`）。参照音声との併用も可
- **声質クローニング** — 参照音声（単一 / 複数連結）、事前計算潜在、Speaker Inversion embedding のいずれかから
- **インラインタグ** — テキスト中に `[soft breathy giggle]` のような自由記述タグ、`<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>` の scoped tags（各閉じタグ付き）を埋め込める。頻出タグの一覧は [docs/tags.csv](docs/tags.csv)
- **Continuation** — 既存音声とその文字起こしを渡すと、その続きの発話を同じ話者・流れで生成（`--continuation-wav` / `--original-text`）
- **60秒の単一生成** — 学習クリップ長までの単一パス生成（v5 は 60 秒、Duration Predictor による自動長決定・`--seconds` / `--duration-scale` で手動制御も可）
- **MeanFlow 蒸留（v5 / v4.1 両対応）** — RF 学習済みチェックポイントから数ステップ（既定4ステップ）の学生モデルへ蒸留（v5 は `configs/train_v5_small_meanflow.yaml`、v4.1 は `configs/train_v4_small_meanflow.yaml`）。生成されたチェックポイントは推論時に自動で4 NFEサンプリング
- **Fine-tuning（v5）** — フルファインチューニング、LoRA、Speaker Inversion（`.speaker.safetensors`、推論は `--ref-embed`）に対応（`configs/train_v5_*.yaml` 5本同梱）
- **量子化** — torchao による INT8 / INT4 / FP8 量子化チェックポイントの生成（`quantize_checkpoint.py`）と読込（`--extra quantization` が必要）

### フォーク固有・レガシー（v1〜v4）機能

- **Flow Matching TTS** — 連続DACVAE潜在空間上のRectified Flow拡散トランスフォーマー（RF-DiT）
- **ゼロショット声質クローニング（v1〜v4）** — 参照音声から話者の声質を再現
- **Voice Design（キャプション条件、v2・v3-VoiceDesign / v4系）** — 声質・感情・スタイルを自然文キャプションで指定。v3-VoiceDesign / v4-Small では「テキスト + 参照音声 + キャプション」の3要素同時制御に対応
- **Duration Predictor（v3系以降）** — 対応モデルでは出力長を自動予測
- **Speaker Inversion（v4系・v5）** — 参照音声エンコーダの代わりに使える学習可能な話者トークン（`.speaker.safetensors`）。学習・推論（`infer.py --ref-embed`）・Gradio UIまで対応
- **事前学習テキストエンコーダ（v4系）** — 事前学習バックボーン + プロジェクタ構造を読み込み（v4-Small/v4.1-Small は `sbintuitions/modernbert-ja-310m` 使用）。バックボーンは別LRに分離、エンコーダ設定は保存チェックポイントに埋め込まれ再学習時にHF再ダウンロード不要
- **絵文字スタイル制御（v1〜v4）** — テキスト中の絵文字で感情・効果音を制御（`EMOJI_ANNOTATIONS` 準拠、詳細は `docs/EMOJI_ANNOTATIONS.md`）
- **感情スタイルプリセット** — ワンクリックでスタイル切替（ノーマル / 力強く / おとなしく / 明るく / ひそやかに）とCFGの手動微調整
- **スピーカーライブラリ** — 参照音声を名前付きプロファイル（`speakers/`）として登録し再利用
- **複数候補生成** — 1回の実行で最大8候補をバッチ生成
- **改行分割生成** — 行単位で個別生成、または無音区間を挟んで連結
- **ウォーターマーク** — v5/v2以降は SilentCipher、v1（dim128）は DACVAE 埋め込み。UI/CLIでON・OFF
- **LoRA差分学習（v1〜v5）** — `peft` 使用。Resume・EMA・Early Stopping・モジュール単位無効化・LoRA同士のマージ/焼き込み（v5 base にも対応、既定は上流プリセット `diffusion_attn` / 対象 `auto`）
- **フルファインチューニング** — Multi-GPU DDP、Muon/AdamW/Lion/AdEMAMix/SGD、WSD/Cosine、勾配チェックポイント（`store_every` による活性化部分保持対応）、TensorBoard・メトリクスログ（レガシー経路。v5 は上流学習パイプラインで学習）
- **データセットツール** — Silero VADスライス、Whisperキャプション、LLM APIによる絵文字注釈、VoiceDesign用「音声分析キャプション」生成、v5向け voice/style caption（日英複数候補）+ text列インラインタグ生成
- **モデルマージ** — Weighted Average・SLERP・Task Arithmetic・層グループ別部分マージ・LoRA的差分注入（v1〜v5 対応、世代違いマージは明示拒否）
- **Gradio Web UI / ダークモード** — 全機能をブラウザから操作可能

---

## モデル対応表

ロードしたチェックポイントのメタデータ（`model_config` / `text_encoder_config_json` / 量子化メタデータ）から世代と条件構成を自動判定し、v5 は上流由来のコア、v1〜v4 は `irodori_tts/legacy_v4/` を使います。

| モデル | HuggingFace リポジトリ | コーデック（潜在次元） | 条件付け | Duration<br>Predictor | 推論 | フル学習 | LoRA学習 |
|---|---|---|---|---|---|---|---|
| **v5-Small** | `Aratako/Irodori-TTS-v5-Small` | `Aratako/Semantic-DACVAE-Japanese-32dim`（dim32） | テキスト + Voice/Style caption + 参照音声 + continuation（インラインタグ対応） | ✅ | ✅ | ✅ | ✅ |
| v4.1-Small | `Aratako/Irodori-TTS-v4.1-Small`（Gradio既定） | 同上（dim32） | テキスト + 参照音声 + キャプション + 話者トークン | ✅ | ✅ | ✅ | ✅ |
| v4-Small | `Aratako/Irodori-TTS-v4-Small` | 同上（dim32） | テキスト + 参照音声 + キャプション + 話者トークン | ✅ | ✅ | ✅ | ✅ |
| v3 | `Aratako/Irodori-TTS-500M-v3` | 同上（dim32） | テキスト + 参照音声 | ✅ | ✅ | ✅ | ✅ |
| v3-VoiceDesign | `Aratako/Irodori-TTS-600M-v3-VoiceDesign` | 同上（dim32） | テキスト + 参照音声 + キャプション | ✅ | ✅ | ✅ | ✅ |
| v2 | `Aratako/Irodori-TTS-500M-v2` | 同上（dim32） | テキスト + 参照音声 | – | ✅ | ✅ | ✅ |
| v2-VoiceDesign | `Aratako/Irodori-TTS-500M-v2-VoiceDesign` | 同上（dim32） | テキスト + キャプション | – | ✅ | ✅ | ✅ |
| v1 | `Aratako/Irodori-TTS-500M` | `facebook/dacvae-watermarked`（dim128） | テキスト + 参照音声 | – | ✅ | ✅ | ✅ |

**補足**

- **量子化チェックポイント**（`Aratako/Irodori-TTS-v5-Small-Quantized` や `Aratako/Irodori-TTS-v4-Small-Quantized` 等の torchao 形式）は **推論専用** です。読込には `uv sync --extra quantization`（torchao）が必要です。`--init-checkpoint` での学習再開には使用できません（フル精度ベースで学習 → マージ → 量子化の順で運用）。
- マニフェスト作成（`prepare_manifest.py` / Prepare Manifest タブ）のモードは `model_v1`(dim128) / `model_v2` / `model_v3` / `model_v4`(既定、話者+caption列) / `model_v5`(話者+voice/style caption列) / `voice_design`(caption列必須) です。v5 学習はモード=`model_v5` を使います（潜在は dim32 で v4 と共通。🎙️ Dataset作成タブの v5 出力 CSV をそのまま入力にできます → [学習フロー](#v5-の学習フロー)）。
- 学習時は YAML の `model:` セクションで `use_caption_condition`、`use_duration_predictor`、`text_encoder_type: pretrained` 等を指定できます（v1〜v4 レガシー経路）。v5 学習 config は上流のスキーマに従います（[docs/parameters.md](docs/parameters.md)）。
- **v4-Large 学習コンフィグ** — `configs/train_v4_large.yaml` / `configs/train_v4_large_duration.yaml` を同梱（事前学習テキストエンコーダは `google/t5gemma-2-1b-1b`、本体/事前TEとも muon 分離）。上流でのHF公開は未定のため設定同梱のみ（モデルコードの変更不要なし）。
- **MeanFlowチェックポイント** — 蒸留で生成したチェックポイントはメタデータに `flow_parameterization: meanflow` を持ち、推論（infer.py / Gradio）では自動で4 NFEサンプリングになります（実行時CFGは無効。CFGは学習時にteacherへ融合済み）。v5 の蒸留は `configs/train_v5_small_meanflow.yaml`、v4.1 は `configs/train_v4_small_meanflow.yaml`（レガシー経路の詳細は `docs/meanflow.md`）。
- **v5 と v1〜v4 の同時運用** — 入口スクリプト（`infer.py` / `train.py` / `lora_train.py` / `merge.py` / `lora_merge.py` / `convert_checkpoint_to_safetensors.py` / `quantize_checkpoint.py`）はいずれも世代判定付きの共通入口です。世代の違うチェックポイント同士のマージや変換の取り違えはエラーで拒否されます。

---

## アーキテクチャ

### v5（現行コア）

v5 モデルは5つの条件（いずれも省略可）を持ちます: テキスト、話者参照、Voice caption、Style caption、continuation の直前音声。

1. **テキストエンコーダ** — 事前学習 ModernBERT バックボーン（`sbintuitions/modernbert-ja-310m`）+ プロジェクタ。scoped tags は語彙に追加された制御トークン
2. **Captionエンコーダ** — 独立した2つ目の ModernBERT バックボーンが Voice caption と Style caption を別々にエンコード（それぞれ専用プロジェクタ）
3. **話者参照エンコーダ** — パッチ化された参照音声潜在上の Transformer
4. **Prefixエンコーダ** — 同設計の Transformer で continuation の直前音声をエンコード
5. **拡散トランスフォーマー** — 条件ごとに別々の key/value projection を持つ joint-attention ブロック、低ランク AdaLN 時間条件付け、half-RoPE、SwiGLU MLP
6. **Duration Predictor** — タグ考慮付きの音声長予測

音声は [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) の32次元潜在（25 fps → 48 kHz）で表現されます。詳細は [docs/architecture.md](docs/architecture.md)（図: `docs/images/architecture.svg`）。

### v1〜v4（レガシー経路 `irodori_tts/legacy_v4/`）

モデルは主に4つのコンポーネントで構成されます（モデル世代により有無あり）。

1. **テキストエンコーダ** — スクラッチ学習（v1〜v3: `llm-jp/llm-jp-3-150m` 初期化埋め込み + RoPE付きSelf-Attention/SwiGLU）、または事前学習バックボーン + プロジェクタ（v4系: `sbintuitions/modernbert-ja-310m`）
2. **参照潜在エンコーダ** — パッチ化した参照音声潜在をエンコードし話者・スタイル条件付けに使用。v4-Smallでは学習済み話者トークン（Speaker Inversion）で置換可能
3. **拡散トランスフォーマー** — Low-Rank AdaLN、half-RoPE、SwiGLU MLPを持つJoint-Attention DiTブロック。テキスト/キャプション/話者の3ブランチ条件付け
4. **Duration Predictor** — テキスト + 話者/キャプション条件から音声長を予測（v3系以降、可変長学習）

音声はDACVAEコーデックで連続潜在列として表現されます。v2以降は32次元潜在（48 kHz）、v1は128次元潜在を使用します。

---

## インストール

### Windows（推奨）

`install.bat` をダブルクリックすると、仮想環境の作成から依存インストール（量子化エクストラ込み）、torch/CUDA/torchao/ffmpeg の確認まで自動で行います。
`uv` が未インストールの場合は `winget` での導入を試みます（失敗した場合は [uv](https://docs.astral.sh/uv/) を先にインストールしてください）。

### 手動（共通）

```bash
git clone <このリポジトリ>
cd Irodori-TTS
uv sync --extra quantization   # torchao 含む（int8/int4/float8 チェックポイント用）
```

- Python は **3.13 → 3.12 → 3.11 の順で自動選択**されます（`.python-version` に複数指定。ユーザー環境に存在する最初の一つが採用され、どれも無い場合は uv が 3.13 を自動ダウンロードします）。どのバージョンでも `uv.lock` 同一の解決結果が適用され、torch/torchao/torchcodec 等は 3.11〜3.13 すべてにホイールが提供されているため整合性は保たれます。
- Linux/Windows + CUDA では PyTorch 2.9.1 が **cu130 インデックス**から自動インストールされます（macOS/CPU は既定のPyTorch）。
  - GTX 10XX / Volta（sm_70 以下）の GPU を使う場合は、`pyproject.toml` の `pytorch-cu130` インデックスを `pytorch-cu126` に変更してください（CUDA 13 は Turing sm_75 未満非対応）。
- float8 量子化は sm_89 以上（Ada/Blackwell）必須。RTX 30XX 以下では int8 / int4 を使用してください。
- 音声スライス・Whisperキャプションには ffmpeg が必要です（Windows は `ffmpeg-7.1-full_build` を PATH へ登録）。

---

## クイックスタート

### Gradio Web UI

```bash
uv run python gradio_app.py --server-name 0.0.0.0 --server-port 7860 --open-browser
# Windows では start.bat をダブルクリックして起動することもできます（起動完了後に自動でブラウザが開きます）
```

`http://localhost:7860` にアクセス。チェックポイントが無い場合は既定で `Aratako/Irodori-TTS-v4.1-Small` を自動ダウンロードします（v4.1-Small → v4-Small → v3 → v2 → v1 の順で既存ファイルがあればそれを採用）。UI内のダウンロード欄から任意のHFリポジトリIDを指定することも可能です。

| フラグ | 説明 |
|---|---|
| `--server-name` | バインドアドレス（既定 `127.0.0.1`） |
| `--server-port` | ポート（既定 `7860`） |
| `--share` | 公開Gradioリンクの作成 |
| `--debug` | Gradioデバッグモード |
| `--open-browser` | サーバー起動完了後にブラウザを自動で開く |

### CLI推論

`infer.py` はチェックポイントの世代を自動判定し、v5 は v5 オプションで、v1〜v4 は従来のレガシーオプションで動作します。

v5 — Voice caption で声を指定（+ Style caption）:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --voice-caption "落ち着いた低めの声の男性" \
  --style-caption "穏やかに、ゆっくりと話す" \
  --output-wav outputs_gradio/sample.wav
```

v5 — 参照音声でクローン、インラインタグ付き:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample_tags.wav
```

v5 — continuation（既存音声の続きを生成。`--text` は続きの文章のみ）:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --original-text "元の音声で読み上げている文章です。" \
  --continuation-wav path/to/original.wav \
  --text "これはその続きとして生成する文章です。" \
  --output-wav outputs_gradio/sample_continuation.wav
```

v5 のキャプション・タグの書き方は [docs/inference.md](docs/inference.md) にあります。

v1〜v4（レガシー経路） — 参照音声でクローン:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-500M-v3 \
  --text "今日はいい天気ですね。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample.wav
```

VoiceDesignモデルでキャプション付き生成:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-600M-v3-VoiceDesign \
  --text "こんにちは、今日はいい天気ですね。" \
  --caption "明るく弾んだ声。少し早めの話速" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample.wav
```

v1〜v4 で参照音声なし（無条件生成、`--no-ref`）:

```bash
uv run python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-500M-v3 \
  --text "今日はいい天気ですね。" \
  --no-ref \
  --output-wav outputs_gradio/sample.wav
```

ローカルチェックポイント（`.pt` / `.safetensors` / 量子化safetensors）も使用できます（v5 でも同じ読み方です）:

```bash
uv run python infer.py \
  --checkpoint checkpoints/Aratako_Irodori-TTS-500M-v3/model.safetensors \
  --text "今日はいい天気ですね。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs_gradio/sample.wav
```

Speaker Inversion embeddingを使用（参照音声不要。v4系・v5の `--speaker-inversion` 学習で生成されます）:

```bash
uv run python infer.py \
  --checkpoint checkpoints/Aratako_Irodori-TTS-v4-Small/model.safetensors \
  --ref-embed outputs_train/speaker_inversion/checkpoint_final.speaker.safetensors \
  --text "今日はいい天気ですね。" \
  --caption "clear bright female voice" \
  --output-wav outputs_gradio/sample.wav
```

---

## 推論パラメータ（infer.py）

`infer.py` はチェックポイントの世代を判定してオプション構成を切り替えます（`--help` の表示も世代ごとになります）。世代で共通のオプションと、v5 固有・v1〜v4 固有のオプションを分けて掲載します。

### 全世代共通

| パラメータ | 既定値 | 説明 |
|---|---|---|
| `--checkpoint` / `--hf-checkpoint` | *(必須・排他)* | ローカルckpt（`.pt` / `.safetensors`） / HFリポジトリID（`repo/サブフォルダ` 形式で量子化変種も） |
| `--text` | *(必須)* | 合成テキスト（v5: インラインタグ埋め込み可 / v1〜v4: 絵文字スタイル制御可） |
| `--ref-wav` / `--ref-wavs` / `--ref-latent` / `--ref-latents` / `--ref-embed` | *(省略可・排他)* | 参照音声（単一/複数連結） / 事前計算潜在(.pt)（単一/複数連結） / Speaker Inversion embedding（`.speaker.safetensors`、v4系・v5） |
| `--max-ref-seconds` | `None`（自動） | 参照音声の最大秒数。未指定時はckptの学習時上限（v5・v4系=120、旧ckpt=30）。<=0で無制限 |
| `--ref-normalize-db` | `-16.0` | 参照音声のloudness正規化目標（`none`で無効） |
| `--ref-ensure-max` | `True` | 参照音声のピークが1.0を超える時のみ縮小 |
| `--max-text-len` | ckpt値→学習時既定 | テキスト条件の最大トークン長（v5既定1024 / レガシー既定256） |
| `--lora-adapter` | `None` | リクエストごとにPEFTアダプタを動的適用（ベースckptには統合しない） |
| `--model-device` / `--codec-device` | auto | 実行デバイス（`cuda` / `mps` / `xpu` / `cpu`） |
| `--model-precision` / `--codec-precision` | `fp32` | 精度（`fp32` / `bf16`) |
| `--codec-repo` | `Aratako/Semantic-DACVAE-Japanese-32dim` | 復号コーデック（モデルに合わせ自動選択） |
| `--codec-deterministic-encode/-decode` | `True` | DACVAE の決定論的エンコード/デコード経路 |
| `--num-steps` | `None`（自動） | Euler積分ステップ数。未指定時はMeanFlow ckpt=4 / RF ckpt=40に自動設定 |
| `--t-schedule-mode` / `--sway-coeff` | `linear` / `-1.0` | RFサンプラーのタイムステップスケジュール（`sway`=低ノイズ側密）とその係数 |
| `--num-candidates` | `1` | 1回の生成で得る候補数（バッチ生成） |
| `--decode-mode` | `sequential` | 候補の復号方式（`sequential`=低VRAM / `batch`=高速） |
| `--seconds` | `None` | 出力秒数の手動指定（Duration Predictor 対応 ckpt では自動予測） |
| `--duration-scale` | `1.0` | Duration Predictor予測値の倍率（>1長め、<1短め） |
| `--cfg-scale-text` / `--cfg-scale-speaker` | `3.0` / `5.0` \* | テキスト/話者条件のCFGスケール |
| `--cfg-min-t` / `--cfg-max-t` | `0.5` / `1.0` \* | CFGを適用するタイムステップ範囲 |
| `--context-kv-cache` | `True` | テキスト/話者KVのキャッシュ |
| `--truncation-factor` | `None` | 初期ノイズスケーリング（表現レンジの制御） |
| `--rescale-k` / `--rescale-sigma` | `None` | 時間的スコア再スケーリング（Xu et al. 2025） |
| `--speaker-kv-scale` | `None` | 話者KV_attentionスケール（>1で話者同一性強調） |
| `--speaker-kv-min-t` | `0.9` | 話者KVスケーリングを停止するタイムステップ |
| `--speaker-kv-max-layers` | `None` | スケーリングを適用する先頭層数 |
| `--speaker-uncond-mode` | `mask` | 話者条件なし埋め込みの作り方（`mask`=ゼロ / `noise`=ガウスノイズ） |
| `--trim-tail` | `True` | 末尾無音の平坦化トリム |
| `--tail-window-size` / `--tail-std-threshold` / `--tail-mean-threshold` | `20` / `0.05` / `0.1` | 末尾トリムのしきい値調整 |
| `--seed` | ランダム | 再現性のためのシード |
| `--show-timings` | `True` | ステージ別の処理時間表示 |

\* の数値はレガシー経路の既定値です。v5 経路の CFG 既定値は [docs/parameters.md](docs/parameters.md)（SamplingRequest 既定）に従います。

### v5 固有オプション

| パラメータ | 既定値 | 説明 |
|---|---|---|
| `--voice-caption` | `None` | 声質の記述（話者参照オプションとは排他） |
| `--style-caption` | `None` | 話し方・感情・スタイルの記述（どの声の指定方法とも併用可） |
| `--max-voice-len` / `--max-style-len` | ckpt値→256 | captionの最大トークン長 |
| `--original-text` | `None` | continuation元の文字起こし（`--text` は続きの文章のみ） |
| `--continuation-wav` / `--continuation-latent` | `None` | 続きを生成する既存音声（waw / 潜在 .pt）。続きの発話のみ出力。continuationは最大59秒 |
| `--max-seconds` | ckpt学習時クリップ長 | 生成音声の上限（v5リリース設定=60秒。下げることは可能） |
| `--cfg-scale-voice` / `--cfg-scale-style` / `--cfg-scale-tag` | docs/parameters.md 参照 | Voice / Style / インラインタグ全体のCFGスケール |
| `--cfg-min-t-voice` / `--cfg-min-t-style` / `--cfg-min-t-tag` | 同上 | 各条件のCFG開始タイムステップ（t=1がノイズ。テキスト・参照は `--cfg-min-t`） |
| `--cfg-guidance-mode` | `independent` | `independent` / `alternating` の2方式（`joint` はレガシーのみ） |
| `--split-rare-tokens` | `False` | modernbert トークナイザのモデルが誤読しやすい稀な長トークンを分割してエンコード（caption・タグは対象外。v4.1で調整されv5では未評価） |

### v1〜v4（レガシー経路）固有オプション

| パラメータ | 既定値 | 説明 |
|---|---|---|
| `--caption` | `None` | VoiceDesignモデル用キャプション（スタイル記述。v5 は `--voice-caption` / `--style-caption` を使用） |
| `--no-ref` | — | 参照条件なしで生成（v5 では参照オプションを省略すると声は束縛されません） |
| `--max-caption-len` | ckpt値→`--max-text-len` | キャプション条件の最大トークン長 |
| `--cfg-scale-caption` | `3.0` | キャプション条件のCFGスケール |
| `--cfg-guidance-mode` | `independent` | `independent` / `joint` / `alternating` の3方式 |
| `--cfg-scale` | — | 廃止済み。指定すると text/caption/speaker CFGを一括上書き |
| `--lora-path` / `--lora-scale` / `--lora-disabled-modules` | `None` / `1.0` / `""` | LoRAアダプタ読込・スケール・モジュール単位無効化（v5 は `--lora-adapter` のみ） |
| `--compile-model` / `--compile-dynamic` | `False` | torch.compile 有効化 |
| `--enable-watermark` | `False` | DACVAE 透かし分岐（dim128系）。v5・dim32系は SilentCipher が自動的に試行されます |

v5 のガイダンス調整・キャプションやタグの書き方の解説は [docs/inference.md](docs/inference.md)、全オプションの定義は [docs/parameters.md](docs/parameters.md) にあります。

---

## Gradio UI — タブ一覧

### タブ1: 推論（🔊）

- **モデル読込** — `checkpoints/` 内のチェックポイント選択、またはHFリポジトリIDで直接ダウンロード。デバイス・精度の指定、コーデック自動選択、量子化ckpt・モデル世代（v5 / v1〜v4）の自動判定とヘッダー表示。
- **世代・種別別の欄ゲーティング** — 選択中ckptのヘッダーから世代（v5 / v1〜v4）とサンプラ種別（MeanFlow / RF）を軽量判定し、欄の表示・有効化を切り替えます（v2.70）。v5ckptでは絵文字パレット（v1〜v4の絵文字スタイル制御。意味は [docs/EMOJI_ANNOTATIONS.md](docs/EMOJI_ANNOTATIONS.md)）を隠し、v5パネルのインラインタグ（`<whisper>…</whisper>` スコープドタグ・`[…]` 説明タグ）へ誘導するノートを表示。MeanFlowckptではCFG系制御（感情スタイルプリセット・スタイルスライダー・CFG設定・タイムスケジュール・truncation/rescale/話者KV）が学習時に焼き込まれているため無効化され、パネル内に説明ノートを表示します（エンジン側でも無視されます）。v5+MeanFlowではVoice caption欄も隠れます（エンジンが拒否）。
- **LoRAアダプタ** — `lora/` 内のアダプタ選択、スケール（0.0–2.0）、無効化モジュールの指定。
- **参照音声** — ①直接アップロード ②スピーカーライブラリ ③スピーカー登録（`speakers/{name}/` に `ref.wav` / `ref.pt` / `profile.json` を保存） ④Speaker Inversion（v4系・v5の話者トークン学習が生成した `*.speaker.safetensors` を選択。参照音声不要）。
- **v5セクション** — v5チェックポイント読込時のみ表示。Voice caption / Style caption 欄、continuation（元音声 + 文字起こし）、テキスト欄のタグ補完（[docs/tags.csv](docs/tags.csv) の頻出タグからサジェスト、scoped tag ボタン）。Voice / Style / タグのCFGもこのセクションにあります。
- **Voice Design（v2・v3-VoiceDesign / v4系）** — キャプション対応モデル読込時のみ、キャプション欄とキャプションCFGが表示されます。
- **感情スタイルプリセット** — Normal / Strong / Calm / Bright / Whisper。
- **スタイルスライダー** — テキスト表現力、感情強度、話者追従、表現レンジ。
- **サンプリング** — ステップ数（0=自動: MeanFlow=4 / RF=40、1–120）、シード、候補数（1–8）、改行分割生成（個別 / 連結+無音間隔）。
- **CFG設定** — ガイダンスモード、テキスト/話者CFG、タイムステップ範囲、KVキャッシュ、スコア再スケーリング、話者KVスケール。
- 生成音声は `outputs_gradio/` に保存されます。

### タブ2: Dataset作成（🎙️）

**スライス** — Silero VADで長い音声をセグメント分割。

| パラメータ | 説明 |
|---|---|
| 最小/最大長（秒） | 許容セグメント長 |
| VAD threshold | 音声検出感度（0.5推奨） |
| 最小無音長（ms） | 分割のトリガーとなる無音長 |
| Speech pad（ms） | 前後の余白 |
| 対象サンプルレート | 任意のリサンプリング |
| 再帰的 | サブディレクトリ探索 |

**キャプション** — Whisperで文字起こししマニフェストを出力。

| パラメータ | 説明 |
|---|---|
| Whisperモデル | `tiny` / `base` / `small` / `medium` / `large-v3` |
| 言語 | 言語コード（例 `ja`）または自動判定 |
| 対象モデルバージョン | v1〜v5。出力CSVの列仕様を決める（v4=speaker+caption列、v5=speaker+voice_captions/style_captions列） |
| 出力形式 | `CSV` / `JSONL` |

**パイプライン** — スライス → キャプションを連続実行。

**絵文字キャプション** — 各音声から音響特徴量（ピッチ、エネルギー、話速、MFCC差分、ZCR）を抽出し、LLM APIでIrodori-TTS互換の感情絵文字注釈を付与します。対応API: `lm_studio` / `groq` / `openai` / `together`。

**音声分析キャプション（VoiceDesign）** — VoiceDesignモード選択時、LLMへ2回目の呼び出しを行い、音響特徴のみからなる声質記述キャプション（`caption`列）を自動生成します。読み上げ内容は含みません。

**v5タグcaption生成** — 対象モデルバージョン=v5 のとき、絵文字captionの代わりに「インラインタグcaption」パネルが表示されます。文字起こしテキストと音響特徴量を根拠にLLMで `voice_captions`（どんな声か）・`style_captions`（どんな話し方か）列を自動生成し、各列に日英2〜4候補のキャプションを作ります（複数候補はCSVセルにJSON配列、単一候補は平文でそのまま保存。Prepare Manifest の `--voice-caption-column` / `--style-caption-column` で取り込めます）。併せて text列へのインラインタグ（`[自由記述タグ]`・`<whisper>` 系 scoped tags）挿入提案も行い、「タグを除去すると元の文字起こしと一致する」場合のみ採用します（不一致・未知タグは原文維持）。システムプロンプトは `gui_setting/system_prompt_tag.txt`（⚙️設定タブで差し替え可、JSON出力形式）。生成したCSVは Prepare Manifest タブのモード=`model_v5` でそのままv5学習用マニフェストになります。

> 絵文字キャプションはCSV出力形式が必須で、本体キャプション処理の後に自動実行されます。

### タブ3: Prepare Manifest（📂）

音声データをDACVAE潜在へ変換し、学習用JSONLマニフェストを生成します。

データソース: ローカルCSV（`audiofolder`形式）/ ローカルJSONL / Hugging Faceデータセット。音声・テキスト・話者IDの列名はヘッダから自動検出。

| モード | コーデック | 説明 |
|---|---|---|
| `model_v5` | dim32 | 話者 + voice_captions/style_captions列、v5-Small / v5.1用（列名はCaption欄で「voice列,style列」指定可、既定は標準列名） |
| `model_v4` | dim32（既定） | 話者 + キャプション列、v4-Small / v4.1-Small用 |
| `model_v3` | dim32 | 話者条件、v3モデル用 |
| `model_v2` | dim32 | 話者条件、v2モデル用 |
| `model_v1` | dim128 | 話者条件、v1モデル用 |
| `voice_design` | dim32 | キャプション条件（caption列必須） |

> **v5 マニフェスト**: モード=`model_v5` で `voice_captions` / `style_captions`（文字列配列）付きマニフェストを直接生成できます。🎙️ Dataset作成タブで対象モデルバージョン=v5 とすると同じ列名付きの `metadata.csv` が作れます（→ [学習フロー](#v5-の学習フロー)）

```bash
# CLI同等
uv run python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --audio-column audio \
  --text-column text \
  --output-manifest my_manifest/train_manifest.jsonl \
  --latent-dir my_manifest/latents \
  --device cuda
```

出力マニフェスト形式:

```json
{"text": "こんにちは", "latent_path": "my_manifest/latents/00001.pt", "speaker_id": "myorg/my_dataset:speaker_001", "num_frames": 750}
```

### タブ4: 学習（🏋️）

フルファインチューニング（Multi-GPU DDP対応）。`train.py` は `--config` の内容からモデル世代を判定し、**v5 は上流の学習パイプライン（`irodori_tts/training/`）へ委譲**、v1〜v4 はレガシー実装で学習します。EMA・検証・Early Stopping は両世代で利用できます（v5 への移植はフォーク拡張、v2.80）。世代専用欄はモデルバージョン選択で自動表示切替され、v5 選択時はメトリクスJSONLログ・Attentionバックエンド・`max_latent_steps`/`fixed_target` 系・オプティマイザ `lion`/`ademamix`/`sgd` が隠れ、逆世代選択時は v5 専用欄（voice/style caption 等）が隠れます（v5 学習の手順は [docs/training.md](docs/training.md)）。

| グループ | 内容 |
|---|---|
| ベースモデル | `.safetensors`（step 0から）/ `.pt`チェックポイント（step・optimizer状態含む）から再開。量子化ckptは使用不可 |
| バッチ | バッチサイズ、勾配蓄積、DataLoaderワーカー |
| オプティマイザ | `muon` / `adamw` / `lion` / `ademamix` / `sgd`（レガシー。YAML設定経由。CLIフラグは `muon`/`adamw` のみ。v5 は `muon`/`adamw` のみで、GUIの選択肢は世代選択に連動） |
| スケジューラ | `wsd`（warmup→stable→decay）/ `cosine` / `none` |
| 精度 | `bf16` / `fp32` |
| Attentionバックエンド | `sdpa`（推奨）/ `flash2` / `eager`（v1〜v4のみ。v5スタックに概念がなく、欄は非表示） |
| 正則化 | テキスト/キャプション/話者条件dropout、タイムステップ層化サンプリング |
| Duration学習 | `duration_loss_weight` 等（Duration Predictor対応モデル） |
| 検証 | 検証分割率、検証間隔、Early Stopping（v1〜v5共通。v5への移植はフォーク拡張 v2.80） |
| EMA | 推論用チェックポイントのためのEMA（既定はEMA版保存、`--save-full` で学習再開可能なフル版も。v1〜v5共通。v5では本体 `.pt` に加え `<stem>_ema.pt` sidecar 保存、`--save-full` は受理のみのno-op） |
| チェックポイント | 保存間隔、EMAのみ / EMA+フル |
| ログ | メトリクスJSONL（`logs/`）、ログ間隔、リアルタイムLoss/LRグラフ、終了時にTensorBoardイベント生成（レガシー専用欄。v5は上流パイプラインのレポート） |

プリセットは `configs/` のYAMLをプルダウン選択・保存・更新できます。コマンドプレビューで実行CLIをリアルタイム表示します。

単一GPU:

```bash
uv run python train.py \
  --config configs/train_v3.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir outputs_train/irodori_tts
```

Multi-GPU DDP:

```bash
uv run torchrun --nproc_per_node 4 train.py \
  --config configs/train_v3.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir outputs_train/irodori_tts \
  --device cuda
```

### タブ5: LoRA学習（🚀）

凍結したベースモデル上にLoRAアダプタを学習します（`peft` 同梱）。

| 設定 | 既定値 | 説明 |
|---|---|---|
| モデル世代 | `v5` | ベースモデルの世代を明示選択（v2.61）。`auto` はベースチェックポイントから自動判別（検出結果はUIに表示）。明示選択はベースモデルと一致必須（不一致時は開始時エラー）。選択した世代のLoRA既定値にも切替 |
| LoRA rank | `16` | 低ランク次元 |
| lora_alpha | `32.0` | スケーリング係数 |
| lora_dropout | `0.05` | Dropout率 |
| 対象モジュール | `auto` | `auto` = バージョン既定値（v1〜v3: `wq,wk,wv,wo` / v4系: 拡散attention限定regex。事前学習バックボーンは対象外 / v5: 上流プリセット `diffusion_attn`・対象 `auto`）。カンマ区切り list や `^` 始まり正規表現1本の直接指定も可 |
| modules_to_save | `auto` | LoRAなしで全パラメータ学習するモジュール。`auto` = v4系: `duration_predictor` / v5: 上流既定 / その他: なし |
| オプティマイザ | `adamw` | `adamw` / `muon`（v5ベース＝上流v5学習のオプティマイザ。他は開始時にエラー）。v1〜v4ベースは `lion` / `ademamix` も選択可。選択肢は世代選択に連動（v2.85） |
| 保存モード | EMAのみ | `EMAのみ`（推論用）/ `EMA + full`（学習再開可） |
| Attentionバックエンド | `sdpa` | `sdpa` / `flash2` / `sage` / `eager`（v1〜v4のみ。v5ベースでは欄非表示・v5経路では適用されず） |
| EMA / Early Stopping / Resume | — | 学習継続・早期停止・`_full`アダプタからの再開（v5ベースでも保存契約・EMA・早期停止は共通） |

v5系向けプリセット `configs/train_v5_small_lora.yaml`、v4系向けプリセット `configs/train_v4_small_lora.yaml` を同梱しています。

プリセット（`lora:` セクション付きYAML）は `configs/` に保存・読込可能です。
推論タブでは「LoRA無効化モジュール」欄でモジュール名（カンマ区切り）を指定すると、モデル再読込なしで選択したLoRA重みをゼロ化できます。

### タブ6: モデルマージ（🔀）

2つのチェックポイント（`.pt` / `.safetensors`）をアーキテクチャ互換性チェック後にマージします。

| 方法 | 説明 |
|---|---|
| `weighted_average` | `result = α × A + (1 − α) × B` |
| `slerp` | 球面線形補間。ゼロ近傍は加重平均へフォールバック |
| `task_arithmetic` | `result = base + λA × (A − base) + λB × (B − base)`。ベースモデル別途必要 |

**部分マージ** — 層グループ（v1〜v4: `text` / `speaker` / `diffusion_core` / `io` / v5: `text_backbone` / `caption` / `style` / `prefix` / `duration` ほか、v4共通名も維持）ごとに別方法を適用。グループ表は読み込んだチェックポイントの世代から自動選択されます。
**LoRA的差分注入** — `result = base + scale × (donor − base)`。対象グループを選択可。
出力は `.safetensors`（推奨）/ `.pt`。v5チェックポイントの出力は v5 形式（`config_json` + `text_encoder_config_json`、tokenizer 同梱）。**世代の違う2つ（v5 ↔ v1〜v4）のマージはエラーで拒否**されます。

### タブ7: LoRAマージ（🧬）

- **通常LoRAマージ** — 2つのLoRAアダプタを新アダプタへ統合（ベースモデルには焼き込まない）。マージ方法はモデルマージと同様、グループ別部分マージ対応。アダプタの世代を判定（`_full` の trainer_state → 固有キー）して世代違いは拒否、v5アダプタはv5グループ表を使用。出力は `lora/lora_merged_*/`。
- **本体モデルマージ（焼き込み）** — 1〜2つのLoRAを独立スケールでベースモデルへ融合。融合結果同士のpost-bakeマージ、部分焼き込みにも対応。出力は `checkpoints/lora_merged/`。

### タブ8: チェックポイント変換（🔄）

- **通常変換** — 学習用 `.pt` を推論専用 `.safetensors` へ変換（モデル設定をメタデータへ埋め込み）。入口の `convert_checkpoint_to_safetensors.py` は世代を判定し、**v5 は上流版変換（LoRAアダプタの焼込み・tokenizer同梱込み）**、**v1〜v4 はレガシー実装（`irodori_tts/legacy_v4/convert_checkpoint_to_safetensors.py`、従来動作のまま）**で変換します。

```bash
uv run python convert_checkpoint_to_safetensors.py outputs_train/irodori_tts/checkpoint_final.pt
# 出力: checkpoint_final.safetensors（上書きは --force）
```

- **LoRA変換** — `_full` LoRAチェックポイント（optimizer状態込み）を推論用 `_ema` アダプタ形式へ変換。

### タブ9: モデル量子化（⚖️）

推論専用 `.safetensors` を torchao 量子化チェックポイント（int8 / int4 / float8）へ変換します。
出力ファイルはそのまま推論タブ・推論CLIで読み込めます。量子化済みチェックポイントは推論専用で、学習再開や再量子化には使用できません。
使用には torchao が必要です（`uv sync --extra quantization`）。

| パラメータ | 説明 |
|---|---|
| 量子化方式 | `int8-weight-only`（推奨）/ `int8-dynamic` / `int4-weight-only` / `float8-weight-only` / `float8-dynamic` |
| 量子化範囲 | `core`: トランスフォーマ本体のみ（プロジェクタ・AdaLN・Duration予測はBF16維持）/ `all-linear`: 全Linear層 |
| INT4グループサイズ | `int4-weight-only` 選択時のみ（32 / 64 / 128 / 256） |

CLIでも同じ処理が行えます。ルートの `quantize_checkpoint.py`（上流 v5 版）が入口で、世代を判定して v1〜v4 入力はレガシー経路（`irodori_tts/legacy_v4/quantize_checkpoint.py`）へ振り分けます。実行結果にモデル世代と量子化経路が表示されます。

```bash
uv run python quantize_checkpoint.py checkpoints/model.safetensors --quantization int8-weight-only
# 出力: model.int8-weight-only.safetensors（上書きは --force）
```

### タブ10: 設定（⚙️）

フォーク版の情報表示（版数台帳に基づくバージョン、環境情報）、GUIテーマ、入力値の復元、データセットツールが使う LLM システムプロンプトの外部化（`gui_setting/`）を管理します。

---

## 学習フロー

### v5 の学習フロー

完全な手順は [docs/training.md](docs/training.md)、設定キーは [docs/parameters.md](docs/parameters.md) にあります（v5 config は上流のスキーマに従います）。

1. **マニフェスト準備。** `prepare_manifest.py --mode model_v5` で DACVAE 潜在（dim32）と `voice_captions` / `style_captions`（文字列配列・複数候補可）付きマニフェストを直接生成します。CSV 側の列名は `--voice-caption-column` / `--style-caption-column` で指定でき、既定は標準列名です。🎙️ Dataset作成タブ（対象モデルバージョン=v5）の出力 CSV をそのまま使えます。参照音声付き学習の `speaker_id` はそのまま使えます。

```json
{"text": "こんにちは", "latent_path": "my_manifest/latents/00001.pt", "speaker_id": "myorg/my_dataset:speaker_001", "num_frames": 750, "voice_captions": ["落ち着いた低めの声の男性"], "style_captions": ["穏やかに、ゆっくりと"]}
```

2. **RF 学習。** 公開済みの v4.1 重みからの開始が推奨です（v4.1 → v5 への重みマッピングは自動適用）:

```bash
uv run python train.py \
  --config configs/train_v5_small.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --init-checkpoint checkpoints/Aratako_Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/v5_rf
```

3. **Duration 学習 → MeanFlow 蒸留（任意）。** `configs/train_v5_small_duration.yaml`（凍結した RF モデル上に Duration Predictor を学習）、`configs/train_v5_small_meanflow.yaml`（数ステップモデルへ蒸留）。続きの接続方法は docs/training.md の 3 段階構成に従ってください。

4. **微調整（3方式・設定同梱）。**

| 方法 | 使い方 | 得られるもの |
|---|---|---|
| LoRA | `lora_train.py --base-model <v5 model.safetensors>`（既定は上流プリセット `diffusion_attn` / 対象 `auto`、設定は `configs/train_v5_small_lora.yaml`） | 実行時に適用・マージできるアダプタ |
| Speaker Inversion | `train.py --config configs/train_v5_small_speaker_inversion.yaml` | `--ref-embed` で使う `.speaker.safetensors` |
| フル | 上記 RF/Duration 工程そのもの | 新しいチェックポイント |

5. **変換・量子化。** `convert_checkpoint_to_safetensors.py` / `quantize_checkpoint.py` は世代自動判定のため、v5 学習出力も同じコマンドで扱えます（tokenizer 同梱などの v5 形式で出力）。

### v1〜v4 の学習フロー（レガシー経路）

#### 1. マニフェスト準備

```bash
uv run python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --mode model_v5 \
  --audio-column audio \
  --text-column text \
  --speaker-column speaker \
  --voice-caption-column voice_captions \
  --style-caption-column style_captions \
  --output-manifest my_manifest/train_manifest.jsonl \
  --latent-dir my_manifest/latents \
  --device cuda
```

#### 2. 学習（フル / LoRA / Speaker Inversion / MeanFlow蒸留）

```bash
# フル（v3）
uv run python train.py --config configs/train_v3.yaml \
  --manifest my_manifest/train_manifest.jsonl --output-dir outputs_train/irodori_tts

# フル（v4-Small / v4.1-Small。事前学習テキストエンコーダは pretrained_text_encoder_learning_rate
# で別LRに分離。テキストエンコーダ設定は保存チェックポイントに自動埋め込み）
uv run python train.py --config configs/train_v4_small.yaml \
  --manifest my_manifest/train_manifest.jsonl --output-dir outputs_train/irodori_tts_v4

# LoRA（ベースのバージョンを自動判別。v4系既定は拡散attention限定LoRA + duration_predictor全学習）
uv run python lora_train.py \
  --base-model checkpoints/Aratako_Irodori-TTS-v4.1-Small/model.safetensors \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir lora/my_run \
  --target-modules auto --modules-to-save auto \
  --lora-rank 16 --lora-alpha 32.0 --max-steps 1000

# Speaker Inversion（v4系。話者トークン以外を凍結し、各チェックポイント隣に
# <step>.speaker.safetensors を保存。infer.py --ref-embed で使用可能）
uv run python train.py --config configs/train_v4_small_speaker_inversion.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --init-checkpoint checkpoints/Aratako_Irodori-TTS-v4-Small/model.safetensors \
  --output-dir outputs_train/speaker_inversion

# MeanFlow蒸留（v4.1。RF学習済みckptをstudent/teacher両方の初期化に使い、
# DiTのみ学習。teacherはCFG融合付きEuler rolloutで標的生成。生成ckptの推論は
# 自動で4 NFE。teacher_checkpointはconfig側で必須、--resume で蒸留再開可）
uv run python train.py --config configs/train_v4_small_meanflow.yaml \
  --manifest my_manifest/train_manifest.jsonl \
  --output-dir outputs_train/meanflow

# v4-Large（t5gemma-2-1b-1bベース。事前学習TEもmuonに分離して学習）
uv run python train.py --config configs/train_v4_large.yaml \
  --manifest my_manifest/train_manifest.jsonl --output-dir outputs_train/irodori_tts_v4_large
```

#### 3. チェックポイント変換（必要に応じて）

```bash
uv run python convert_checkpoint_to_safetensors.py outputs_train/irodori_tts/checkpoint_final.pt
```

---

## プロジェクト構成

```text
Irodori-TTS/
├── train.py                              # フル学習入口（世代判定→v5は上流パイプラインへ委譲、v1〜v4はレガシー実装）
├── lora_train.py                         # LoRA学習入口（v1〜v5、base世代を自動判別）
├── infer.py                              # CLI推論（世代自動判定）
├── gradio_app.py                         # Gradio Web UI（全機能）
├── mani_gui.py                           # マニフェスト生成の簡易GUI（旧版・動作しない → Prepare Manifestタブを使用）
├── prepare_manifest.py                   # 音声 → DACVAE潜在 前処理（model_v1〜v5 / voice_design モード）
├── dataset_tools.py                      # スライス / Whisperキャプション / 絵文字・音声分析・v5音声スタイルcaption
├── merge.py                              # モデルマージ（世代別グループ表・世代違い拒否）
├── lora_merge.py                         # LoRAマージ / 焼き込み（アダプタ世代判定）
├── convert_checkpoint_to_safetensors.py  # .pt → .safetensors（v5=上流版、v1〜v4はレガシーへ振り分け）
├── convert_lora_checkpoint.py            # LoRA _full → _ema 変換
├── quantize_checkpoint.py                # torchao量子化（v1〜v4入力はレガシー経路へ振り分け）
├── install.bat                           # 環境構築 + 動作確認（Windows）
├── start.bat                             # Gradio起動用・ブラウザ自動で開く（Windows）
│
├── irodori_tts/                          # コアライブラリ（上流 v5 コア + フォーク拡張）
│   ├── model.py                          # TextToLatentRFDiT（v5: text/caption 2バックボーン・prefix・DP）
│   ├── config.py                         # Model / Train 設定データクラス（v5スキーマ）
│   ├── encoders.py                       # 事前学習バックボーン・プロジェクタ・潜在エンコーダ
│   ├── duration_predictor.py             # Duration Predictor（タグ考慮）
│   ├── rf.py / meanflow.py / guidance.py # Rectified Flow・MeanFlow蒸留とサンプラー・CFG
│   ├── inference_runtime.py              # キャッシュ対応・スレッドセーフな推論ランタイム
│   ├── request.py                        # SamplingRequest（推論要求とその検証）
│   ├── checkpoint.py / initialization.py # チェックポイント形式・DL・v4.1→v5重みマッピング
│   ├── dataset.py                        # voice_captions / style_captions を読む Dataset・Collator
│   ├── lora.py / speaker_inversion.py    # LoRAプリセット（diffusion_attn 等）・学習済み話者トークン
│   ├── quantization.py                   # torchao量子化チェックポイントの解析・量子化
│   ├── text_normalization.py             # テキスト正規化・タグ処理
│   ├── model_version.py                  # フォーク版数の単一定義源（FORK_VERSION）・世代判別
│   ├── training/                         # 上流 v5 学習パイプライン（train.py が entry.py へ委譲）
│   ├── legacy_v4/                        # v1〜v4 の実装（model・推論・学習・変換・量子化を含む旧経路）
│   └── …                                 # attention / codec / optim / watermark 等は上流と同じ構成
│
├── configs/                              # 学習・LoRAプリセットYAML
│   ├── train_v5_small{,_duration,_meanflow,_lora,_speaker_inversion}.yaml  # v5（5本）
│   └── train_v1.yaml / train_v3.yaml / train_v4_*.yaml …                   # v1〜v4プリセット
├── docs/                                 # ドキュメント（一覧は「ドキュメント」節参照）
├── gui_setting/                          # GUI設定基盤（システムプロンプト外部化・環境情報・テーマ・入力値復元）
├── tests/                                # テスト（v5推論・学習・LoRA・マージ・量子化・ディスパッチ含む）
├── checkpoints/                          # 学習済み・DL済みモデル（codecs/ tokenizers/ whisper/ キャッシュ含む）
├── lora/                                 # LoRAアダプタ出力
├── speakers/                             # 名前付きスピーカープロファイル
├── logs/                                 # 学習ログ（JSONL・TensorBoard）
├── my_dataset/                           # データセット処理の出力先（metadata.csv 等）
├── my_manifest/                          # マニフェストと潜在ファイル
├── outputs_gradio/                       # GUI生成音声
└── outputs_train/                        # 学習出力（チェックポイント・config.json）
```

---

## 設定リファレンス（train系YAML）

> **この節は v1〜v4（レガシー経路）の `train.py` / `lora_train.py` に適用される表です。** v5 学習（`configs/train_v5_*.yaml`）は上流のスキーマに従い、キー一覧は [docs/parameters.md](docs/parameters.md)、手順は [docs/training.md](docs/training.md) を参照してください（例: v5 の `max_text_len` 既定は 1024、条件 dropout は `voice_condition_dropout` / `style_condition_dropout` / `tag_dropout` という名称になります）。

YAMLは `model:` / `train:`（LoRAプリセットは `lora:`）のセクションで構成します。`train.py --config` で読み込み、CLIフラグが上書きします。

主な `train:` キー（既定値は `TrainConfig`）:

| キー | 既定値 | 説明 |
|---|---|---|
| `batch_size` | `8` | GPUあたりバッチサイズ |
| `gradient_accumulation_steps` | `1` | 実効バッチ = batch × accum |
| `optimizer` | `muon` | `muon` / `adamw` / `lion` / `ademamix` / `sgd` |
| `learning_rate` | `1e-4` | ピーク学習率 |
| `pretrained_text_encoder_learning_rate` | `1e-5` | 事前学習テキストエンコーダ部の学習率（v4系。オプティマイザは本体と分離され `pretrained_text_encoder_optimizer` で選択） |
| `pretrained_text_encoder_optimizer` | `adamw` | 事前学習テキストエンコーダ分離用のオプティマイザ（`adamw` / `muon`。`muon` は `optimizer: muon` 必須） |
| `pretrained_projector_warmup_steps` | `0` | 事前学習プロジェクタ（`text_encoder.*` / `caption_encoder.*`）の勾配を最初のNステップ間クリア（凍結相当） |
| `train_mode` | `rf` | `rf` / `duration_only` / `meanflow_distill`（MeanFlow蒸留。詳細は `docs/meanflow.md`） |
| `teacher_checkpoint` / `teacher_steps` | `None` / `40` | MeanFlow蒸留のteacherチェックポイント（RF版・必須）/ teacherのEulerステップ数 |
| `meanflow_*` | `docs/meanflow.md` 参照 | MeanFlow蒸留パラメータ（時間サンプリング / teacher rollout分割・deviceオフセット / CFG融合 / 適応loss重み等） |
| `gradient_checkpointing_store_every` | `0` | 勾配チェックポイント時に1/Nブロックごとに活性化を保持し再計算を削減（0=全ブロック再計算。CLI `--grad-checkpoint-store-every`） |
| `lr_scheduler` | `none` | `wsd` / `cosine` / `none` |
| `warmup_steps` / `stable_steps` / `min_lr_scale` | `0` / `0` / `0.1` | WSDスケジュール |
| `max_steps` | `200000` | 総学習ステップ |
| `max_text_len` / `max_caption_len` | `256` / `None` | 条件の最大トークン長 |
| `max_latent_steps` | `750` | 潜在フレーム長上限 |
| `text_condition_dropout` / `caption_condition_dropout` / `speaker_condition_dropout` | `0.1` | CFG学習用dropout |
| `caption_warmup` / `caption_warmup_steps` | `false` / `0` | キャプション条件の学習遅延 |
| `speaker_inversion_enabled` / `speaker_inversion_tokens` | `false` / `16` | 学習済み話者トークン（v4系）。トークン以外を凍結し、各チェックポイント隣に `*.speaker.safetensors` を保存（`infer.py --ref-embed` で使用）。`--init-checkpoint` 必須・adamw・rfモード限定・`--resume` 不可 |
| `speaker_inversion_init_std` / `speaker_inversion_init_embedding` | `0.02` / `None` | 初期化std / 既存 `.speaker.safetensors` からの初期化 |
| `duration_loss_weight` / `duration_huber_delta` | `0.1` / `0.1` | Duration Predictor学習 |
| `valid_ratio` / `valid_every` | `0.0` / `0` | 検証分割・間隔 |
| `save_every` | `1000` | チェックポイント保存間隔 |
| `checkpoint_best_n` | `0` | 検証loss上位N件のチェックポイント保持（0=無効） |
| `precision` | `bf16` | 学習精度 |
| `gradient_checkpointing` | `false` | VRAM削減（約40%減・速度約20%低下） |
| `compile_model` | `false` | torch.compile |
| `wandb_enabled` | `false` | Weights & Biasesログ |

`model:` セクションでは `latent_dim`、`use_caption_condition`、`use_duration_predictor`、`text_encoder_type: pretrained`、`text_tokenizer_repo`、`flow_parameterization`（既定 `rf_velocity`。MeanFlow蒸留の成果物は自動で `meanflow`）等を設定できます。既存モデルの `.safetensors` から開始する場合はメタデータの設定が自動引き継ぎされます。

---

## ドキュメント

| ファイル | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | v5 モデルの構造（上流と同文、図: `docs/images/architecture.svg`） |
| [docs/inference.md](docs/inference.md) | v5 推論・タグとキャプションの書き方・ガイダンス調整（上流と同文） |
| [docs/tags.csv](docs/tags.csv) | v5 インラインタグの頻出一覧（tier 付き、Gradio の補完にも使用） |
| [docs/training.md](docs/training.md) | v5 学習ガイド（上流文 + フォーク版注記） |
| [docs/parameters.md](docs/parameters.md) | v5 の全設定リファレンス（上流文 + フォーク版注記） |
| [docs/meanflow.md](docs/meanflow.md) | v4.1 レガシー経路の MeanFlow 蒸留 |
| [docs/EMOJI_ANNOTATIONS.md](docs/EMOJI_ANNOTATIONS.md) | 絵文字スタイル制御の一覧（v1〜v4 レガシー経路対象） |
| [docs/version_management.md](docs/version_management.md) | フォーク版数管理台帳 |

---

## ライセンス

- **コード**: [MIT License](LICENSE)
- **モデルの重み**: 各Hugging Faceモデルカードのライセンスに従います（非商用のモデルを含む）。詳細は [Aratako/Irodori-TTS コレクション](https://huggingface.co/collections/Aratako/irodori-tts) を参照してください。

---

## 謝辞

- [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) — 本フォークのオリジナル
- [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) — アーキテクチャ・学習設計の参考
- [DACVAE](https://github.com/facebookresearch/dacvae) — 音声VAEコーデック

---

## 引用

```bibtex
@misc{irodori-tts,
  author = {Chihiro Arata},
  title = {Irodori-TTS: A Flow Matching-based Text-to-Speech Model with Emoji-driven Style Control},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Aratako/Irodori-TTS}}
}
```
