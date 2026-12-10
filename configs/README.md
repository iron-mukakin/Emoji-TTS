# configs/ — 学習プリセット配置

## 構成

- `configs/` 直下 = **現行プリセット**（Gradio の学習タブ・LoRA学習タブの
  「プリセット読み込み」一覧に出る）。
- `configs/old_preset/` = 上流由来・旧世代のプリセットの**退避先**。
  一覧には出ない。参考・比較用に保持しているだけ。
- `configs/_train_tmp.yaml` = 学習タブが「学習開始」のたびに書き直す一時ファイル。
  編集・削除しないこと（次回開始時に上書きされる）。

## 学習タブ用（train_*.yaml）

| ファイル | 世代 | 想定VRAM |
|---|---|---|
| `train_v1.yaml` | v1 (latent_dim 128) | 12GB 安全側 |
| `train_v2.yaml` | v2 (500m) | 12GB 安全側 |
| `train_v3.yaml` | v3 (+Duration Predictor) | 12GB 安全側 |
| `train_v3_voicedesign.yaml` | v3-VoiceDesign (+caption) | 12GB 安全側 |
| `train_v4_small.yaml` | v4-Small / v4.1-Small | 12GB 安全側 |
| `train_v4_large.yaml` | v4-Large | 24GB 推奨（12GB は厳しい） |
| `train_v5_small_vram8.yaml` | v5-Small | 8GB（スモークテスト用。全量学習は不可） |
| `train_v5_small_vram12.yaml` | v5-Small | 12GB（境界的。OOM なら LoRA へ） |
| `train_v5_small_vram16.yaml` | v5-Small | 16GB（batch=1・activation 保守化。GPU をほぼ空ける前提） |
| `train_v5_small_tiny.yaml` | v5-Small | 検証用ミニマム（tests/ が参照） |

VRAM tier の数字は実測ログに基づく。**教訓（2026-12-10 15:33 実測,
logs/train_20261210_153321.log）**: デスクトップ等が VRAM を ≈5.5GiB 使った状態で
学習を開始すると、静的下限 ≈ 11GiB が収まらず全面的にシステムRAMへ漏れて
28〜39s/step に減速した。全量学習は GPU をほぼ空けたときだけ成立し、
日常運用では LoRA 学習を使うこと。学習後にログの `resources=` 行
（`--resource-logging`、GUI では既定で有効）の `proc_cuda peak` が
`device_free` を下回っていれば RAM 漏れは無い。

v5 Small の全量学習は fp32 保持の weight+grad+optimizer state だけで
静的下限 ≈ 11GiB。8GB GPU では全量学習は原理的に不可能で、
LoRA 学習を使う（下記）。

## LoRA学習タブ用（lora_*.yaml）

トップレベルに `lora:` セクションを持つファイル（`train_*.yaml` の
`train.lora_*` とは別系統）。ベースモデルは UI で選択する。

| ファイル | ベース世代 | 想定VRAM |
|---|---|---|
| `lora_v1.yaml` … `lora_v3_voicedesign.yaml` | v1〜v3 系 | 12GB 安全側 |
| `lora_v4_small.yaml` / `lora_v4_large.yaml` | v4 系 | 12GB（large は batch 2 + grad_checkpoint） |
| `lora_v5_small_vram8.yaml` / `..._vram12.yaml` / `..._vram16.yaml` | v5-Small | batch 1 / 2 / 4（15:36 実測で batch 8 は収まるため、速度不足を感じたら増やす） |

`target_modules: auto` / `modules_to_save: auto` は
`irodori_tts/model_version.py` の世代別既定値に解決される
（v1〜v3: `wq,wk,wv,wo` / v4: 拡散ブロック attention 限定 + Duration Predictor /
v5: 上流の `diffusion_attn` 既定）。

## 調整の記録方法

プリセットの値を変えたら、ファイル冒頭のコメントに
「いつ・どのログの実測で変えたか」を一行残すこと
（例: `train_v5_small_vram16.yaml` の logs/train_20261210_032225.log 参照）。
