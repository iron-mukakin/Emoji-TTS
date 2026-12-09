# バージョン管理台帳（フォーク版 Irodori-TTS）

この文書はフォーク独自のリポジトリ管理用で、上流 Irodori-TTS の版数とは別系統です。

- **現在のフォーク版: v2.60**（2026-12-10、v5 学習の速度・メモリ診断ログと小規模テンプレート config 追加）
- 版数の単一定義源: `irodori_tts/model_version.py` の `FORK_VERSION`
- 表示箇所: Gradio ヘッダー・⚙️設定タブの環境情報、`infer.py` / `train.py` / `lora_train.py` / `prepare_manifest.py` / GUI 起動時のコンソール表記

## 管理規則

- フォーク開始地点（git 履歴の最初のコミット `64a73ba`）を **v1.00** とする。
- 増分はコミット（同一目的の一連コミットは1項目にまとめる）ごとに加算し、表の最終行が現在の版数になる。

| 区分 | 増分 |
|---|---|
| 微調整・バグ修正・README | +0.01（最小粒度。同一目的の複数コミットは1項目にまとめ、大きくても +0.02 まで） |
| オリジナル（上流）側の機能追随 | +0.05 |
| オリジナルに無い新機能の追加 | +0.06〜0.1（変更箇所の多さに応じて） |

> 2026-12-09 改訂: 旧規則（微調整 +0.01〜0.02 / 追随 +0.5 / 新機能 +0.6〜1.0）では
> 増分が大きすぎたため 1/10 スケールへ改訂し、履歴全体を再採番した。
> 当面は v10.0 を超えない運用とする。

更新手順: 作業完了時にこの表へ行を追加 → `FORK_VERSION` を同じ値へ更新 → 一緒にコミットする。

## 上流との対応

| フォーク版 | 追随した上流の基準 |
|---|---|
| 〜 v1.77 まで | 上流 v4.1 世代（`開発用ファイル/upstream_ref/` に snapshot） |
| v2.20（v5対応 1/6〜） | 上流 **v5 Small**（upstream `2cb61fb` "Release Irodori-TTS v5 Small"） |

モデル世代（v1〜v5）の判別は checkpoints に埋め込まれた config から自動で行い、
v5 は上流由来の `irodori_tts/` コア、v1〜v4 は `irodori_tts/legacy_v4/` を使う（フォーク拡張）。

## 台帳

| フォーク版 | commit | 日付 | 内容 | 区分 | 増分 |
|---|---|---|---|---|---|
| **1.00** | `64a73ba` | 2026-03-02 | first commit（フォーク開始地点） | — | — |
| 1.01 | `79c5df2` `0ac2df4` `f02cfa4` `e7630e2` | 2026-03-02〜03 | フォルダ整理・メッセージ微調整・未実装データ混入修正（2回） | 微調整 | +0.01 |
| 1.07 | `62d7238` | 2026-03-04 | lora_train 実装 | 新機能 | +0.06 |
| 1.08 | `ad67454` | 2026-03-05 | 実行ログ表示修正とエラー対策 | 修正 | +0.01 |
| 1.14 | `5954759` | 2026-03-05 | 推論タブ改修・感情スライダー・Num Candidates 実装 | 新機能 | +0.06 |
| 1.15 | `31bdec1` | 2026-03-05 | README 更新 | 微調整 | +0.01 |
| 1.21 | `dc4e15b` | 2026-03-06 | 推論タブに speaker 機能追加 | 新機能 | +0.06 |
| 1.26 | `efbfe42` | 2026-03-26 | model_v2 対応 | 追随 | +0.05 |
| 1.27 | `57d54f3` `9ceb12d` | 2026-03-27〜28 | LoRA 学習不具合修正・v1・v2 モデル対応（bag fix） | 修正 | +0.01 |
| 1.33 | `21b0b74` | 2026-03-28 | 改行分割生成オプション追加 | 新機能 | +0.06 |
| 1.39 | `76b9de8` | 2026-03-29 | lora_merge 実装 | 新機能 | +0.06 |
| 1.44 | `6aa81e1` | 2026-04-04 | v2-VoiceDesign 対応 | 追随 | +0.05 |
| 1.45 | `19671d6` | 2026-04-07 | dataset_tool 仮復旧 fix | 修正 | +0.01 |
| 1.55 | `107ce25` `ccd733d` | 2026-04-08 | 音声分析キャプション（VoiceDesign）実装 | 大規模新機能 | +0.1 |
| 1.56 | `c081afa` | 2026-05-11 | 報告の API バグ修正 | 修正 | +0.01 |
| 1.61 | `0054e8b`〜`c1b25e9`（5件） | 2026-05-13〜16 | モデル v3 対応（推論→学習→LoRA→マージ2種）、フォルダ構成変更 | 追随 | +0.05 |
| 1.63 | `57e1e00` | 2026-05-17 | 推論の機能低下修正 | 修正 | +0.02 |
| 1.64 | `8be6969` | 2026-05-28 | LoRA 学習の full 保存・学習曲線表示バグ修正 | 修正 | +0.01 |
| 1.66 | `d4b3781` `a4c261a` | 2026-05-28 | convert_lora_checkpoint のバグ潰し | 修正 | +0.02 |
| 1.68 | `1d83096` | 2026-05-29 | EMA 出力で学習内容が激減する不具合修正 | 修正 | +0.02 |
| 1.73 | `5c75c99` `9ec139a` | 2026-08-02〜03 | v4・v3-VoiceDesign の推論・学習対応 | 追随 | +0.05 |
| 1.78 | `244df7b`〜`d152afb`（7件） | 2026-10-14 | v4.1 対応完了（モデルバージョン自動判別、MeanFlow 蒸留、muon 対応、移植1/5〜5/5） | 追随 | +0.05 |
| 1.83 | `1235b9f` | 2026-10-15 | 推論挙動を上流 v4.1 に整合（複数参照連結・動的LoRA・xpu 等） | 追随 | +0.05 |
| 1.84 | `b0bfc92` | 2026-10-15 | lora_train に grad-ckpt store-every CLI 追加 | 微調整 | +0.01 |
| 1.89 | `f2c8a17` | 2026-10-15 | Gradio 推論に上流 v4.1 機能移植（絵文字パレット・複数参照・タイムスケジュール） | 追随 | +0.05 |
| 1.95 | `5ac46b3` | 2026-10-16 | Windows 環境再構築（install.bat・uv・Python自動選択・torch/CUDA張替） | 新機能 | +0.06 |
| 2.03 | `b709f76` | 2026-10-16 | データセット作成タブ刷新（版数別 manifest 列構成・caption 源選択・ガードレール） | 大規模新機能 | +0.08 |
| 2.08 | `b664cd1` | 2026-10-16 | モデル量子化タブ追加（上流 quantize_checkpoint 移植＋VRAM 見積もり） | 追随 | +0.05 |
| 2.14 | `399ccae` | 2026-10-16 | GUI 設定基盤 gui_setting/（システムプロンプト外部化・環境情報・テーマ・入力値復元） | 新機能 | +0.06 |
| 2.15 | `c1ff07a` | 2026-10-16 | torch 2.10.0 / torchao 0.16.0 非互換修正 | 修正 | +0.01 |
| **2.20** | 作業ツリー（v5対応 1/6） | 2026-12-09 | v5対応(1/6): v4.1コアの legacy_v4 分離・上流 v5 コア導入・推論ディスパッチ（infer.py・Gradio）・上流テスト移植・v5タグヘルパー・install.bat 更新・版数管理導入 | 追随 | +0.05 |
| **2.25** | 作業ツリー（v5対応 2/6） | 2026-12-09 | v5対応(2/6): train.py 入口に世代ディスパッチ（v5→上流学習パイプライン、v1〜v4・未判定→レガシー実装のまま）、上流 train.py 本文を irodori_tts/training/entry.py として採用、上流 v5 学習 config 5本 adoption、ディスパッチテスト追加、上流 end-to-end 学習テストの派生移植（変換・推論ステップは 4/6 まで除外、CPU DDP は Windows 環境で skip） | 追随 | +0.05 |
| **2.30** | 作業ツリー（v5対応 3/6） | 2026-12-09 | v5対応(3/6): lora_train.py に v5 base ディスパッチ（メタデータ軽量判別→v5は上流 irodori_tts.lora.apply_lora 経路、v1〜v4は従来経路のまま）、model_version v5既定を上流プリセット名 diffusion_attn/auto に、v5駆動 _run_v5_lora_training（上流 config_checks/data/model_setup/optim 利用、保存契約・EMA・early stopping・メトリクスログはフォーク共通）、--resume-lora は _full の trainer_state.pt から継続、convert_lora_checkpoint の ema_shadow 新形式読込、テスト tests/test_lora_v5.py 追加 | 追随 | +0.05 |
| **2.35** | 作業ツリー（v5対応 4/6） | 2026-12-09 | v5対応(4/6): merge.py に v5 部分マージ グループ表（text_backbone/caption/style/prefix/duration 追加、text/speaker 等は v4 共通名維持）と model_config・キーからの表選択、チェックポイント世代共通読込 _read_checkpoint_meta、v5 形式保存 save_merged_v5（config_json+text_encoder_config_json・tokenizer/ 同梱）、世代違い（v5↔v1〜v4）の明示拒否、blocks.* 条件キーの判定をモジュールパス基準に修正（旧実装では .weight 付きキーに一度も一致せず、v4 の text/speaker 分担が文書通り効ようになる）。lora_merge.py はアダプタ世代判定（_full の trainer_state.pt model_config→v5 固有キー）と世代違い拒否・v5 表使用で対応。convert_checkpoint_to_safetensors.py は上流 v5 版（.pt/LoRAアダプタ焼込み+tokenizer同梱）を採用し、v1〜v4 の .pt は irodori_tts/legacy_v4/convert_checkpoint_to_safetensors.py（旧実装移設・挙動不変）へ振り分け。テスト: tests/test_merge_v5.py 追加、test_training_v5_e2e.py に変換・推論ステップ復元（DDP はそのブロックのみ条件実行化） | 追随 | +0.05 |
| **2.40** | 作業ツリー（v5対応 5/6） | 2026-12-09 | v5対応(5/6): ルート quantize_checkpoint.py を上流 v5 版として追加（torchao 量子化。世代判定し v1〜v4 入力は irodori_tts/legacy_v4/quantize_checkpoint.py の旧経路へ振り分け、旧CLIも維持）。Gradio 量子化タブはディスパッチ入口へ接続し、実行結果にモデル世代と量子化経路を表示。スピーカー登録 _run_create_speaker は選択チェックポイントの世代に対応するランタイムキャッシュ（v5/legacy_v4 は独立）を参照するよう修正、ModelConfig からの世代判定に prefix_dim を反映（v5 ラベル表示）。Speaker Inversion は形式共通のため説明表示を v4系・v5 対応へ更新（推論側の ref_embed 接続は 1/6 済み）。テスト: tests/test_quantize_v5.py 追加（世代判定・legacy 委譲・tiny v5 の実量子化→推論読み込み往復） | 追随 | +0.05 |
| **2.45** | 作業ツリー（v5対応 6/6） | 2026-12-09 | v5対応(6/6): README.md / README_ja.md を v5 実装状況へ全面更新（v5 機能一覧・モデル対応表に v5-Small 行・v5 アーキテクチャ節・推論パラメータの共通/v5固有/レガシー固有分離・v5 推論・学習例（マニフェスト追補手順）・Gradio タブ記述の現状化・プロジェクト構成の現状化・ドキュメント索引）。上流 docs/parameters.md・docs/training.md を同梱し冒頭にフォーク版注記（prepare_manifest に model_v5 モード無し・train.py 世代ディスパッチ・EMA 等はレガシー経路専用）。docs/EMOJI_ANNOTATIONS.md に適用範囲注記（v1〜v4 専用・v5 はインラインタグ）。開発用ファイル の one-shot ヘルパ 6件を整理削除 | 追随（仕上げ） | +0.05 |
| **2.51** | 作業ツリー（v5対応 7/7） | 2026-12-09 | v5対応(7/7): データセットツールの v5 caption 対応。dataset_tools.py: マニフェスト列仕様に v5（speaker+voice_captions/style_captions）追加とガードレール、emoji_caption の --tag-caption/--tag-prompt-file（音響特徴のみから voice/style caption を生成する音声分析工程。text 列は不変、失败時は既存値維持）、tkinter GUI に対象モデルバージョン・caption生成チェック。gui_setting/system_prompt_tag.txt 新規（VOICE:/STYLE: 2行出力・音響特徴根拠のルール）と gui_setting/README 更新。prepare_manifest.py: --mode model_v5（v5 コア irodori_tts.codec.DACVAECodec。未指定は従来経路不変）、--voice-caption-column/--style-caption-column（セル値は  plaintext=単一caption / JSON配列=複数 / 空=caption無し、不正行は skip）。Gradio: Dataset作成タブのバージョン選択に v5（列連動・caption工程自動有効化・CSV限定チェック）、Prepare Manifest タブに model_v5 モード（標準列名または「voice列,style列」指定・列事前検証）、⚙️設定タブに tag プロンプトファイル。docs/training.md・docs/parameters.md・両 README の model_v5 記述を現状化。テスト: tests/test_dataset_v5.py・tests/test_gradio_v5_wiring.py（計38件・オフライン） | 新機能 | +0.06 |
| **2.53** | 作業ツリー（v5対応 7/7 拡張） | 2026-12-09 | v5データセット生成の拡張（docs/v5 アノテーション仕様書.txt 準拠）。dataset_tools.py: タグcaption応答を JSON 契約（transcript/voice_captions/style_captions/warnings/needs_review）で解析（Markdown フェンス・前後散文許容、旧 VOICE:/STYLE: 2行形式はフォールバック）、voice/style は日英2〜4候補を保持（重複除去・上限4件・1件200字）、CSVセルは 空=無し/平文=単一/JSON配列=複数 で prepare_manifest と往復、text 列へインラインタグ挿入提案（_validated_tagged_text ガード: タグ除去で原文復元・scoped tags は公式7種のみ対応で採用、否则原文維持）。gui_setting/system_prompt_tag.txt を仕様書準拠へ刷新（音響特徴量根拠・禁止推測・日英複数候補・JSON出力）。Gradio: タブ順を 推論→Dataset作成→Prepare Manifest→…へ変更、v5 選択時に絵文字caption UI を隠し「インラインタグcaption」パネル（tc_*）を表示する版数連動を _ds_version_ui_updates として抽出。両 README のタブ節をUI順へ並替・番号修正・v5 tag caption 記述更新、gui_setting/README 更新。環境修正: tests/test_training_v5_e2e.py の subprocess 読取を UTF-8 明示（PYTHONUTF8 強制に対し親が cp932 復号で失敗）、convert_lora_checkpoint.py の sys.stdout 書換を import 副作用から main() 内へ移動（テストプロセスの stdout 閉鎖事故防止）。テスト: test_dataset_v5.py / test_gradio_v5_wiring.py 拡張（計59件）、全体 119 passed | 微調整（拡張） | +0.02 |
| **2.54** | 作業ツリー | 2026-12-09 | Prepare Manifest の v5 実運用修正と実行ログ改善。prepare_manifest.py: `--audio-column auto`（Dataset作成タブからの未設定センチネル）を Audio 特徴列の自動検出として解決（従来は「auto」という列名を探して ValueError。v5 metadata.csv 使用時に顕在化）。dataset_tools.py: LLM呼び出し共通の _llm_create_with_progress（送信行・15秒間隔の経過時間付きハートビット・応答経過時間。_call_llm_emoji / _call_llm_voice_caption / _call_llm_tags の3経路に適用）、スライス・キャプション・絵文字captionの完了ログと Whisper モデル読込に所要時間追加。Gradio: dataset・絵文字caption・manifest・train 各 subprocess に PYTHONUNBUFFERED=1（stdout パイプのブロックバッファのせいで実行中ログがリアルタイムに出ず、LM Studio 動作中に本アプリのログが無音になる原因）。実機確認: my_dataset（v5列）で prepare_manifest model_v5 が 11/11 生成、emoji_caption --tag-caption の進行ログ | 修正 | +0.01 |
| **2.55** | 作業ツリー | 2026-12-09 | Prepare Manifest v5 の caption列要求修正（「caption列が足りない」エラーの直接原因）。上流契約（irodori_tts/dataset.py）で voice/style caption列は任意（列無し=条件無し学習）なのに、Gradio 側に余計な要求が残っていた。gradio_app.py: `_build_manifest_command` model_v5 で標準列名 voice_captions/style_captions を無条件に渡さず、ローカルメタデータのヘッダーを読める場合は存在する列のみ渡す（HF等読めない場合は従来どおり両方渡し後段検証へ委ねる）。`_validate_local_meta_columns` の「v5 caption列 … がメタデータに存在しません」必須チェックを削除、Caption欄の「voice列,style列」形式は連結名のまま単一列照合する誤判定があったため v5 ではカンマ分割して各列を検証するよう修正。model_v5 ステータス案内に「列が無い場合は caption 無し（条件無し）で学習」を追記。テスト: test_gradio_v5_wiring.py へ標準列無し=フラグ渡さない/一部列のみ=存在する物だけ/カンマ形式=2列として検証/HFは従来動作 の5件追加（計64件）、全体 124 passed。実機確認: caption列フラグ無しで prepare_manifest model_v5 が 11/11 生成（manifest に caption キー無し） | 修正 | +0.01 |
| **2.56** | 作業ツリー | 2026-12-10 | v5 学習・LoRA 学習の失敗修正と PM タブ v5 の Caption 列欄廃止。(1) LoRA 学習失敗の原因: v5 推論 safetensors の config_json は model config と推論設定（max_text_len/max_voice_len/max_style_len/ref_max_seconds/sampling）を平坦に混ぜた表記で、公式チェックポイントを read_v5_model_config の严格チェック（_V5_FIELDS 部分集合）が拒否していた。lora_train.py `_resolve_v5_lora_base` で上流と同じ checkpoint.split_export_config を適用し model 部分のみ渡す。(2) train.py 失敗の原因: Gradio `_start_train` の tmp config が model セクション一式を UI 既定 {text_heads,...} で上書きし世代判定が「未判定」→レガシー経路に落ちていた上、レガシーの fixed_target_latent_steps:0 が ValueError。gradio_app.py: `_detect_train_generation` 追加（train.py と同じ classify_model_version）。v5 時は model/sampling を設定ファイルのまま保持し train のみ v5 TrainConfig キーに限定して UI 上書き。レガシーは 0→None 正規化。`_build_train_command` は v5 で上流 CLI に無い --metrics-log-dir/--early-stopping*/--ema-decay/--save-full/--attention-backend を渡さない。(3) PM タブ: model_v5 で Caption 列名欄を非表示（v5 に単一 caption 列は無い）、`_build_manifest_command` v5 は caption_col を完全に無視し標準列のみ自動検出、`_validate_local_meta_columns` v5 は caption を検証しない（古い値が残っても止めない）、列名自動取得時に v5 caption 列欠落を警告表示（実行は継続）、prepare_manifest.py も model_v5 で caption 列無し時に警告出力后続行。既知の制限: v5 full 学習は上流 CLI に --metrics-log-dir が無く GUI のライブメトリクス非表示（ログは step= 形式で従来と同じregexで読める）。v5 で EMA・早期終了・Full保存オプションは無視。テスト: test_gradio_v5_wiring.py を新契約へ更新（古い caption 値でもフラグ渡さない/検証非ブロッキング）+ 学習タブ 5 件追加（世代判定・v5 コマンド形・レガシーフラグ保持・tmp config v5 マージ・fixed_target 0 正規化）。pytest tests 全体 128 passed + 102 subtests。実機確認: v5 mini config で train.py 3 step 完走（v5 パイプラインディスパッチ確認）、v5-Small base で LoRA 2 step 完走・lora_checkpoint_final_ema 保存、read_v5_model_config が公式 checkpoint を読込 | 修正 | +0.01 |
| **2.57** | 作業ツリー | 2026-12-10 | 学習タブの v5 判定を base checkpoint からも行う修正（「まだレガシー判定に落ちる」の直接原因）。v2.56 の世代判定は設定 YAML の model セクションのみを見ており、GUI 既定・レガシー設定ファイルで resume 先に v5 checkpoint(.pt) を選ぶと「未判定→レガシー」に落ちて checkpoint model_config の Unknown keys ValueError になっていた。gradio_app.py: `_read_v5_base_model_config` 追加（LoRA タブと同じ _read_base_version_metadata で軽量読込→classify→split_export_config）。`_detect_train_generation(config_path, base_checkpoint)` は設定ファイルに続いて base checkpoint でも判定し、base が v5 のときは tmp config の model を checkpoint の model_config から構成、train は v5 TrainConfig キーに限定して UI 値反映（コマンド生成・プレビュー呼び出しも base_checkpoint 引数付き）。resume 状態の一致: 上流 restore_resume_state は checkpoint 保存時の sampling・length_repeat との一致を要求（不一致=Resume sampling configuration mismatch）、dataloader_state の復元は保存時の num_workers/dataloader_persistent_workers/dataloader_prefetch_factor 構成でないと StatefulDataLoader が「State doesn't contain key '_num_yielded'」で落ちる。`_read_v5_resume_train_state` で checkpoint 側の値を読み tmp config にミラー（.pt resume 時、UI 値より優先）。テスト: 5 件追加（base model config 分離・base からの世代判定と v5 コマンド形・tmp config v5 マージ・resume 状態抽出と tmp config ミラー）、test_gradio_v5_wiring.py 29 passed。pytest tests 全体 133 passed + 102 subtests。実機確認: GUI と同じ _start_train 経路（設定ファイル=レガシー + resume=v5 学習 checkpoint）で train.py が v5-Small にディスパッチし「Resumed from step=3 / Restored dataloader state」→ step 5 完走 EXIT 0 | 修正 | +0.01 |
| **2.58** | 作業ツリー | 2026-12-10 | 学習タブ v5 の Duration Predictor 検証エラー修正（logs/train_20261210_0132*.log の ValueError: train_mode='rf' … set model.use_duration_predictor=false）。v2.57 で base checkpoint から model セクションを構成するようにしたが、公式 v5-Small checkpoint の model config は DP 付き（use_duration_predictor=true）で、上流 config_checks._check_duration はフル学習 train_mode='rf'（学習タブの既定・CLI フラグなし）で false を要求する。gradio_app.py `_start_train`: (1) 非 .pt（推論 safetensors 初期化=--init-checkpoint）で model を checkpoint から使う場合 use_duration_predictor=false に正規化（DP 重みは checkpoint_init の initialization_audit に discarded として記録され破棄。実測 copied=990 fresh=0 discarded=37）。(2) 学習 checkpoint(.pt) resume は逆に model セクションと train_mode を checkpoint 側へ揃える（restore_resume_state / load_state_dict strict=True 上、train_mode と DP の組合せ検証と直結。duration_only 継続も成立）。`_read_v5_resume_train_state` のミラー対象に train_mode を追加。テスト: DP 正規化・.pt resume の model/train_mode ミラー・duration_only 継続 の検証を更新・追加（test_gradio_v5_wiring.py 30 passed）、pytest tests 全体 134 passed + 102 subtests。実機確認: 公式 v5-Small safetensors を --init-checkpoint とする GUI 実経路（_start_train→train.py、レガシー設定ファイル）で v5-Small ディスパッチ→step 1 完走 EXIT 0、既存 .pt resume e2e（step 3→5）も回帰なし | 修正 | +0.01 |
| **2.59** | 作業ツリー | 2026-12-10 | 学習タブ v5 の W&B 誤起動ガード（logs/train_20261210_020345.log の wandb UsageError: No API key configured の原因調査）。v5 上流の train.wandb_enabled は本物の W&B 起動で、init_wandb は wandb_mode 既定 online でログインを要求する（未ログインだと run_training 冒頭で UsageError）。一方 GUI の「ローカルメトリクスログを有効化」チェック（t_wandb_enabled）はレガシー train.py の metrics JSONL を意味付けに使った欄で、v5 パイプラインにはその出力自体が無い（意味の取り違えで誤起動していた）。gradio_app.py `_start_train`: is_v5_run 時に effective な wandb_project が空白なら tmp config の train.wandb_enabled=false へ正規化（プロジェクト名を明示したときは本物の W&B として有効のまま、その場合は wandb login が必要）。GUI のライブメトリクスは v5 ではログの step= 行解析経路で動作（v2.56 台帳の既知の制限どおり）。テスト: _ui_cfg_values に overrides 追加、プロジェクト無し=無効化/有り=有効維持 の 2 件追加（test_gradio_v5_wiring.py 32 passed）、pytest tests 全体 136 passed + 102 subtests。実機確認: 「ローカルメトリクスログ」ON+プロジェクト無しの GUI 実経路（_start_train→train.py、公式 v5-Small safetensors 初期化）で tmp config が wandb_enabled: false になり step 1 完走 EXIT 0 | 修正 | +0.01 |
| **2.60** | 作業ツリー | 2026-12-10 | v5 学習の速度・メモリ診断基盤と小規模テンプレート。背景: logs/train_20260210_022340.log の 16〜20s/step 調査で、フル学習の静的 VRAM 需要（〜9億パラメータの fp32 重み+勾配+optimizer 状態）が 16GB を超え WDDM のシステム RAM フォールバックが起きている疑い。実行検証はユーザー方針（メモリオーバーのため学習テスト禁止）により未実施。configs/train_v5_small_tiny.yaml 新規（数ステップの診断・スモーク用: max_steps=10・warmup 2・log_every=1・save_every=0・valid 無し・gradient_checkpointing true・num_workers=2。GUI 学習タブで選ぶ場合は UI 側も最大ステップ等を小さい値に揃える旨のコメント）。irodori_tts/training/resource_logging.py 新規（デバイス全体の VRAM used/free と自プロセス CUDA alloc/reserved/peak、プロセス RSS とシステム RAM を psutil→WinAPI→/proc の順で最善努力取得、失敗時 None で学習ループに例外を伝播しない）。irodori_tts/training/loop.py 統合: resources start/final 行（total/trainable パラメータ数・実効バッチ・精度・スナップショット）、log_every ごとの resources=・timings= 行（データ待ち平均+forward/backward/optimizer 内訳。device sync はログ対象ステップのみ挿入）。GUI ライブメトリクスは step= と loss= を同時に行く行のみ読むため新行は影響なし（ガードテストで担保）。テスト: tests/test_resource_logging.py 新規（オフライン・学習実行無し: param_counts・CPU で gpu_snapshot=None・system_snapshot・フォーマット内容・GUI フィルタ不変量・テンプレートの v5 判定と load_run_config/validate_run_config 通過）。検証実施分: py_compile・gradio_app パース・テンプレート config の load_run_config+validate_run_config warning 0・プローブ関数の単独動作（CPU）。学習実行の検証は未実施（ユーザー実行） | 微調整 | +0.02 |

（なし。v5対応 1/6〜7/7 とその拡張は完了。予定は作業内容に応じて台帳で再調整する。ルールは上記の表に従う。）
