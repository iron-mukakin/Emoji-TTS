# gui_src/ — Gradio GUI 実装パッケージ

旧 `gradio_app.py`（7,158 行）を機能単位へ機械分割したもの。
**挙動は分割前と同じ**にする（レイアウト・文言・配線・コマンド生成は原文のまま）。

起動はリポジトリ直下の薄いランチャー経由（`start.bat` から従来どおり）:

```
uv run python gradio_app.py
```

## 構成

| モジュール | 内容 |
|---|---|
| `app.py` | `build_ui()`（共通ヘッダ + タブ合成）と `main()`（サーバー起動） |
| `ui/` | タブ10個それぞれの `build_*_tab()`。レイアウト・gr.Tab 内の配線のみ |
| `paths.py` | `BASE_DIR`（= リポジトリルート, `parents[1]`）・各種ディレクトリ定数・既定値 |
| `scanners.py` / `speakers.py` | チェックポイント・データセット・話者の一覧スキャン |
| `runtime.py` | 推論ランタイムの解決・既定モデル展開・既定モデル生成 |
| `generation.py` | 推論タブの生成処理（サブプロセス管理を含む） |
| `manifest_tab.py` / `train_tab.py` / `dataset_tab.py` / `lora_tab.py` / `merge_tab.py` / `quantize_tab.py` | 各タブのバックエンド（コマンド生成・検証・進捗読み取り） |
| `settings.py` | temp 設定（`gui_setting/gui_settings_temp.json`）の読み書き・入力値復元/永続化 |
| `env_report.py` / `theme.py` / `tag_helpers.py` | 環境情報レポート、テーマ JS、タグ補完ヘルパ |
| `utils.py` | 共通ユーティリティ |
| `mani_gui.py` | 旧来の Manifest Generator 簡易GUI（`mani_gui.py` ランチャーが呼ぶ） |

## 分割時の约束（作業规则）

- タブ间の「共有変数」は実際には無く、各タブブロックは自己完結している（ヘッダ断片は
  必要に応じて各ビルダーへ複製済み）。
- モジュール可変状態（`_TRAIN_PROC`, `_DS_PROC`, `_LORA_TRAIN_PROC`, `_active_proc`,
  `_GUI_SETTINGS` など）は**所有者モジュール1つ**に置き、跨ぎ参照は `module.attr` を経由する。
  テスト等で張替える場合は所有者モジュールの属性を張替えること。
- GUI から起動するサブプロセスは引き続きリポジトリ直下の `train.py` / `lora_train.py` /
  `dataset_tools.py`（`str(BASE_DIR / ...)`）。これら本体はパッケージ化していない。
- 循環 import は無い（feature → ui の一方向）。

## 検証手段（学習・サーバー起動を使わないもの）

```
uv run python -c "import gui_src.app as a; a.build_ui()"          # UI構築スモーク
uv run pytest tests/test_gradio_v5_wiring.py tests/test_presets.py # GUI配線の単体テスト
uv run ruff check gui_src
```

分割そのものは AST ベースの生成器で再現できる: `.opencode/scratch/split_gui.py --write`
（再生成すると gui_src/ の手編集は失われる）。
