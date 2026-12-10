"""Irodori-TTS Gradio GUI パッケージ。

gradio_app.py (旧) を機能単位へ分割したもの。
- app.py        … build_ui / main（GUI 本体・エントリーポイント）
- ui/           … タブ別の UI 構築（レイアウトは原文そのまま）
- それ以外      … 各タブのバックエンド処理（コマンド生成・プロセス管理・スキャン等）

起動はリポジトリ直下の gradio_app.py（薄いランチャー）経由: `uv run python gradio_app.py`
"""
