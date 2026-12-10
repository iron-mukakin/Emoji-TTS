"""Gradio GUI 起動用ランチャー（実体は gui_src/ パッケージ）。

起動: uv run python gradio_app.py [--server-name ... --server-port ...]
"""

from gui_src.app import build_ui, main  # noqa: F401  (後方互換のため再エクスポート)

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
