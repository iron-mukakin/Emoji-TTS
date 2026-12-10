"""settings. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import json
import sys
import threading

import gradio as gr

from gui_src.paths import (
    DEFAULT_EMOJI_PROMPT_FILE,
    DEFAULT_TAG_PROMPT_FILE,
    DEFAULT_VOICE_PROMPT_FILE,
    GUI_SETTING_DIR,
    GUI_SETTINGS_TEMP,
)

_SETTINGS_LOCK = threading.Lock()

_GUI_SETTINGS: dict = {}

# 絵文字キャプション実行時に使うシステムプロンプトファイルパス
# （⚙️設定タブで更新され、temp設定ファイルに保存される）
_PROMPT_FILES: dict[str, str] = {}

def _load_gui_settings() -> dict:
    """temp設定ファイルを読み込む。不存在・破損時は空設定で起動する。"""
    global _GUI_SETTINGS
    try:
        with open(GUI_SETTINGS_TEMP, encoding="utf-8") as f:
            data = json.load(f)
        _GUI_SETTINGS = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        _GUI_SETTINGS = {}
    _PROMPT_FILES.clear()
    _PROMPT_FILES["emoji"] = str(_GUI_SETTINGS.get("emoji_prompt_file") or DEFAULT_EMOJI_PROMPT_FILE)
    _PROMPT_FILES["voice"] = str(_GUI_SETTINGS.get("voice_prompt_file") or DEFAULT_VOICE_PROMPT_FILE)
    _PROMPT_FILES["tag"]   = str(_GUI_SETTINGS.get("tag_prompt_file") or DEFAULT_TAG_PROMPT_FILE)
    return _GUI_SETTINGS

def _save_gui_settings() -> None:
    """temp設定ファイルへ原子的に書き出す（途中クラッシュでも壊れない）。"""
    with _SETTINGS_LOCK:
        try:
            GUI_SETTING_DIR.mkdir(parents=True, exist_ok=True)
            tmp = GUI_SETTINGS_TEMP.with_name(GUI_SETTINGS_TEMP.name + ".tmp")
            tmp.write_text(
                json.dumps(_GUI_SETTINGS, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
            tmp.replace(GUI_SETTINGS_TEMP)
        except OSError as e:
            print(f"[WARN] GUI一時設定の保存に失敗: {e}", file=sys.stderr)

def _remember_setting(key: str, value) -> None:
    _GUI_SETTINGS[key] = value
    _save_gui_settings()

_PERSIST_TYPES = tuple(
    t for t in (
        getattr(gr, n, None)
        for n in ("Textbox", "Number", "Slider", "Checkbox",
                  "CheckboxGroup", "Radio", "Dropdown")
    ) if t is not None
)

def _persist_key(comp, counters: dict) -> str:
    base = f"{type(comp).__name__}|{comp.label or ''}"
    seq = counters.get(base, 0)
    counters[base] = seq + 1
    return f"{base}|{seq}"

def _choice_values(comp) -> list:
    vals = []
    for ch in (getattr(comp, "choices", None) or []):
        vals.append(ch[1] if isinstance(ch, (tuple, list)) else ch)
    return vals

def _value_acceptable(comp, val) -> bool:
    if isinstance(comp, gr.Checkbox):
        return isinstance(val, bool)
    if isinstance(comp, (gr.Number, gr.Slider)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        if isinstance(comp, gr.Slider):
            return comp.minimum <= float(val) <= comp.maximum
        return True
    if isinstance(comp, gr.CheckboxGroup):
        return isinstance(val, list) and all(
            isinstance(v, str) and v in _choice_values(comp) for v in val
        )
    if isinstance(comp, (gr.Radio, gr.Dropdown)):
        if getattr(comp, "multiselect", False):
            return isinstance(val, list) and all(
                isinstance(v, str) and (
                    getattr(comp, "allow_custom_value", False) or v in _choice_values(comp)
                ) for v in val
            )
        if not isinstance(val, str):
            return False
        return bool(getattr(comp, "allow_custom_value", False)) or val in _choice_values(comp)
    if isinstance(comp, gr.Textbox):
        return isinstance(val, str)
    return False

def _iter_persistable(demo: gr.Blocks):
    """値を保存・復元対象にすべき入力コンポーネントを生成順に走査する。
    interactive=False（ログ等の出力専用）は対象外。"""
    counters: dict = {}
    for comp in demo.blocks.values():
        if not isinstance(comp, _PERSIST_TYPES) or comp.interactive is False:
            continue
        yield comp, _persist_key(comp, counters)

def _restore_component_values(demo: gr.Blocks) -> int:
    """launch前に、保存された値をコンポーネントの初期値として書き戻す。"""
    data = _GUI_SETTINGS.get("components")
    if not isinstance(data, dict):
        return 0
    restored = 0
    for comp, key in _iter_persistable(demo):
        if key not in data or data[key] is None:
            continue
        try:
            if not _value_acceptable(comp, data[key]):
                continue
            comp.value = data[key]
            restored += 1
        except Exception:
            continue
    return restored

def _attach_value_persistence(demo: gr.Blocks) -> int:
    """ユーザーが入力値を変えたとき temp設定ファイルへ保存するイベントを張る。
    ※ .change() は Blocks コンテキスト内でしか呼べないため with demo: で包む。"""
    attached = 0
    with demo:
        for comp, key in _iter_persistable(demo):
            def _handler(val, _key=key):
                _GUI_SETTINGS.setdefault("components", {})[_key] = val
                _save_gui_settings()
            try:
                comp.change(_handler, inputs=[comp], outputs=None)
                attached += 1
            except Exception as e:
                print(f"[WARN] 値保存イベントの登録に失敗({type(comp).__name__}): {e}",
                      file=sys.stderr)
    return attached
