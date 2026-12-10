"""theme. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

from gui_src import settings

_THEME_MODE_CHOICES = {"システム準拠": "system", "ダーク": "dark", "ライト": "light"}

_THEME_JS = """
function() {
    window.__irodoriThemeMap = {'システム準拠': 'system', 'ダーク': 'dark', 'ライト': 'light'};
    window.__irodoriApplyTheme = function(mode) {
        var mq = window.matchMedia('(prefers-color-scheme: dark)');
        var dark;
        if (mode === 'dark') dark = true;
        else if (mode === 'light') dark = false;
        else dark = mq.matches;
        document.body.classList.toggle('dark', dark);
    };
    window.__irodoriApplyTheme('__THEME_MODE__');
}
"""

def _theme_mode_key() -> str:
    return _THEME_MODE_CHOICES.get(str(settings._GUI_SETTINGS.get("theme_mode")), "system")

def _theme_js() -> str:
    return _THEME_JS.replace("__THEME_MODE__", _theme_mode_key())
