"""tag_helpers. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from gui_src.paths import BASE_DIR

# v5で有効なスコープタグ（上流 gradio_app.py SCOPED_TAGS と同一）
SCOPED_TAGS = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")

TEXT_ELEM_ID = "irodori-text-input"

TAG_HELPER_CSS = """
.tag-helper { gap: 4px !important; flex-wrap: wrap; }
.tag-helper button { flex: 0 0 auto !important; min-width: 0 !important; }
.tag-suggestions {
  position: absolute; z-index: 1000; display: none; min-width: 220px; max-width: 480px;
  background: var(--background-fill-primary); color: var(--body-text-color);
  border: 1px solid var(--border-color-primary); border-radius: 6px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2); font-size: 14px; overflow: hidden;
}
.tag-suggestion {
  padding: 4px 10px; cursor: pointer; white-space: nowrap;
  display: flex; justify-content: space-between; gap: 16px; align-items: baseline;
}
.tag-tier { font-size: 11px; padding: 0 6px; border-radius: 8px; border: 1px solid; }
.tag-tier-1 { color: #15803d; }
.tag-tier-2 { color: #1d4ed8; }
.tag-tier-3 { color: #6b7280; }
.dark .tag-tier-1 { color: #4ade80; }
.dark .tag-tier-2 { color: #60a5fa; }
.dark .tag-tier-3 { color: #9ca3af; }
.tag-suggestion.active, .tag-suggestion:hover { background: var(--color-accent-soft); }
"""

# Wraps the selection of the text box in a tag pair, or inserts an empty pair at the caret
# (at the end if the box has no caret). The new text is returned to the text component.
_INSERT_TAG_JS = """
(value) => {
  const [open, close] = %s;
  const box = document.querySelector("#%s textarea");
  const text = box ? box.value : (value ?? "");
  const start = box ? box.selectionStart : text.length;
  const end = box ? box.selectionEnd : text.length;
  const selected = text.slice(start, end);
  const caret = start + open.length + selected.length + (selected ? close.length : 0);
  if (box) {
    setTimeout(() => { box.focus(); box.setSelectionRange(caret, caret); }, 50);
  }
  return text.slice(0, start) + open + selected + close + text.slice(end);
}
"""

def insert_tag_js(open_tag: str, close_tag: str) -> str:
    return _INSERT_TAG_JS % (json.dumps([open_tag, close_tag]), TEXT_ELEM_ID)

# The frequent free-form tag descriptions with their frequency tier (1 is the most common).
TAG_LIST_PATH = BASE_DIR / "docs" / "tags.csv"

TAG_TIER_LABELS = {1: "very common", 2: "common", 3: "less common"}

# Offered right after "[" before anything is typed.
TAG_STARTERS = (
    "pause",
    "soft inhalation",
    "breathy sigh",
    "sharp gasp",
    "soft breathy giggle",
    "calm",
    "cheerful",
    "gentle",
    "serious",
    "playful",
    "flustered",
    "breathy",
)

def load_tag_suggestions(path: Path = TAG_LIST_PATH) -> dict[int, list[str]]:
    """The descriptions suggested inside ``[...]``, by frequency tier; none if the list is
    not there (the page then suggests the scoped tags only).（上流 gradio_app.py と同一）"""
    tiers: dict[int, list[str]] = {tier: [] for tier in TAG_TIER_LABELS}
    if not path.is_file():
        return tiers
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tiers[int(row["tier"])].append(row["tag"])
    return tiers

# Suggestions while typing a tag in the text box. "[" (and a comma inside brackets) suggests
# free-form descriptions, "<" the scoped tags. Up/Down select, Enter or Tab accept, Escape
# closes. The listeners sit on the document because Gradio creates the text box later.
_TAG_AUTOCOMPLETE_JS = r"""
(() => {
  // FREE: descriptions by frequency tier; TIER: the tier of each description.
  const FREE = %(free)s, LABELS = %(labels)s, STARTERS = %(starters)s, SCOPED = %(scoped)s;
  const TIER = new Map();
  for (const [tier, tags] of Object.entries(FREE)) for (const t of tags) TIER.set(t, Number(tier));
  const ALL = [...TIER.keys()];
  const SELECTOR = "#%(elem_id)s textarea", LIMIT = 12;
  let menu = null, shown = [], active = 0, context = null, box = null, accepting = false;

  // What is being typed at the caret: {kind, start, query} or null.
  function findContext(text, caret) {
    const before = text.slice(0, caret);
    const open = before.lastIndexOf("[");
    if (open > before.lastIndexOf("]")) {
      const inner = before.slice(open + 1);
      if (!inner.includes("\n")) {
        const piece = inner.slice(inner.lastIndexOf(",") + 1);
        const query = piece.replace(/^\s+/, "");
        return { kind: "free", start: caret - query.length, query: query.toLowerCase() };
      }
    }
    const tag = before.match(/<(\/?)([a-z]*)$/);
    if (tag) {
      return { kind: tag[1] ? "close" : "open", start: caret - tag[0].length, query: tag[2] };
    }
    return null;
  }

  function candidates(ctx) {
    if (ctx.kind !== "free") return SCOPED.filter((name) => name.startsWith(ctx.query));
    if (!ctx.query) return STARTERS;
    // More common descriptions first, then shorter ones.
    const order = (a, b) =>
      TIER.get(a) - TIER.get(b) || a.length - b.length || (a < b ? -1 : 1);
    const starts = ALL.filter((t) => t.startsWith(ctx.query)).sort(order);
    if (starts.length >= LIMIT) return starts.slice(0, LIMIT);
    const inside = ALL.filter((t) => !t.startsWith(ctx.query) && t.includes(" " + ctx.query));
    return starts.concat(inside.sort(order)).slice(0, LIMIT);
  }

  function label(ctx, item) {
    if (ctx.kind === "free") return item;
    return ctx.kind === "close" ? "</" + item + ">" : "<" + item + ">…</" + item + ">";
  }

  function hide() {
    if (menu) menu.style.display = "none";
    shown = []; context = null;
  }

  function render() {
    if (!menu) {
      menu = document.createElement("div");
      menu.className = "tag-suggestions";
      document.body.appendChild(menu);
    }
    menu.replaceChildren(...shown.map((item, index) => {
      const row = document.createElement("div");
      row.textContent = label(context, item);
      row.className = "tag-suggestion" + (index === active ? " active" : "");
      const tier = context.kind === "free" ? TIER.get(item) : undefined;
      if (tier) {
        const mark = document.createElement("span");
        mark.className = "tag-tier tag-tier-" + tier;
        mark.textContent = LABELS[tier];
        row.appendChild(mark);
      }
      // mousedown, not click: the text box must keep the focus.
      row.addEventListener("mousedown", (event) => { event.preventDefault(); accept(index); });
      return row;
    }));
    const rect = box.getBoundingClientRect();
    menu.style.left = rect.left + window.scrollX + "px";
    menu.style.top = rect.bottom + window.scrollY + 2 + "px";
    menu.style.display = "block";
  }

  function update(target) {
    box = target;
    const caret = box.selectionStart;
    const ctx = caret === box.selectionEnd ? findContext(box.value, caret) : null;
    const found = ctx ? candidates(ctx) : [];
    // Nothing to offer once the typed word is the only match.
    if (!found.length || (found.length === 1 && ctx.kind === "free" && found[0] === ctx.query)) {
      hide();
      return;
    }
    context = ctx; shown = found; active = 0;
    render();
  }

  function accept(index) {
    const item = shown[index], ctx = context, text = box.value, caret = box.selectionStart;
    let inserted, position;
    if (ctx.kind === "free") {
      const closed = /^[^\[\n]*\]/.test(text.slice(caret));
      inserted = item + (closed ? "" : "]");
      position = ctx.start + item.length;
    } else if (ctx.kind === "close") {
      inserted = "</" + item + ">";
      position = ctx.start + inserted.length;
    } else {
      inserted = "<" + item + "></" + item + ">";
      position = ctx.start + item.length + 2;
    }
    box.value = text.slice(0, ctx.start) + inserted + text.slice(caret);
    box.setSelectionRange(position, position);
    hide();
    // Gradio reads the value of the box on its input event; the menu stays closed for it.
    accepting = true;
    box.dispatchEvent(new Event("input", { bubbles: true }));
    accepting = false;
  }

  document.addEventListener("input", (event) => {
    if (accepting) return;
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
  document.addEventListener("keydown", (event) => {
    if (!shown.length || event.isComposing || event.target !== box) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const step = event.key === "ArrowDown" ? 1 : shown.length - 1;
      active = (active + step) %% shown.length;
      render();
    } else if (event.key === "Enter" || event.key === "Tab") {
      accept(active);
    } else if (event.key === "Escape") {
      hide();
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  }, true);
  document.addEventListener("focusout", (event) => { if (event.target === box) hide(); });
  document.addEventListener("click", (event) => {
    if (event.target.matches && event.target.matches(SELECTOR)) update(event.target);
  });
})();
"""

def _tag_autocomplete_js() -> str:
    """launch の js= に連結するタグ補完JS（上流 tag_autocomplete_head のフォーク版。
    ここではscriptタグなしのグローバルJSとして渡す）。"""
    script = _TAG_AUTOCOMPLETE_JS % {
        "free": json.dumps(load_tag_suggestions(), ensure_ascii=False),
        "labels": json.dumps(TAG_TIER_LABELS),
        "starters": json.dumps(list(TAG_STARTERS)),
        "scoped": json.dumps(list(SCOPED_TAGS)),
        "elem_id": TEXT_ELEM_ID,
    }
    # "</" would end the script element early if a tag ever contained it.
    return script.replace("</script", "<\\/script")
