"""dataset_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import gradio as gr

import dataset_tools
from gui_src import settings
from gui_src.paths import DATASET_TOOLS, LOGS_DIR

_DS_LOG_PATH: Path | None = None

_DS_PROC: subprocess.Popen | None = None

_DS_LOG_LOCK = threading.Lock()

# データセット作成タブの引数名（build_ui 側の _ds_all_inputs の順序と一致させること）
_DS_ARG_NAMES = (
    "mode", "input_path", "slice_output",
    "min_sec", "max_sec", "threshold", "min_silence_ms", "speech_pad_ms",
    "target_sr_enabled", "target_sr", "recursive_slice",
    "caption_input", "manifest_output_dir", "manifest_filename",
    "output_format", "whisper_model", "language",
    "model_version", "speaker_id", "caption_spec", "caption_text",
    "recursive_caption", "device", "model_cache_dir", "overwrite_existing",
)

_DS_MODE_SLICE   = "スライスのみ"

_DS_MODE_CAPTION = "キャプションのみ"

_DS_MODE_PIPELINE = "パイプライン（スライス→キャプション）"

# 対象モデルバージョン → manifest列仕様（dataset_tools.MODEL_VERSION_KEYS と対応）
_DS_VERSION_CHOICES = [
    ("v1: テキストのみ（dim128・旧世代）", "v1"),
    ("v2: テキストのみ（dim32・旧世代）", "v2"),
    ("v3: +話者ID列（参照音声学習）", "v3"),
    ("v3-VoiceDesign: +caption列", "v3_voicedesign"),
    ("v4/v4.1: 話者ID+caption列（同時学習・推奨）", "v4"),
    ("v5/v5.1: 話者ID+voice/style caption列（音声分析caption・v5コア）", "v5"),
]

# caption列の内容仕様（プルダウンで選択）
_DS_CAPTION_SPEC_CHOICES = [
    ("音声分析で自動生成（LLM・CSVのみ・v4推奨）", "acoustic"),
    ("固定テキスト（全ファイルへ同一captionを付与）", "fixed"),
    ("文字起こしテキストをそのまま使用", "transcript"),
]

def _ds_wanted_columns(model_version_value: str) -> tuple[bool, bool, bool]:
    """選択されたモデルバージョンから (speaker列, caption列, voice/style caption列) の要否を解決。"""
    cols = dataset_tools.MANIFEST_COLUMNS_FOR_VERSION.get(str(model_version_value).strip(), ())
    return ("speaker" in cols, "caption" in cols, "voice_captions" in cols)

def _ds_version_ui_updates(model_version_value: str, caption_spec: str) -> tuple:
    """Dataset作成タブ: バージョン・caption仕様に合わせた gr.update 群（UI連動の中身）。

    返り値の順序は _ds_version_outputs（ds_version_info を除く）と対応する:
      (speaker_row, caption_row, caption_text,
       ec_accordion, ec_enabled, tc_accordion, tc_enabled)
    v5は絵文字caption不使用のため、絵文字設定を隠してタグcaption設定へ切り替える。
    """
    want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(str(model_version_value or "").strip())
    spec = str(caption_spec or "").strip()
    force_ec = want_caption and spec == "acoustic"
    if want_caption_pair:
        # v5: 絵文字工程は無効化して設定枠を隠す。タグcaptionは必ず使うため自動で有効化
        ec_acc_update = gr.update(visible=False)
        ec_val_update = gr.update(value=False)
        tc_acc_update = gr.update(visible=True, open=True)
        tc_val_update = gr.update(value=True)
    else:
        ec_acc_update = gr.update(visible=True)
        ec_val_update = gr.update(value=True) if force_ec else gr.update()
        tc_acc_update = gr.update(visible=False)
        tc_val_update = gr.update(value=False)
    return (
        gr.update(visible=want_speaker),
        gr.update(visible=want_caption),
        gr.update(visible=want_caption and spec == "fixed"),
        ec_acc_update, ec_val_update,
        tc_acc_update, tc_val_update,
    )

def _ds_manifest_path(kw: dict) -> Path:
    fmt_ext = "csv" if str(kw["output_format"]).strip() == "CSV" else "jsonl"
    return Path(str(kw["manifest_output_dir"]).strip()) / f"{str(kw['manifest_filename']).strip()}.{fmt_ext}"

def _ds_version_info_text(model_version_value: str) -> str:
    """選択中モデルバージョンのmanifest列仕様説明文（UI表示用）。"""
    want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(model_version_value)
    cols = "file_name,text"
    if want_speaker:
        cols += ",speaker"
    if want_caption:
        cols += ",caption"
    if want_caption_pair:
        cols += ",voice_captions,style_captions"
    notes = {
        "v1": "v1はtext列のみ使用（speaker/caption列なし・dim128）",
        "v2": "v2はtext列のみ使用（speaker/caption列なし・dim32）",
        "v3": "v3は参照音声で話者を条件付け（speaker列）",
        "v3_voicedesign": "v3-VoiceDesignはcaption列で声質・スタイルを条件付け",
        "v4": "v4/v4.1は話者IDとcaptionを同時に使用（参照音声+caption+話者トークン）",
        "v5": "v5/v5.1は話者IDとvoice_captions/style_captions列を使用"
              "（声質・話し方を音声分析captionで条件付け。各2〜4候補・日英。"
              "text列には根拠のあるインラインタグのみ挿入）",
    }
    note = notes.get(str(model_version_value).strip(), "")
    return f"出力列: {cols}" + (f"　※ {note}" if note else "")

def _validate_dataset_request(kw: dict) -> tuple[list[str], list[str]]:
    """ガードレール: 操作ミス・予期せぬ衝突を起動前に検出して (エラー, 警告) を返す。"""
    errors: list[str] = []
    warnings: list[str] = []

    mode = str(kw["mode"]).strip()
    do_slice   = mode in (_DS_MODE_SLICE, _DS_MODE_PIPELINE)
    do_caption = mode in (_DS_MODE_CAPTION, _DS_MODE_PIPELINE)

    if do_slice:
        try:
            min_sec = float(kw["min_sec"])
            max_sec = float(kw["max_sec"])
            if min_sec <= 0:
                errors.append("最小セグメント長は0より大きい値にしてください")
            if max_sec < min_sec:
                errors.append(f"最大セグメント長({max_sec})は最小セグメント長({min_sec})より小さい値を指定できません")
        except (TypeError, ValueError):
            errors.append("最小/最大セグメント長は数値で指定してください")
        try:
            if int(kw["min_silence_ms"]) < 0 or int(kw["speech_pad_ms"]) < 0:
                errors.append("無音最短継続時間・発話前後パディングは0以上の整数にしてください")
        except (TypeError, ValueError):
            errors.append("無音最短継続時間・発話前後パディングは整数で指定してください")
        if kw["target_sr_enabled"]:
            try:
                if int(kw["target_sr"] or 0) <= 0:
                    errors.append("リサンプルが有効ですがリサンプル先SRが不正です")
            except (TypeError, ValueError):
                errors.append("リサンプル先SRは整数で指定してください")
        try:
            in_res = Path(str(kw["input_path"]).strip()).resolve()
            out_res = Path(str(kw["slice_output"]).strip()).resolve()
            if in_res == out_res or in_res in out_res.parents:
                warnings.append("スライス出力フォルダが入力パスの配下です。前回生成物が再入力になる可能性があります")
        except OSError:
            pass

    if do_caption:
        mv = str(kw.get("model_version") or "").strip()
        if mv and mv not in dataset_tools.MODEL_VERSION_KEYS:
            errors.append(f"未知のモデルバージョンです: {mv}")
        want_speaker, want_caption, want_caption_pair = _ds_wanted_columns(mv)
        spec = str(kw.get("caption_spec") or "").strip()
        if want_caption_pair:
            # v5: voice/style caption列は音声分析工程（CSV経由）でのみ埋められる
            if str(kw["output_format"]).strip() != "CSV":
                errors.append("v5のvoice/style caption列はCSV形式のみ対応です。出力形式をCSVにしてください")
        elif want_caption:
            if spec not in dataset_tools.CAPTION_SOURCES:
                errors.append("caption列仕様を選択してください")
            elif spec == "fixed" and not str(kw.get("caption_text") or "").strip():
                errors.append("caption仕様が「固定テキスト」ですがcaptionテキストが空です")
            elif spec == "acoustic" and str(kw["output_format"]).strip() != "CSV":
                errors.append("音声分析caption（acoustic）はCSV形式のみ対応です。出力形式をCSVにしてください")
        if want_speaker and not str(kw.get("speaker_id") or "").strip():
            warnings.append("話者IDが空です。speaker列は空で出力されます（学習時は話者ID無しとして扱われます）")

        fname = str(kw["manifest_filename"]).strip()
        if not fname or any(sep in fname for sep in ("/", "\\")):
            errors.append("manifestファイル名はパス区切り記号なしで指定してください")
        if str(kw["manifest_output_dir"]).strip() == "":
            errors.append("manifest保存先フォルダが空です")
        elif _ds_manifest_path(kw).exists() and not kw.get("overwrite_existing"):
            errors.append(
                f"manifestが既に存在します: {_ds_manifest_path(kw)}\n"
                "ファイル名を変えるか「既存manifestを上書き許可」を有効にしてください"
            )
        if str(kw["whisper_model"]) in ("large-v3", "large-v2", "large") and str(kw["device"]).strip() != "cpu":
            warnings.append("large系WhisperモデルはVRAMを多く使用します。メモリ不足エラーの場合は小さいモデルまたはCPUを選択してください")

    return errors, warnings

def _build_dataset_command(*args) -> list[str]:
    kw = dict(zip(_DS_ARG_NAMES, args))
    return _build_dataset_command_kw(kw)

def _build_dataset_command_kw(kw: dict) -> list[str]:
    mode = str(kw["mode"]).strip()
    fmt_ext = "csv" if str(kw["output_format"]).strip() == "CSV" else "jsonl"
    manifest_path = _ds_manifest_path(kw)

    if mode == _DS_MODE_SLICE:
        cmd = [sys.executable, str(DATASET_TOOLS), "slice",
               "--input", str(kw["input_path"]),
               "--output", str(kw["slice_output"]),
               "--min-sec", str(kw["min_sec"]),
               "--max-sec", str(kw["max_sec"]),
               "--threshold", str(kw["threshold"]),
               "--min-silence-ms", str(int(kw["min_silence_ms"])),
               "--speech-pad-ms",  str(int(kw["speech_pad_ms"])),
               ]
        if kw["target_sr_enabled"] and int(kw["target_sr"]) > 0:
            cmd += ["--target-sr", str(int(kw["target_sr"]))]
        if str(kw["device"]).strip() and kw["device"] != "自動":
            cmd += ["--device", str(kw["device"]).strip()]
        if kw["recursive_slice"]:
            cmd += ["--recursive"]

    elif mode == _DS_MODE_CAPTION:
        language = str(kw["language"])
        lang = "" if language in ("自動検出", "auto", "") else language
        cmd = [sys.executable, str(DATASET_TOOLS), "caption",
               "--input", str(kw["caption_input"]),
               "--output-manifest", str(manifest_path),
               "--format", fmt_ext,
               "--model", str(kw["whisper_model"]),
               ]
        if lang:
            cmd += ["--language", lang]
        cmd += _ds_column_args(kw)
        if kw["recursive_caption"]:
            cmd += ["--recursive"]
        if str(kw["device"]).strip() and kw["device"] != "自動":
            cmd += ["--device", str(kw["device"]).strip()]
        if str(kw["model_cache_dir"]).strip():
            cmd += ["--model-cache-dir", str(kw["model_cache_dir"]).strip()]

    else:
        language = str(kw["language"])
        lang = "" if language in ("自動検出", "auto", "") else language
        cmd = [sys.executable, str(DATASET_TOOLS), "pipeline",
               "--input", str(kw["input_path"]),
               "--slice-output", str(kw["slice_output"]),
               "--output-manifest", str(manifest_path),
               "--format", fmt_ext,
               "--min-sec", str(kw["min_sec"]),
               "--max-sec", str(kw["max_sec"]),
               "--threshold", str(kw["threshold"]),
               "--min-silence-ms", str(int(kw["min_silence_ms"])),
               "--speech-pad-ms",  str(int(kw["speech_pad_ms"])),
               "--model", str(kw["whisper_model"]),
               ]
        if kw["target_sr_enabled"] and int(kw["target_sr"]) > 0:
            cmd += ["--target-sr", str(int(kw["target_sr"]))]
        if lang:
            cmd += ["--language", lang]
        cmd += _ds_column_args(kw)
        if str(kw["device"]).strip() and kw["device"] != "自動":
            cmd += ["--device", str(kw["device"]).strip()]
        if str(kw["model_cache_dir"]).strip():
            cmd += ["--model-cache-dir", str(kw["model_cache_dir"]).strip()]

    return cmd

def _ds_column_args(kw: dict) -> list[str]:
    """モデルバージョン別の列仕様引数（--model-version / --speaker-id / --caption-source）を組み立てる。"""
    args: list[str] = []
    mv = str(kw.get("model_version") or "").strip()
    if not mv:
        return args
    args += ["--model-version", mv]
    want_speaker, want_caption, _want_caption_pair = _ds_wanted_columns(mv)
    if want_speaker:
        speaker_value = str(kw.get("speaker_id") or "").strip()
        if speaker_value:
            args += ["--speaker-id", speaker_value]
    if want_caption:
        spec = str(kw.get("caption_spec") or "transcript").strip()
        args += ["--caption-source", spec]
        if spec == "fixed":
            cap_text = str(kw.get("caption_text") or "").strip()
            if cap_text:
                args += ["--voice-design-caption", cap_text]
    return args

def _start_dataset_job(*args) -> tuple[str, str]:
    global _DS_LOG_PATH, _DS_PROC

    with _DS_LOG_LOCK:
        if _DS_PROC is not None and _DS_PROC.poll() is None:
            return "別のジョブが実行中です。停止してから再実行してください。", ""

    kw = dict(zip(_DS_ARG_NAMES, args))
    errors, warnings = _validate_dataset_request(kw)
    if errors:
        return "⛔ ガードレールチェックで停止しました:\n- " + "\n- ".join(errors), ""

    cmd_list = _build_dataset_command_kw(kw)
    cmd_str  = " ".join(cmd_list)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"dataset_{stamp}.log"

    with _DS_LOG_LOCK:
        _DS_LOG_PATH = log_path
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）
        proc = subprocess.Popen(
            cmd_list, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _DS_PROC = proc

    def _stream():
        with open(log_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
        proc.wait()

    threading.Thread(target=_stream, daemon=True).start()
    status = f"実行開始 (PID {proc.pid})\nログ: {log_path}"
    if warnings:
        status += "\n⚠️ " + "\n⚠️ ".join(warnings)
    return status, cmd_str

def _stop_dataset_job() -> str:
    global _DS_PROC
    with _DS_LOG_LOCK:
        if _DS_PROC is None or _DS_PROC.poll() is not None:
            return "実行中のジョブはありません。"
        _DS_PROC.terminate()
        return f"ジョブ (PID {_DS_PROC.pid}) に停止シグナルを送信しました。"

def _read_dataset_log() -> str:
    with _DS_LOG_LOCK:
        path = _DS_LOG_PATH
        proc = _DS_PROC
    if path is None or not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if proc is not None and proc.poll() is not None:
        rc = proc.returncode
        text += f"\n\n--- 完了 (returncode={rc}) ---"
    lines = text.splitlines()
    if len(lines) > 300:
        text = "... （先頭省略、末尾300行表示）\n" + "\n".join(lines[-300:])
    return text

def _memory_status_text() -> str:
    """利用可能なメモリ/VRAMの表示。Whisperモデル読込時の実ガードレール
    （compute_type自動降格・警告）は dataset_tools 側で実施される。"""
    vram_gb, ram_gb = dataset_tools.get_free_memory_gb(None)
    parts = []
    if ram_gb is not None:
        parts.append(f"空きメモリ {ram_gb:.1f}GB")
    if vram_gb is not None:
        parts.append(f"空きVRAM {vram_gb:.1f}GB")
    if not parts:
        return "メモリ状態を計測できませんでした"
    return " / ".join(parts) + "　（Whisperモデル読込時はガードレールが利用可能メモリに応じて自動で量子化方式を選びます）"

_EMOJI_API_KEYS = {
    "LM Studio（ローカル）": "lm_studio",
    "Groq": "groq",
    "OpenAI（ChatGPT）": "openai",
    "Together AI": "together",
}

_EMOJI_DEFAULT_MODELS = {
    "lm_studio": "",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
}

def _append_emoji_to_ds_log(log_path: Path, message: str) -> None:
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")
            f.flush()
    except Exception:
        pass

def _run_emoji_caption_inline(
    csv_path: str,
    wav_dir: str,
    api_label: str,
    api_key: str = "",
    model_version_value: str = "",
    voice_caption: bool = False,
    tag_caption: bool = False,
) -> None:
    global _DS_PROC, _DS_LOG_PATH

    api_key_str = _EMOJI_API_KEYS.get(api_label, "lm_studio")

    cmd = [
        sys.executable, str(DATASET_TOOLS), "emoji_caption",
        "--csv",     str(csv_path).strip(),
        "--wav-dir", str(wav_dir).strip(),
        "--api",     api_key_str,
    ]
    if api_key_str != "lm_studio" and str(api_key).strip():
        cmd += ["--api-key", str(api_key).strip()]
    if str(model_version_value).strip():
        cmd += ["--model-version", str(model_version_value).strip()]
        if tag_caption:
            cmd += ["--tag-caption"]
        elif voice_caption:
            cmd += ["--voice-caption"]
    elif voice_caption:
        cmd += ["--voice-design"]

    # システムプロンプトファイル（⚙️設定タブで指定したパス。既定=gui_setting/内の初期テキスト）
    emoji_pf = str(settings._PROMPT_FILES.get("emoji") or "").strip()
    voice_pf = str(settings._PROMPT_FILES.get("voice") or "").strip()
    tag_pf   = str(settings._PROMPT_FILES.get("tag") or "").strip()
    if emoji_pf:
        cmd += ["--emoji-prompt-file", emoji_pf]
    if voice_pf:
        cmd += ["--voice-prompt-file", voice_pf]
    if tag_pf:
        cmd += ["--tag-prompt-file", tag_pf]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）

    with _DS_LOG_LOCK:
        log_path = _DS_LOG_PATH
        _append_emoji_to_ds_log(log_path, f"\n{'='*60}")
        _append_emoji_to_ds_log(log_path, "🎭 絵文字キャプション開始")
        _append_emoji_to_ds_log(log_path, f"{'='*60}")
        proc = subprocess.Popen(
            cmd, shell=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _DS_PROC = proc

    def _stream():
        with open(log_path, "a", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
        proc.wait()
        rc = proc.returncode
        _append_emoji_to_ds_log(log_path, f"\n--- 絵文字キャプション完了 (returncode={rc}) ---")

    threading.Thread(target=_stream, daemon=True).start()
