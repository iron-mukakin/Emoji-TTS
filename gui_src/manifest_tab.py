"""manifest_tab. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

from gui_src.paths import BASE_DIR, DEFAULT_PREPARE_CODEC_REPO, LOGS_DIR

_proc_lock  = threading.Lock()

_active_proc: subprocess.Popen | None = None

_active_log_path: Path | None = None

def _read_csv_headers(file_path: str) -> list[str]:
    import csv as _csv
    import json as _json

    p = Path(file_path.strip()) if file_path else None
    if not p:
        return []
    try:
        if p.is_dir():
            for name in ("metadata.csv", "metadata.jsonl", "metadata.json"):
                candidate = p / name
                if candidate.is_file():
                    return _read_csv_headers(str(candidate))
            return []

        if not p.is_file():
            return []

        suffix = p.suffix.lower()
        if suffix == ".csv":
            # utf-8-sig: メモ帳等で追加され得る BOM を除いてヘッダーを読む
            with open(p, encoding="utf-8-sig", errors="replace", newline="") as f:
                headers = next(_csv.reader(f), [])
            return [h.strip() for h in headers if h.strip()]

        elif suffix in {".jsonl", ".json"}:
            lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            for line in lines:
                line = line.strip()
                if line:
                    obj = _json.loads(line)
                    return list(obj.keys())
    except Exception:
        pass
    return []

def _preview_dataset(dataset: str, split: str, audio_col: str, text_col: str) -> str:
    dataset = str(dataset).strip()
    if not dataset:
        return "データセットを入力してください。"

    p = Path(dataset)
    if p.is_file() and p.suffix in {".jsonl", ".json"}:
        try:
            lines = p.read_text(encoding="utf-8").strip().splitlines()
            count = len(lines)
            previews = []
            for line in lines[:3]:
                try:
                    obj = json.loads(line)
                    text = obj.get(text_col, "（テキストなし）")
                    previews.append(f"  • {str(text)[:80]}")
                except Exception:
                    previews.append("  • （パース失敗）")
            preview_str = "\n".join(previews)
            return f"✅ ローカルJSONL: {count} 件\n\n【サンプル（最大3件）】\n{preview_str}"
        except Exception as e:
            return f"❌ ファイル読み込みエラー: {e}"

    if p.is_dir():
        audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
        files = [f for f in p.rglob("*") if f.suffix.lower() in audio_exts]
        count = len(files)
        previews = [f"  • {f.name}" for f in sorted(files)[:3]]
        preview_str = "\n".join(previews) if previews else "  （ファイルなし）"
        return f"✅ ローカルフォルダ: 音声ファイル {count} 件\n\n【サンプル（最大3件）】\n{preview_str}"

    try:
        from datasets import load_dataset_builder
        builder = load_dataset_builder(dataset)
        info = builder.info
        splits_info = info.splits or {}
        split_info = splits_info.get(split)
        count = split_info.num_examples if split_info else "不明"
        name = info.dataset_name or dataset
        desc = (info.description or "")[:120]
        return (
            f"✅ HuggingFace Dataset: {name}\n"
            f"スプリット '{split}': {count} 件\n\n"
            f"【説明】\n{desc}..."
        )
    except ImportError:
        return "⚠️ `datasets` ライブラリが未インストールです。\n`pip install datasets` を実行してください。"
    except Exception as e:
        return f"⚠️ データセット情報の取得に失敗しました:\n{e}"

def _build_manifest_command(
    data_source_mode,
    dataset,
    split,
    prepare_mode,
    audio_col, text_col, speaker_col, caption_col,
    output_manifest, latent_dir, device, codec_repo,
) -> list[str]:
    def _s(val, fallback=""):
        if val is None or isinstance(val, (dict, list)):
            return fallback
        s = str(val).strip()
        return s if s else fallback

    cmd = [sys.executable, str(BASE_DIR / "prepare_manifest.py")]

    ds_path = _s(dataset)
    if data_source_mode == "local_csv" or (
        data_source_mode == "local_jsonl" and ds_path.lower().endswith(".csv")
    ):
        # local_jsonl モードで CSV を指定した場合、json ビルダーでは CSV を解析できず
        # 分かりにくい JSON パースエラーになるため local_csv と同じ扱い (audiofolder) に寄せる
        csv_path = Path(ds_path)
        folder = str(csv_path.parent if csv_path.suffix.lower() == ".csv" else csv_path)
        cmd += ["--dataset", "audiofolder",
                "--data-files", folder,
                "--split", "train"]
    elif data_source_mode == "local_jsonl":
        cmd += ["--dataset", "json",
                "--data-files", ds_path,
                "--split", "train"]
    else:
        cmd += ["--dataset", ds_path,
                "--split",   _s(split, "train")]

    mode = str(prepare_mode).strip().lower()
    auto_codec_repo = str(codec_repo).strip()
    if mode in {"model_v5", "model_v4", "model_v3", "model_v2", "voice_design"}:
        auto_codec_repo = "Aratako/Semantic-DACVAE-Japanese-32dim"
    elif mode == "model_v1":
        auto_codec_repo = "facebook/dacvae-watermarked"
    if not auto_codec_repo:
        auto_codec_repo = DEFAULT_PREPARE_CODEC_REPO

    cmd += [
        "--audio-column",    _s(audio_col, "audio"),
        "--text-column",     _s(text_col, "text"),
        "--output-manifest", _s(output_manifest),
        "--latent-dir",      _s(latent_dir),
        "--device",          _s(device, "cpu"),
        "--codec-repo",      auto_codec_repo,
    ]
    if mode == "model_v5":
        # v5: v5コアcodec + voice_captions/style_captions 列（Dataset作成タブの v5 出力と同名）。
        # v5 に単一 caption 列は無いため caption_col 欄は使わず、標準列名のみ自動検出する。
        # 上流契約（irodori_tts/dataset.py）では caption列は任意（列無し=条件無しで学習）。
        # 標準列が無いのに渡すと「列が見つからない」で止まるため、無い列は渡さない。
        cmd += ["--mode", "model_v5"]
        spk = _s(speaker_col)
        if spk:
            cmd += ["--speaker-column", spk]
        # 標準列名: ローカルメタデータを読める場合は存在する列だけ渡す。
        # 読めない場合（HFデータセット等）は従来どおり両方渡す（後段の列検証に委ねる）。
        headers = set(_read_csv_headers(ds_path)) if ds_path else set()
        for flag, col in (("--voice-caption-column", "voice_captions"),
                          ("--style-caption-column", "style_captions")):
            if not headers or col in headers:
                cmd += [flag, col]
    elif mode == "voice_design":
        cap = _s(caption_col)
        if cap:
            cmd += ["--caption-column", cap]
    elif mode == "model_v4":
        # v4系は speaker + caption の両条件。両列を渡す。
        spk = _s(speaker_col)
        if spk:
            cmd += ["--speaker-column", spk]
        cap = _s(caption_col)
        if cap:
            cmd += ["--caption-column", cap]
    else:
        spk = _s(speaker_col)
        if spk:
            cmd += ["--speaker-column", spk]
    return cmd

def _validate_local_meta_columns(
    data_source_mode, dataset_path, speaker_col, caption_col, prepare_mode=None,
) -> str | None:
    """ローカルデータソースのメタデータ（metadata.csv/jsonl）列名を実行前に事前検証する。

    UI の初期値や古い自動補完値がそのまま渡ると prepare_manifest.py の内部で
    分かりにくい ValueError になるため、起動前に検出して分かりやすいメッセージを返す。
    列名を取得できない場合は None（後段のエラーチェックに委ねる）。
    """
    if data_source_mode not in {"local_csv", "local_jsonl"}:
        return None
    headers = _read_csv_headers(str(dataset_path))
    if not headers:
        return None
    # audiofolder は読み込み時に file_name 列を audio 列へリネームする
    mapped = {("audio" if h == "file_name" else h) for h in headers}
    problems = []
    checks = [("話者ID", str(speaker_col or "").strip())]
    # model_v5 は caption 列指定欄を使わない（標準列のみ自動検出）ため caption を検証しない。
    if str(prepare_mode or "").strip().lower() != "model_v5":
        cap_raw = str(caption_col or "").strip()
        checks += [("Caption", cap_raw)]
    for label, col in checks:
        if col and col not in mapped:
            problems.append(f"{label}列 '{col}' がメタデータに存在しません")
    # model_v5 の標準 caption列（voice_captions/style_captions）は任意:
    # 上流契約（irodori_tts/dataset.py）では列無し=条件無しでの学習であり、
    # コマンド生成側で存在する列のみ渡すためここでは要求しない。
    if not problems:
        return None
    return (
        "❌ " + " / ".join(problems) + "\n"
        f"利用可能な列: {sorted(mapped)}\n"
        "列名設定を再取得するか、該当欄を空にしてから実行してください。"
    )

def _manifest_cmd_preview(
    data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
    output_manifest, latent_dir, device, codec_repo,
) -> str:
    return " ".join(_build_manifest_command(
        data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
        output_manifest, latent_dir, device, codec_repo,
    ))

def _run_manifest(
    data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
    output_manifest, latent_dir, device, codec_repo,
) -> tuple[str, str]:
    global _active_proc, _active_log_path
    cmd_list = _build_manifest_command(
        data_source_mode, dataset, split, prepare_mode, audio_col, text_col, speaker_col, caption_col,
        output_manifest, latent_dir, device, codec_repo,
    )
    cmd_str = " ".join(cmd_list)
    col_error = _validate_local_meta_columns(data_source_mode, dataset, speaker_col, caption_col,
                                             prepare_mode)
    if col_error:
        return col_error, cmd_str
    with _proc_lock:
        if _active_proc is not None and _active_proc.poll() is None:
            return "別のプロセスが実行中です。停止してから再実行してください。", cmd_str

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = LOGS_DIR / f"manifest_{stamp}.log"
        _active_log_path = log_path

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"  # 実行中のログをリアルタイムにファイルへ流す（ブロック-buffer対策）
        proc = subprocess.Popen(
            cmd_list,
            shell=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        _active_proc = proc

    def _stream():
        with open(log_path, "w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
        proc.wait()

    threading.Thread(target=_stream, daemon=True).start()
    return f"実行開始 (PID {proc.pid})\nログ: {log_path}", cmd_str

def _read_manifest_log() -> str:
    global _active_log_path, _active_proc
    if _active_log_path is None or not _active_log_path.exists():
        return ""
    text = _active_log_path.read_text(encoding="utf-8", errors="replace")
    if _active_proc is not None and _active_proc.poll() is not None:
        rc = _active_proc.returncode
        text += f"\n\n--- プロセス終了 (returncode={rc}) ---"
    return text

def _stop_process() -> str:
    global _active_proc
    with _proc_lock:
        if _active_proc is None or _active_proc.poll() is not None:
            return "実行中のプロセスはありません。"
        _active_proc.terminate()
        return f"プロセス (PID {_active_proc.pid}) に停止シグナルを送信しました。"
