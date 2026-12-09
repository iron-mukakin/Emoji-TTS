#!/usr/bin/env python3
"""
dataset_tools.py
================
3つの独立した機能を提供するデータセット前処理ツール。

機能1: slice_audio    -- 無音区間検出による長尺音声の自動スライス
機能2: caption_audio  -- Whisperによる音声キャプション（文字起こし）+
                         JSONL/CSV manifest 出力
機能3: emoji_caption  -- 既存CSVのtextと音声から音響特徴量を抽出し、
                         LLM（LM Studio / Groq / OpenAI / Together AI）で
                         Irodori-TTS互換の絵文字キャプションを生成する

使い方:
  # スライスのみ
  python dataset_tools.py slice \
      --input  /path/to/long_audio.wav \
      --output /path/to/sliced/

  # キャプションのみ（既存の音声フォルダに対して）
  python dataset_tools.py caption \
      --input  /path/to/sliced/ \
      --output-manifest /path/to/manifest.jsonl \
      [--format jsonl|csv] [--model large-v3] [--language ja]

  # スライス → キャプション を一括実行
  python dataset_tools.py pipeline \
      --input  /path/to/long_audio.wav \
      --slice-output /path/to/sliced/ \
      --output-manifest /path/to/manifest.jsonl

  # 対象モデルバージョン別の列仕様（v4は speaker列+caption列、v5は speaker列+voice/style caption列）
  python dataset_tools.py caption \
      --input  /path/to/sliced/ \
      --output-manifest /path/to/metadata.csv --format csv \
      --model-version v4 --speaker-id SPEAKER_A \
      --caption-source acoustic   # 後で emoji_caption --model-version v4 --voice-caption で埋める

  # v5: voice_captions / style_captions 列（音声分析で後から埋める）
  python dataset_tools.py caption \
      --input  /path/to/sliced/ \
      --output-manifest /path/to/metadata.csv --format csv \
      --model-version v5 --speaker-id SPEAKER_A
  python dataset_tools.py emoji_caption \
      --csv /path/to/metadata.csv --wav-dir /path/to/wavs/ \
      --model-version v5 --tag-caption --api lm_studio

  # 絵文字キャプション生成（GUIで操作推奨）
  python dataset_tools.py emoji_caption \
      --csv /path/to/metadata.csv \
      --wav-dir /path/to/wavs/ \
      --api lm_studio \
      [--lm-studio-url http://localhost:1234] \
      [--lm-studio-model モデル名] \
      [--api-key YOUR_KEY]

  # システムプロンプトファイル指定（既定は gui_setting/ 内の初期テキスト）
  python dataset_tools.py emoji_caption --csv ... --wav-dir ... \
      --emoji-prompt-file gui_setting/system_prompt_emoji.txt \
      --voice-prompt-file gui_setting/system_prompt_voice_analysis.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# 定数
# ─────────────────────────────────────────────────────────────────────────────
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac"}
DEFAULT_WHISPER_MODEL = "medium"
DEFAULT_SR = 16000  # Whisper の内部サンプリングレート

# モデル世代別 manifest 列仕様（prepare_manifest.py のモード・irodori_tts/model_version.py と対応）
MODEL_VERSION_KEYS = ("v1", "v2", "v3", "v3_voicedesign", "v4", "v5")
MANIFEST_COLUMNS_FOR_VERSION: dict[str, tuple[str, ...]] = {
    "v1": (),
    "v2": (),
    "v3": ("speaker",),
    "v3_voicedesign": ("caption",),
    "v4": ("speaker", "caption"),
    "v5": ("speaker", "voice_captions", "style_captions"),
}

# v5 の caption 列（上流 v5 マニフェストの voice_captions / style_captions に対応。
# 各セルは短文1つ、または JSON 文字列配列で複数 caption。空 = caption なし）
V5_CAPTION_COLUMNS = ("voice_captions", "style_captions")

# caption列の内容仕様
#   fixed      : --voice-design-caption で指定した固定テキスト
#   transcript : 文字起こしテキストをそのまま使用（旧 VoiceDesign 既定動作）
#   acoustic   : 空で出力し、emoji_caption（音声分析）で後から埋める（CSVのみ対応）
CAPTION_SOURCES = ("fixed", "transcript", "acoustic")

# Whisper モデルの概算メモリ要求（GB, float16 換算）。メモリガードレール用。
WHISPER_MODEL_MEM_GB = {
    "large-v3": 3.2, "large-v2": 3.2, "large": 3.2,
    "medium": 1.6, "small": 0.8, "base": 0.4, "tiny": 0.3,
}

# ── システムプロンプトファイル（外部テキスト参照） ─────────────────────────
# 絵文字キャプション / 音声分析キャプションのシステムプロンプトは
# gui_setting/ フォルダ内のプレーンテキストに格納する（初期テキストは同梱）。
# カスタムのファイルは --emoji-prompt-file / --voice-prompt-file 引数
# （または Gradio GUI の「⚙️ 設定」タブ）で指定する。
GUI_SETTING_DIR = Path(__file__).resolve().parent / "gui_setting"
DEFAULT_EMOJI_PROMPT_FILE = GUI_SETTING_DIR / "system_prompt_emoji.txt"
DEFAULT_VOICE_PROMPT_FILE = GUI_SETTING_DIR / "system_prompt_voice_analysis.txt"
DEFAULT_TAG_PROMPT_FILE = GUI_SETTING_DIR / "system_prompt_tag.txt"


def load_system_prompt_file(path, default_file: Path, label: str) -> str:
    """外部テキストファイルからシステムプロンプトを読み込む。pathが空なら既定ファイル。"""
    target = Path(path) if path else default_file
    if not target.is_file():
        raise FileNotFoundError(
            f"{label}: システムプロンプトファイルが見つかりません: {target}\n"
            f"  既定ファイルを復元するか、有効なパスを指定してください。"
        )
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{label}: システムプロンプトファイルが空です: {target}")
    return text


def load_emoji_annotations(prompt_file=None) -> str:
    """絵文字キャプション用システムプロンプト（EMOJI_ANNOTATIONS.md 準拠）を読み込む。"""
    return load_system_prompt_file(prompt_file, DEFAULT_EMOJI_PROMPT_FILE, "EMOJI_ANNOTATIONS")


def load_voice_analysis_caption_rules(prompt_file=None) -> str:
    """音声分析キャプション用システムプロンプトを読み込む。"""
    return load_system_prompt_file(
        prompt_file, DEFAULT_VOICE_PROMPT_FILE, "VOICE_ANALYSIS_CAPTION_RULES"
    )


def load_tag_caption_rules(prompt_file=None) -> str:
    """v5 音声スタイルキャプション（voice/style captions）用システムプロンプトを読み込む。"""
    return load_system_prompt_file(
        prompt_file, DEFAULT_TAG_PROMPT_FILE, "TAG_CAPTION_RULES"
    )

# API設定
API_PROVIDERS = {
    "なし（従来通り）": "none",
    "LM Studio（ローカル）": "lm_studio",
    "Groq": "groq",
    "OpenAI（ChatGPT）": "openai",
    "Together AI": "together",
}

API_BASE_URLS = {
    "lm_studio": "http://localhost:1234/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "together": "https://api.together.xyz/v1",
}

API_DEFAULT_MODELS = {
    "lm_studio": "",  # LM Studioは起動中のモデルを自動使用
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
}



# ─────────────────────────────────────────────────────────────────────────────
# ユーティリティ
# ─────────────────────────────────────────────────────────────────────────────

def _require(pkg: str, pip_name: str | None = None) -> None:
    """ライブラリが存在しない場合にわかりやすいエラーを出す。"""
    import importlib
    if importlib.util.find_spec(pkg) is None:
        pip = pip_name or pkg
        print(f"[ERROR] '{pkg}' が見つかりません。\n  pip install {pip}", file=sys.stderr)
        sys.exit(1)


def _collect_audio_files(path: Path, recursive: bool) -> list[Path]:
    """フォルダまたは単一ファイルから音声ファイルを列挙。"""
    if path.is_file():
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            return [path]
        print(f"[WARN] {path} は対応音声形式ではありません。", file=sys.stderr)
        return []
    glob = path.rglob("*") if recursive else path.glob("*")
    files = sorted(p for p in glob if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
    return files


# ─────────────────────────────────────────────────────────────────────────────
# 機能1: slice_audio  （Silero VAD ベース）
# ─────────────────────────────────────────────────────────────────────────────

def _load_silero_vad(device, log_fn=print):
    """
    Silero VAD モデルをロードして返す。
    キャッシュ先: dataset_tools.py と同じフォルダ内の torch_hub/
    フォルダが存在しない場合は自動ダウンロードされる。
    """
    import torch

    # dataset_tools.py があるディレクトリ / torch_hub をキャッシュ先に設定
    hub_dir = Path(__file__).resolve().parent / "torch_hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    original_hub_dir = torch.hub.get_dir()
    torch.hub.set_dir(str(hub_dir))

    try:
        cached = (hub_dir / "snakers4_silero-vad_master").exists()
        if cached:
            log_fn(f"Silero VAD キャッシュを使用: {hub_dir}")
        else:
            log_fn(f"Silero VAD を自動ダウンロード中: {hub_dir}")

        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
    finally:
        # 他の torch.hub 利用に影響しないよう元のhub_dirに戻す
        torch.hub.set_dir(original_hub_dir)

    model = model.to(device)
    model.eval()
    get_speech_timestamps = utils[0]
    log_fn("Silero VAD ロード完了")
    return model, get_speech_timestamps


def _split_at_silence(wav_orig, wav_vad, start, end,
                      max_samples, min_samples, scale):
    """
    max_sec を超えるセグメントを最近傍の低エネルギー点で再帰的に分割する。
    単純均等分割ではなく、VADスコアが最も低いフレームを優先して切る。
    """
    import torch
    segments: list[tuple[int, int]] = []
    cursor = start

    while (end - cursor) > max_samples:
        search_center = cursor + max_samples
        search_half   = max(min_samples // 2, int(0.5 * (max_samples / max(scale, 1))))
        search_start  = max(cursor + min_samples, search_center - search_half)
        search_end    = min(end - min_samples,    search_center + search_half)

        if search_start >= search_end:
            split_pt = cursor + max_samples
        else:
            ss_vad = max(0, int(search_start / scale))
            se_vad = min(wav_vad.shape[-1], int(search_end / scale))
            if ss_vad >= se_vad:
                split_pt = cursor + max_samples
            else:
                chunk = wav_vad[ss_vad:se_vad].abs()
                window = max(1, int(0.02 * (1.0 / scale) if scale > 0 else 1))
                if chunk.shape[-1] > window:
                    rms = chunk.unfold(0, window, 1).pow(2).mean(-1).sqrt()
                    min_idx = int(rms.argmin().item())
                else:
                    min_idx = int(chunk.argmin().item())
                split_pt = int((ss_vad + min_idx) * scale)
                split_pt = max(cursor + min_samples, min(split_pt, end - min_samples))

        segments.append((cursor, split_pt))
        cursor = split_pt

    if (end - cursor) >= min_samples:
        segments.append((cursor, end))
    return segments


# ─────────────────────────────────────────────────────────────────────────────
# ガードレール（入力値検証・メモリ監視・列仕様解決）
# ─────────────────────────────────────────────────────────────────────────────

def _validate_slice_args(
    min_sec: float, max_sec: float, threshold: float,
    min_silence_ms: int, speech_pad_ms: int,
) -> None:
    """操作ミスによる想定外のスライス結果を防ぐため、矛盾したパラメータを拒否する。"""
    if min_sec <= 0:
        raise ValueError(f"min_sec は 0 より大きい値が必要です: {min_sec}")
    if max_sec < min_sec:
        raise ValueError(f"max_sec ({max_sec}) は min_sec ({min_sec}) より小さい値を指定できません")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold は (0.0, 1.0) の範囲が必要です: {threshold}")
    if min_silence_ms < 0:
        raise ValueError(f"min_silence_ms は 0 以上の整数が必要です: {min_silence_ms}")
    if speech_pad_ms < 0:
        raise ValueError(f"speech_pad_ms は 0 以上の整数が必要です: {speech_pad_ms}")


def get_free_memory_gb(device: str | None = None) -> tuple[float | None, float | None]:
    """(利用可能VRAM GB, 利用可能RAM GB) を返す。計測できない項目は None。"""
    vram_gb: float | None = None
    if device in (None, "cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _total_b = torch.cuda.mem_get_info()
                vram_gb = free_b / (1024 ** 3)
        except Exception:
            vram_gb = None

    ram_gb: float | None = None
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            ram_gb = stat.ullAvailPhys / (1024 ** 3)
    except Exception:
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        ram_gb = int(line.split()[1]) / (1024 ** 2)
                        break
        except Exception:
            ram_gb = None
    return vram_gb, ram_gb


def _resolve_whisper_compute_type(model_name: str, device: str, log_fn) -> str:
    """Whisper モデルのメモリ要求を推定し、利用可能メモリに応じた compute_type を選ぶ。

    VRAM が足りない場合は int8 量子化へ自動降格し、それでも不足そうな場合は
    より小さいモデルを使うよう警告を出す（OOM による予期せぬクラッシュ防止）。
    """
    est_gb = WHISPER_MODEL_MEM_GB.get(model_name, 3.2)
    vram_gb, ram_gb = get_free_memory_gb(device)

    if device == "cuda":
        if vram_gb is None:
            return "float16"
        if vram_gb >= est_gb + 0.5:
            return "float16"
        log_fn(
            f"[ガードレール] VRAM不足の可能性 (空き {vram_gb:.1f}GB < 必要 約{est_gb:.1f}GB)。"
            "int8 量子化推論へ切り替えます"
        )
        if vram_gb < est_gb / 3.0:
            log_fn("[WARN] int8 でもVRAMが足りない可能性があります。より小さいWhisperモデルまたはCPU利用を検討してください")
        return "int8"

    if ram_gb is not None and ram_gb < est_gb + 0.5:
        log_fn(
            f"[ガードレール] 空きメモリ不足の可能性 (空き {ram_gb:.1f}GB < 必要 約{est_gb:.1f}GB)。"
            "より小さいWhisperモデルの利用を検討してください"
        )
    return "int8"


def _resolve_manifest_columns(
    model_version: str | None,
    voice_design: bool,
    speaker_id: str | None,
    voice_design_caption: str | None,
    caption_source: str | None,
    log_fn,
) -> tuple[bool, bool, bool, str | None]:
    """対象モデルバージョンから manifest の列仕様を解決する。

    戻り値: (speaker列を出すか, caption列を出すか, voice/style caption列を出すか, caption内容仕様)
    model_version 未指定時は従来の --voice-design フラグ挙動と互換にする。
    """
    if model_version:
        if model_version not in MANIFEST_COLUMNS_FOR_VERSION:
            raise ValueError(
                f"model_version は {', '.join(MODEL_VERSION_KEYS)} のいずれかを指定してください: {model_version!r}"
            )
        cols = MANIFEST_COLUMNS_FOR_VERSION[model_version]
        want_speaker = "speaker" in cols
        want_caption = "caption" in cols
        want_caption_pair = "voice_captions" in cols
        if voice_design and not want_caption:
            log_fn(f"[ガードレール] model_version={model_version} はcaption列を使用しないため --voice-design は無視します")
    else:
        # 従来動作（レガシー互換）: voice_design で caption列、それ以外は speaker列
        want_speaker = not voice_design
        want_caption = voice_design
        want_caption_pair = False

    caption_src: str | None = None
    if want_caption:
        caption_src = caption_source or ("fixed" if voice_design_caption else "transcript")
        if caption_src not in CAPTION_SOURCES:
            raise ValueError(
                f"caption_source は {', '.join(CAPTION_SOURCES)} のいずれかを指定してください: {caption_source!r}"
            )
        if caption_src == "fixed" and not (voice_design_caption and str(voice_design_caption).strip()):
            log_fn("[ガードレール] caption仕様は 'fixed' ですがcaptionテキストが空です。'transcript' にフォールバックします")
            caption_src = "transcript"
    elif want_caption_pair:
        # v5: voice/style caption列は音声分析（emoji_caption --tag-caption）でのみ埋める。
        # 文字起こし時点では常に空欄で作る。
        if caption_source:
            log_fn("[ガードレール] v5のcaption列は音声分析専用です。--caption-source は無視します")
    elif caption_source:
        log_fn("[ガードレール] caption列を出力しないため --caption-source は無視します")

    if want_speaker and not (speaker_id and str(speaker_id).strip()):
        log_fn("[ガードレール] speaker列は空で出力されます（prepare_manifest では話者ID無しとして扱われます）")
    if not want_speaker and speaker_id:
        log_fn("[ガードレール] speaker列を出力しないため speaker_id は無視します")

    return want_speaker, want_caption, want_caption_pair, caption_src


def slice_audio(
    input_path: Path,
    output_dir: Path,
    *,
    min_sec: float = 2.0,
    max_sec: float = 30.0,
    threshold: float = 0.5,
    min_silence_ms: int = 300,
    speech_pad_ms: int = 30,
    target_sr: int | None = None,
    recursive: bool = False,
    device: str | None = None,
    log_fn=print,
) -> list[Path]:
    """
    Silero VAD（ニューラルネット音声活動検出）で音声をスライスして保存する。

    librosa.effects.split と異なり、連続発話・息継ぎ・小さい子音も
    正確に「発話」として扱えるため、キャラクター音声に適している。

    Parameters
    ----------
    input_path     : 単一ファイルまたはフォルダ
    output_dir     : スライス済みWAVの保存先
    min_sec        : この秒数より短いセグメントは破棄
    max_sec        : この秒数より長いセグメントは最近傍の無音点で分割
    threshold      : VAD発話判定閾値（0.0〜1.0）。大きいほど厳しく発話を検出
    min_silence_ms : この時間（ms）以上の無音が続かないと区切らない
    speech_pad_ms  : 発話区間の前後に追加するパディング（ms）
    target_sr      : 出力WAVのリサンプル先SR（None = 元のまま）
    recursive      : フォルダを再帰的に検索するか
    device         : "cuda" / "cpu" / None=自動
    log_fn         : ログ出力関数

    Returns
    -------
    保存されたスライスファイルのパスリスト
    """
    _validate_slice_args(min_sec, max_sec, threshold, min_silence_ms, speech_pad_ms)

    # ガードレール: 入力フォルダ内に出力フォルダを置くと、前回生成物を再検出する衝突が起きる
    try:
        in_resolved = input_path.resolve()
        out_resolved = output_dir.resolve()
        if in_resolved == out_resolved or in_resolved in out_resolved.parents:
            log_fn("[WARN][ガードレール] 出力フォルダが入力パスの配下です。前回生成のスライスが入力として再検出される可能性があります")
    except OSError:
        pass

    import torch
    import torchaudio

    SILERO_SR = 16000  # Silero VAD の動作サンプリングレート

    if device is None:
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)

    audio_files = _collect_audio_files(input_path, recursive)
    if not audio_files:
        log_fn(f"[WARN] 音声ファイルが見つかりません: {input_path}")
        return []

    vad_model, get_speech_timestamps = _load_silero_vad(device_obj, log_fn)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    total_files = len(audio_files)
    t_start = time.monotonic()

    for file_idx, audio_path in enumerate(audio_files, 1):
        log_fn(f"[{file_idx}/{total_files}] スライス処理: {audio_path.name}")
        try:
            wav, orig_sr = torchaudio.load(str(audio_path))
        except Exception as e:
            log_fn(f"  [ERROR] 読み込み失敗: {e}")
            continue

        # モノラル化
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        # VAD用に16kHzへリサンプル
        if orig_sr != SILERO_SR:
            wav_vad = torchaudio.transforms.Resample(orig_sr, SILERO_SR)(wav)
        else:
            wav_vad = wav.clone()

        wav_vad_1d = wav_vad.squeeze(0).to(device_obj)

        # ── Silero VAD で発話区間を検出 ──
        with torch.no_grad():
            speech_timestamps = get_speech_timestamps(
                wav_vad_1d,
                vad_model,
                sampling_rate=SILERO_SR,
                threshold=threshold,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=speech_pad_ms,
                return_seconds=False,
            )

        if not speech_timestamps:
            log_fn(f"  [WARN] 発話区間が検出されませんでした: {audio_path.name}")
            continue

        # VAD結果(16kHz単位) → 元SR単位へのスケール係数
        scale = orig_sr / SILERO_SR
        min_samples = int(min_sec * orig_sr)
        max_samples = int(max_sec * orig_sr)

        segments: list[tuple[int, int]] = []
        for ts in speech_timestamps:
            start = max(0, int(ts["start"] * scale))
            end   = min(wav.shape[-1], int(ts["end"] * scale))
            seg_len = end - start
            if seg_len < min_samples:
                continue
            if seg_len <= max_samples:
                segments.append((start, end))
            else:
                segments.extend(
                    _split_at_silence(
                        wav.squeeze(0), wav_vad_1d,
                        start, end, max_samples, min_samples, scale,
                    )
                )

        log_fn(f"  セグメント数: {len(segments)}")

        out_sr = target_sr if target_sr is not None else orig_sr
        resampler_out = (
            torchaudio.transforms.Resample(orig_sr, out_sr) if out_sr != orig_sr else None
        )

        stem = audio_path.stem
        for seg_idx, (start, end) in enumerate(segments):
            segment = wav[:, start:end]
            if resampler_out is not None:
                segment = resampler_out(segment)
            out_path = output_dir / f"{stem}_{seg_idx:05d}.wav"
            torchaudio.save(str(out_path), segment.cpu(), out_sr)
            saved.append(out_path)

    log_fn(f"\nスライス完了: {len(saved)} ファイル → {output_dir}（所要 {_fmt_elapsed(time.monotonic() - t_start)}）")
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# 機能2: caption_audio
# ─────────────────────────────────────────────────────────────────────────────

def caption_audio(
    input_path: Path,
    output_manifest: Path,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    language: str | None = "ja",
    speaker_id: str | None = None,
    voice_design: bool = False,
    voice_design_caption: str | None = None,
    model_version: str | None = None,
    caption_source: str | None = None,
    output_format: str = "jsonl",   # "jsonl" | "csv"
    recursive: bool = False,
    batch_size: int = 1,
    device: str | None = None,
    model_cache_dir: Path | str | None = None,
    log_fn=print,
) -> list[dict]:
    """
    Whisper で音声ファイルを文字起こしし、manifest（JSONL または CSV）を出力する。

    出力列は model_version で決まる（未指定時は従来の voice_design 挙動と互換）:
        v1 / v2          : text / audio_path のみ
        v3               : + speaker 列
        v3_voicedesign   : + caption 列
        v4               : + speaker 列 + caption 列（v4学習は話者とcaptionを同時学習できる）
        v5               : + speaker 列 + voice_captions,style_captions 列
                           （caption列は空で作り、emoji_caption --tag-caption（音声分析）で埋める）

    出力CSV ヘッダー: file_name,text[,speaker][,caption][,voice_captions,style_captions]
    出力JSONL: {"text": "...", "audio_path": "...", "speaker": "...", "caption": "..."}

    Parameters
    ----------
    input_path      : 単一ファイルまたはフォルダ
    output_manifest : 出力先ファイルパス（.jsonl / .csv）
    model_name      : Whisper モデル名（tiny / base / small / medium / large-v3 等）
    language        : 言語コード（ja / en / None=自動検出）
    speaker_id      : speaker列へ付与する話者ID（空でも列自体は出力される）
    voice_design    : 従来互換フラグ。model_version 未指定時に caption列を有効化
    voice_design_caption : caption仕様 'fixed' 時の固定captionテキスト
    model_version   : 対象モデルバージョン（v1/v2/v3/v3_voicedesign/v4/v5）。列仕様を決める
    caption_source  : caption列の内容仕様（fixed/transcript/acoustic）
    output_format   : "jsonl" または "csv"
    recursive       : フォルダを再帰的に検索するか
    batch_size      : バッチ処理数（faster-whisper 使用時に有効）
    device          : "cuda" / "cpu" / None=自動
    model_cache_dir : モデルのダウンロード・キャッシュ先ディレクトリ
                      None の場合は ~/.cache/huggingface/hub（HFデフォルト）
                      指定した場合はそのフォルダにモデルが保存される
    log_fn          : ログ出力関数

    Returns
    -------
    書き出したレコードのリスト
    """
    _require("faster_whisper", "faster-whisper")
    from faster_whisper import WhisperModel

    want_speaker, want_caption, want_caption_pair, caption_src = _resolve_manifest_columns(
        model_version, voice_design, speaker_id, voice_design_caption, caption_source, log_fn,
    )

    audio_files = _collect_audio_files(input_path, recursive)
    if not audio_files:
        log_fn(f"[WARN] 音声ファイルが見つかりません: {input_path}")
        return []

    # デバイス自動選択
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    # メモリガードレール: 利用可能メモリを見て compute_type を選ぶ（OOM防止）
    compute_type = _resolve_whisper_compute_type(model_name, device, log_fn)

    # モデルキャッシュディレクトリの準備
    download_root: str | None = None
    if model_cache_dir is not None:
        cache_path = Path(model_cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        download_root = str(cache_path)
        log_fn(f"Whisperモデルキャッシュ: {download_root}")

    log_fn(f"Whisperモデル読み込み: {model_name}  device={device}  compute={compute_type}")
    t_load = time.monotonic()
    if download_root:
        model = WhisperModel(model_name, device=device, compute_type=compute_type,
                             download_root=download_root)
    else:
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
    log_fn(f"Whisperモデル読み込み完了（{_fmt_elapsed(time.monotonic() - t_load)}）")

    if voice_design and speaker_id and not want_speaker:
        log_fn("[INFO] VoiceDesignモードのため speaker_id は無視します。")

    if output_manifest.exists():
        log_fn(f"[WARN][ガードレール] 既存のmanifest出力を上書きします: {output_manifest}")

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    total = len(audio_files)
    t_start = time.monotonic()

    for idx, audio_path in enumerate(audio_files, 1):
        log_fn(f"[{idx}/{total}] キャプション: {audio_path.name}")
        try:
            segments, info = model.transcribe(
                str(audio_path),
                language=language,
                beam_size=5,               # 精度重視
                best_of=5,
                temperature=0.0,           # greedy decoding（精度最大）
                vad_filter=True,           # VADフィルタで無音を除去
                vad_parameters={"min_silence_duration_ms": 300},
            )
            text = "".join(seg.text for seg in segments).strip()
        except Exception as e:
            log_fn(f"  [ERROR] 文字起こし失敗: {e}")
            continue

        if not text:
            log_fn(f"  [SKIP] テキストが空: {audio_path.name}")
            continue

        record: dict = {"text": text, "audio_path": str(audio_path)}
        if want_caption:
            if caption_src == "fixed":
                record["caption"] = str(voice_design_caption).strip()
            elif caption_src == "acoustic":
                record["caption"] = ""  # emoji_caption（音声分析）で後から埋める
            else:  # transcript
                record["caption"] = text
        if want_caption_pair:
            # v5: voice/style caption列は emoji_caption --tag-caption（音声分析）で後から埋める
            for col in V5_CAPTION_COLUMNS:
                record[col] = ""
        if want_speaker and (speaker_id or model_version):
            record["speaker"] = str(speaker_id).strip() if speaker_id else ""

        records.append(record)
        log_fn(f"  → {text[:80]}{'...' if len(text) > 80 else ''}")

    # ── 出力 ──
    fmt = output_format.lower()
    if fmt == "csv":
        # speaker/caption列はモデルバージョン仕様どおり出力（話者ID未入力でも列は維持）
        _write_csv(
            records, output_manifest,
            speaker_mode=want_speaker, caption_mode=want_caption,
            caption_pair_mode=want_caption_pair,
        )
    else:
        _write_jsonl(records, output_manifest)

    log_fn(f"\nキャプション完了: {len(records)}/{total} 件 → {output_manifest}（所要 {_fmt_elapsed(time.monotonic() - t_start)}）")
    return records


def _write_jsonl(records: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_csv(
    records: list[dict],
    path: Path,
    *,
    speaker_mode: bool = False,
    caption_mode: bool = False,
    caption_pair_mode: bool = False,
) -> None:
    """
    出力形式（列はモデルバージョン仕様で決まる）:
        file_name,text[,speaker][,caption][,voice_captions,style_captions]
      - speaker列 : speaker_mode=True、またはレコードにspeaker値が存在なら出力
      - caption列 : caption_mode=True、またはレコードにcaptionが存在なら出力
      - voice/style caption列 : caption_pair_mode=True、またはレコードに
        voice_captionsが存在なら出力（v5仕様）
      （v4では speaker列 と caption列 の両方を同時に出力する）
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        has_caption = caption_mode or any("caption" in rec for rec in records)
        has_caption_pair = caption_pair_mode or any(
            "voice_captions" in rec for rec in records
        )
        has_speaker = speaker_mode or any(
            "speaker" in rec or str(rec.get("speaker_id", "")).strip() != ""
            for rec in records
        )
        columns = ["file_name", "text"]
        if has_speaker:
            columns.append("speaker")
        if has_caption:
            columns.append("caption")
        if has_caption_pair:
            columns.extend(V5_CAPTION_COLUMNS)
        writer = csv.writer(f)
        writer.writerow(columns)
        for rec in records:
            file_name = Path(rec["audio_path"]).name  # フルパスからファイル名のみ抽出
            row = [file_name, rec.get("text", "")]
            if has_speaker:
                row.append(rec.get("speaker", rec.get("speaker_id", "")))
            if has_caption:
                row.append(rec.get("caption", ""))
            if has_caption_pair:
                for col in V5_CAPTION_COLUMNS:
                    value = rec.get(col, "")
                    if isinstance(value, (list, tuple)):
                        value = json.dumps(list(value), ensure_ascii=False)
                    row.append(value)
            writer.writerow(row)


# ─────────────────────────────────────────────────────────────────────────────
# 機能3: emoji_caption  音響特徴量抽出 + LLM 絵文字キャプション生成
# ─────────────────────────────────────────────────────────────────────────────

def _extract_acoustic_features(wav_path: Path) -> dict:
    """
    librosa で音響特徴量を抽出して辞書で返す。
    抽出項目:
      - pitch_mean_hz / pitch_std_hz : ピッチ（基本周波数）の平均・標準偏差
      - energy_mean / energy_std     : RMSエネルギーの平均・標準偏差
      - speech_rate_syllables_per_sec: 推定発話速度（音節数/秒）
      - zcr_mean                     : 零交差率（息交じり度の代理指標）
      - mfcc_delta_energy            : MFCCデルタのノルム（声の変化速度）
      - duration_sec                 : 発話時間
    """
    _require("librosa", "librosa")
    import librosa
    import numpy as np

    y, sr = librosa.load(str(wav_path), sr=None, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    # ── ピッチ ──
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
        sr=sr, frame_length=2048,
    )
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else f0
    voiced_f0 = voiced_f0[~np.isnan(voiced_f0)] if voiced_f0 is not None else np.array([])
    pitch_mean = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
    pitch_std  = float(np.std(voiced_f0))  if len(voiced_f0) > 0 else 0.0

    # ── RMSエネルギー ──
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    energy_mean = float(np.mean(rms))
    energy_std  = float(np.std(rms))

    # ── 零交差率 ──
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=512)[0]
    zcr_mean = float(np.mean(zcr))

    # ── MFCC デルタ（声の変化速度） ──
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta_energy = float(np.mean(np.linalg.norm(mfcc_delta, axis=0)))

    # ── 発話速度推定（onset をシラブルの代理として使用） ──
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    speech_rate = len(onset_frames) / duration if duration > 0 else 0.0

    return {
        "pitch_mean_hz": round(pitch_mean, 1),
        "pitch_std_hz": round(pitch_std, 1),
        "energy_mean": round(energy_mean, 4),
        "energy_std": round(energy_std, 4),
        "speech_rate_syllables_per_sec": round(speech_rate, 2),
        "zcr_mean": round(zcr_mean, 4),
        "mfcc_delta_energy": round(mfcc_delta_energy, 4),
        "duration_sec": round(duration, 2),
    }


def _fmt_elapsed(seconds: float) -> str:
    """経過秒数を 12.3s / 2m05s / 1h02m のような読みやすい文字列にする。"""
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _llm_create_with_progress(client, kwargs: dict, log_fn, *, api_provider: str, model: str,
                             heartbeat_sec: float = 15.0):
    """chat.completions.create を実行しながら、LLM待ちの沈黙を進捗ログで埋める。

    - 送信直前に [LLM] 送信行（待ち受けが長い場合の切り分け用）
    - 待機中は heartbeat_sec 秒ごとに経過時間付きハートビット（フリーズでないことの示標）
    - 応答完了で経過時間を記録
    例外はそのまま伝播させる（呼び出し側でエラーログを出している）。
    """
    import threading

    log_fn(f"  [LLM] リクエスト送信 → {api_provider} model={model} ...")
    started = time.monotonic()
    stop = threading.Event()

    def _heartbeat():
        while not stop.wait(heartbeat_sec):
            waited = _fmt_elapsed(time.monotonic() - started)
            log_fn(f"  [LLM] 応答待ち... 待機 {waited}（LLM生成中は正常な処理中です）")

    thread = threading.Thread(target=_heartbeat, daemon=True)
    thread.start()
    try:
        resp = client.chat.completions.create(**kwargs)
        log_fn(f"  [LLM] 応答取得（{_fmt_elapsed(time.monotonic() - started)}）")
        return resp
    finally:
        stop.set()
        thread.join(timeout=1.0)


def _call_llm_emoji(
    text: str,
    features: dict,
    api_provider: str,
    api_key: str = "",
    api_base_url: str = "",
    model_name: str = "",
    system_prompt: str = "",
    log_fn=print,
) -> str:
    """
    LLMにテキスト＋音響特徴量を渡して絵文字付きキャプションを返す。
    OpenAI互換APIを使用（LM Studio / Groq / OpenAI / Together AI）。
    system_prompt が空の場合は gui_setting/ の既定ファイルから読み込む。
    """
    try:
        from openai import OpenAI
    except ImportError:
        log_fn("[ERROR] openai パッケージが見つかりません。pip install openai")
        return text

    base_url = api_base_url or API_BASE_URLS.get(api_provider, "")
    model    = model_name   or API_DEFAULT_MODELS.get(api_provider, "")
    key      = api_key      or ("lm-studio" if api_provider == "lm_studio" else "")

    client = OpenAI(api_key=key, base_url=base_url)

    features_str = "\n".join(f"  {k}: {v}" for k, v in features.items())
    user_message = f"【テキスト】\n{text}\n\n【音響特徴量】\n{features_str}"

    # LM Studio はモデル名を起動中のものに合わせる必要があるが、
    # 多くの場合 model 指定不要（サーバー側で無視される）。
    # 空文字だと openai クライアントがエラーを出すので最低限の値を入れる。
    if not model:
        model = "local-model"

    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt or load_emoji_annotations()},
            {"role": "user",   "content": user_message},
        ],
        "temperature": 0.3,
        "max_tokens": 256,
    }

    try:
        resp = _llm_create_with_progress(
            client, kwargs, log_fn, api_provider=api_provider, model=model,
        )
        caption = resp.choices[0].message.content.strip()
        log_fn(f"  [LLM RAW] {repr(caption[:80])}")   # デバッグ: LLMの生返答を確認
        # 空返答の場合は元テキストをフォールバック
        return caption if caption else text
    except Exception as e:
        log_fn(f"  [LLM ERROR] {e}")
        return text  # 失敗時は元テキストをそのまま返す


def _strip_emoji_characters(text: str) -> str:
    """caption列向けに絵文字を除去する。

    注意: 日本語コードポイント（漢字・かな・読点など U+3000〜U+9FFF 台）を
    範囲に含めないこと。以前は U+24C2-U+1F251 の広すぎる範囲を使い、
    日本語文全体が絵文字扱いで除去されていた（空→除去前を返すフォールバックで
    結果的に絵文字が残る）。絵文字ブロックのみに限定する。
    """
    if not text:
        return ""
    emoji_re = re.compile(
        "["
        "\U0001F000-\U0001FAFF"   # 絵文字ブロック（記号・感情・交通・国旗・囲み文字等）
        "\U00002600-\U000027BF"   # 各種記号・デンゲバツ（☀❤✨等）
        "\U00002300-\U000023FF"   # 技術記号（⏸ ⏩等）
        "\U00002B00-\U00002BFF"   # 矢印・補助記号（⭐等）
        "\U000024C2"              # Ⓜ️
        "]",
        flags=re.UNICODE,
    )
    cleaned = emoji_re.sub("", text)
    cleaned = cleaned.replace("\u200d", "").replace("\ufe0f", "")
    return " ".join(cleaned.split()).strip()


def _call_llm_voice_caption(
    features: dict,
    api_provider: str,
    api_key: str = "",
    api_base_url: str = "",
    model_name: str = "",
    system_prompt: str = "",
    log_fn=print,
) -> str:
    """音響特徴量のみからcaption列向け音声描写文を生成する。
    文字起こしテキストは一切参照しない。
    system_prompt が空の場合は gui_setting/ の既定ファイルから読み込む。
    """
    try:
        from openai import OpenAI
    except ImportError:
        log_fn("[ERROR] openai パッケージが見つかりません。pip install openai")
        return ""

    base_url = api_base_url or API_BASE_URLS.get(api_provider, "")
    model = model_name or API_DEFAULT_MODELS.get(api_provider, "")
    key = api_key or ("lm-studio" if api_provider == "lm_studio" else "")
    client = OpenAI(api_key=key, base_url=base_url)

    if not features:
        log_fn("  [VOICE CAP SKIP] 音響特徴量が空のためcaptionを生成できません")
        return ""

    # 音響特徴量のみをuserメッセージに渡す（文字起こし内容は含めない）
    features_str = "\n".join(f"  {k}: {v}" for k, v in features.items())
    user_message = f"【音響特徴量】\n{features_str}"

    if not model:
        model = "local-model"

    try:
        resp = _llm_create_with_progress(
            client,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt or load_voice_analysis_caption_rules()},
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.2,
                "max_tokens": 120,
            },
            log_fn, api_provider=api_provider, model=model,
        )
        raw_content = resp.choices[0].message.content
        if raw_content is None:
            log_fn("  [VOICE CAP WARN] LLMがNoneを返しました（tool_call応答の可能性）")
            return ""
        raw_content = raw_content.strip()
        caption = _strip_emoji_characters(raw_content)
        # 絵文字除去後に空になった場合は除去前を返す
        if not caption and raw_content:
            caption = raw_content
        return caption
    except Exception as e:
        log_fn(f"  [VOICE CAP ERROR] {e}")
        return ""


_TAG_LINE_RE = re.compile(r"^\s*(VOICE|STYLE)\s*[:：]\s*(.*)$", flags=re.IGNORECASE)

_TAG_MAX_LEN = 200   # 上流 v5 検証は "Voice: "+caption が256トークン以内。本文は200文字に抑える
_TAG_MAX_COUNT = 4   # アノテーション仕様書の候補数上限（2〜4個。超過分は切捨て）

# インラインタグ（上流 irodori_tts/text_normalization.py の ANNOTATION_TAG_PATTERN と同一の正規表現）。
# dataset_tools は torch 非依存で動作させる必要があるため、同一パターンをローカルに置く。
_INLINE_TAG_RE = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")
_SCOPE_OPEN_RE = re.compile(r"<([A-Za-z_]+)>")
_SCOPE_CLOSE_RE = re.compile(r"</([A-Za-z_]+)>")
SCOPE_TAG_NAMES = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")


def _strip_inline_tags(text: str) -> str:
    """[..] フリータグと <..> スコープタグを除去し、読み上げ本文だけを残す。"""
    return _INLINE_TAG_RE.sub("", text)


def _sanitize_caption_list(values) -> list[str]:
    """LLM応答の caption 項目を安全な文字列リスト化する。

    str / list[str] を受け取り、各項目は絵文字除去・前後空白除去・_TAG_MAX_LEN 超の切詰め。
    空文字と重複を除き、高々 _TAG_MAX_COUNT 個まで残す（アノテーション仕様の2〜4候補）。
    """
    if isinstance(values, str):
        candidates = [values]
    elif isinstance(values, (list, tuple)):
        candidates = [v for v in values if isinstance(v, str)]
    else:
        return []
    result: list[str] = []
    for value in candidates:
        value = _strip_emoji_characters(value.strip())
        if len(value) > _TAG_MAX_LEN:
            value = value[:_TAG_MAX_LEN].rstrip()
        if value and value not in result:
            result.append(value)
    return result[:_TAG_MAX_COUNT]


def _serialize_caption_cell(captions: list[str]) -> str:
    """caption候補をCSVセルの値にする。

    0個 → 空文字（caption無し）、1個 → 平文、複数 → JSON文字列配列。
    prepare_manifest._parse_caption_list が同じ規約で読み戻せる。
    """
    if not captions:
        return ""
    if len(captions) == 1:
        return captions[0]
    return json.dumps(captions, ensure_ascii=False)


def _parse_tag_annotation_json(raw: str, log_fn=print):
    """JSON形式のタグcaption応答を解析する。

    想定（system_prompt_tag.txt の 出力規則）:
        {"transcript": "...", "voice_captions": [...], "style_captions": [...],
         "warnings": [...], "needs_review": false}
    Markdownフェンスは除去して許容。解析できない場合は None。
    成功時は {"voice": [...], "style": [...], "transcript": str|None} を返す。
    """
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    transcript = data.get("transcript")
    if not isinstance(transcript, str) or not transcript.strip():
        transcript = None
    # 品質管理（アノテーション仕様 §10）: LLM自身の Warning はログへ残す
    warnings = data.get("warnings")
    if isinstance(warnings, list):
        for w in warnings:
            if isinstance(w, str) and w.strip():
                log_fn(f"  [LLM warning] {w.strip()}")
    if data.get("needs_review") is True:
        log_fn("  [LLM warning] needs_review=true（要確認として生成されました）")
    return {
        "voice": _sanitize_caption_list(data.get("voice_captions")),
        "style": _sanitize_caption_list(data.get("style_captions")),
        "transcript": transcript,
    }


def _parse_tag_captions(raw: str) -> tuple[str, str]:
    """旧フォーマット（VOICE:/STYLE: 2行）のフォールバック解析。

    行头が VOICE:/STYLE:（大文字小文字・全角コロンは許容）の行のみ採用。
    本文は絵文字除去・前後空白除去。片方だけでも欠落時は空文字で返す。
    JSON応答が主形式だが、ローカルLLMの素朴な2行出力も受けられるように維持する。
    """
    if not raw:
        return "", ""
    voice = ""
    style = ""
    for line in raw.splitlines():
        m = _TAG_LINE_RE.match(line)
        if not m:
            continue
        key, value = m.group(1).upper(), m.group(2).strip()
        value = _strip_emoji_characters(value)
        if len(value) > _TAG_MAX_LEN:
            value = value[:_TAG_MAX_LEN].rstrip()
        if key == "VOICE":
            if not voice:
                voice = value
        else:
            if not style:
                style = value
    return voice, style


def _validated_tagged_text(original: str, tagged: str | None, log_fn=print) -> str:
    """LLMのtranscriptが「原文へタグを加えただけ」の場合のみ採用する（text列の完全性ガード）。

    条件: インラインタグを除去した本文が原文と（空白を詰めた形で）完全一致、
    スコープタグは SCOPE_TAG_NAMES の7種のみで開始・終了が個数対応すること。
    条件を満たさない場合は原文を返し、ログに理由を出す。
    """
    if not tagged or tagged.strip() == original.strip():
        return original
    norm = lambda s: re.sub(r"\s+", "", s)
    if norm(_strip_inline_tags(tagged)) != norm(original):
        log_fn("  [TAG GUARD] タグ除去後の本文が原文と一致しないため text列は原文を維持します")
        return original
    opens = _SCOPE_OPEN_RE.findall(tagged)
    closes = _SCOPE_CLOSE_RE.findall(tagged)
    for name in set(opens) | set(closes):
        if name not in SCOPE_TAG_NAMES or opens.count(name) != closes.count(name):
            log_fn(f"  [TAG GUARD] 未対応・不均衡なスコープタグ (<{name}>) のため text列は原文を維持します")
            return original
    log_fn("  [TAG] text列へインラインタグを挿入しました")
    return tagged


def _call_llm_tags(
    text: str,
    features: dict,
    api_provider: str,
    api_key: str = "",
    api_base_url: str = "",
    model_name: str = "",
    system_prompt: str = "",
    log_fn=print,
) -> tuple[list[str], list[str], str | None]:
    """文字起こしテキスト＋音響特徴量から v5 アノテーションを生成する。

    出力（アノテーション仕様・system_prompt_tag.txt 準拠）:
      - voice_captions / style_captions: 各2〜4候補（日本語・英語を含む）のリスト
      - tagged_text: インラインタグを挿入した本文（タグ無し・解析不能なら None）
    戻り値: (voice_captions, style_captions, tagged_text)。全体失敗時は ([], [], None)。
    声質・話し方は音響特徴量を根拠とする（文章意味からの推測はシステムプロンプトで禁止）。
    system_prompt が空の場合は gui_setting/ の既定ファイルから読み込む。
    """
    try:
        from openai import OpenAI
    except ImportError:
        log_fn("[ERROR] openai パッケージが見つかりません。pip install openai")
        return [], [], None

    if not features:
        log_fn("  [TAG CAP SKIP] 音響特徴量が空のためcaptionを生成できません")
        return [], [], None

    base_url = api_base_url or API_BASE_URLS.get(api_provider, "")
    model = model_name or API_DEFAULT_MODELS.get(api_provider, "")
    key = api_key or ("lm-studio" if api_provider == "lm_studio" else "")
    client = OpenAI(api_key=key, base_url=base_url)

    features_str = "\n".join(f"  {k}: {v}" for k, v in features.items())
    user_message = f"【テキスト】\n{text}\n\n【音響特徴量】\n{features_str}"

    if not model:
        model = "local-model"

    try:
        resp = _llm_create_with_progress(
            client,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt or load_tag_caption_rules()},
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.2,
                "max_tokens": 1200,
            },
            log_fn, api_provider=api_provider, model=model,
        )
        raw_content = resp.choices[0].message.content
        if raw_content is None:
            log_fn("  [TAG CAP WARN] LLMがNoneを返しました（tool_call応答の可能性）")
            return [], [], None
        raw_content = raw_content.strip()
        parsed = _parse_tag_annotation_json(raw_content, log_fn=log_fn)
        if parsed is not None:
            if parsed["transcript"] is None and not parsed["voice"] and not parsed["style"]:
                log_fn("  [TAG CAP WARN] JSONは解析できましたが項目が空です")
                return [], [], None
            return parsed["voice"], parsed["style"], parsed["transcript"]
        # フォールバック: 旧 VOICE:/STYLE: 2行形式（text列のタグ付けなし）
        voice, style = _parse_tag_captions(raw_content)
        if voice or style:
            log_fn("  [TAG CAP WARN] JSONでないため旧2行形式で解析しました")
            return ([voice] if voice else []), ([style] if style else []), None
        log_fn("  [TAG CAP WARN] JSON/VOICE:・STYLE: 形式で解析できませんでした")
        return [], [], None
    except Exception as e:
        log_fn(f"  [TAG CAP ERROR] {e}")
        return [], [], None


def emoji_caption(
    csv_path: Path,
    wav_dir: Path,
    *,
    api_provider: str = "lm_studio",
    api_key: str = "",
    api_base_url: str = "",
    model_name: str = "",
    voice_design: bool = False,
    model_version: str | None = None,
    voice_caption: bool = False,
    emoji_prompt_file=None,
    voice_prompt_file=None,
    tag_caption: bool = False,
    tag_prompt_file=None,
    retry_count: int = 2,
    log_fn=print,
) -> list[dict]:
    """
    CSVのtextと対応するwavから音響特徴量を抽出し、LLMで処理する。

    処理内容:
      - text列（v1〜v4）: 絵文字キャプション（EMOJI_ANNOTATIONSルール）
      - caption列（音声分析caption生成が有効な場合のみ）: 音声分析キャプション（VOICE_ANALYSIS_CAPTION_RULESルール）
        → 音響特徴量パラメーターのみを入力。文字起こし内容は一切参照しない。
      - voice_captions/style_captions列（v5・tag_caption有効時のみ）:
        音声スタイルキャプション（TAG_CAPTION_RULESルール）
        → 文字起こしテキストと音響特徴量パラメーターを入力に、各2〜4候補（日本語・英語）を生成。
          text列へは根拠のあるインラインタグ（[sigh] や <whisper>…</whisper>）だけを挿入する
          （タグ除去後の本文が原文と一致する場合のみ更新）。v5は絵文字caption不使用。

    入力CSV: file_name, text（必須カラム）
    出力CSV列仕様は model_version に従う:
      v1/v2          : file_name,text（絵文字付き）
      v3             : + speaker（変更なし）
      v3_voicedesign : + caption（voice_caption有効時は音声分析で生成、無効時は既存値維持）
      v4             : + speaker（維持） + caption（voice_caption有効時は音声分析で生成）
      v5             : + speaker（維持） + voice_captions,style_captions
                       （tag_caption有効時は音声分析で生成、無効時は既存値維持。
                        text列には根拠のあるインラインタグのみ挿入）
      未指定         : 従来の voice_design フラグ挙動と互換

    Parameters
    ----------
    csv_path      : 入力CSVファイルパス
    wav_dir       : wavファイルが格納されているフォルダ
    api_provider  : "lm_studio" / "groq" / "openai" / "together"
    api_key       : 外部APIキー（LM Studioは不要）
    api_base_url  : APIベースURL（省略時はデフォルトを使用）
    model_name    : 使用モデル名（省略時はデフォルトを使用）
    voice_design  : 従来互換フラグ。model_version 未指定時に音声分析captionを有効化
    model_version : 対象モデルバージョン（v1/v2/v3/v3_voicedesign/v4/v5）。列の保持仕様を決める
    voice_caption : caption列を音声分析で生成するか（caption列を持つバージョンでのみ有効）
    emoji_prompt_file : 絵文字キャプション用システムプロンプトtxtのパス（None=gui_setting/既定）
    voice_prompt_file : 音声分析キャプション用システムプロンプトtxtのパス（None=gui_setting/既定）
    tag_caption   : v5のvoice_captions/style_captions列を音声分析で生成するか（v5でのみ有効）
    tag_prompt_file : v5音声スタイルキャプション用システムプロンプトtxtのパス（None=gui_setting/既定）
    retry_count   : LLM呼び出し失敗時のリトライ回数
    log_fn        : ログ出力関数

    Returns
    -------
    処理済みレコードのリスト
    """
    if not csv_path.exists():
        log_fn(f"[ERROR] CSVファイルが見つかりません: {csv_path}")
        return []

    if model_version:
        if model_version not in MANIFEST_COLUMNS_FOR_VERSION:
            raise ValueError(
                f"model_version は {', '.join(MODEL_VERSION_KEYS)} のいずれかを指定してください: {model_version!r}"
            )
        cols = MANIFEST_COLUMNS_FOR_VERSION[model_version]
        want_caption_col = "caption" in cols
        want_caption_pair = "voice_captions" in cols
        keep_speaker = "speaker" in cols
        voice_analysis = bool(voice_caption) and want_caption_col
        tag_analysis = bool(tag_caption) and want_caption_pair
        if voice_caption and not want_caption_col:
            log_fn(f"[ガードレール] model_version={model_version} はcaption列を使用しないため --voice-caption は無視します")
        if tag_caption and not want_caption_pair:
            log_fn(f"[ガードレール] model_version={model_version} はvoice/style caption列を使用しないため --tag-caption は無視します")
        if want_caption_pair and not tag_caption:
            log_fn("[ガードレール] v5: --tag-caption 未指定のため voice/style caption列は既存値を維持します（空のまま）")
        # v5のtext列は絵文字caption不使用（声質・話し方はcaption列で条件付け）。textは不変。
        emoji_annotation = not want_caption_pair
    else:
        # 従来動作（レガシー互換）
        voice_analysis = voice_design
        want_caption_col = voice_design
        want_caption_pair = False
        tag_analysis = False
        keep_speaker = not voice_design
        emoji_annotation = True

    # システムプロンプト読み込み（gui_setting/ 等の外部テキストファイル）。
    # ファイル不存在・空は処理前に失敗させる（fail fast）。
    emoji_prompt = load_emoji_annotations(emoji_prompt_file) if emoji_annotation else ""
    voice_prompt = (
        load_voice_analysis_caption_rules(voice_prompt_file) if voice_analysis else ""
    )
    tag_prompt = load_tag_caption_rules(tag_prompt_file) if tag_analysis else ""

    # CSV読み込み
    records: list[dict] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "file_name" not in (reader.fieldnames or []) or "text" not in (reader.fieldnames or []):
            log_fn("[ERROR] CSVに file_name, text カラムが必要です。")
            return []
        records = list(reader)

    total = len(records)
    log_fn(f"対象件数: {total} 件  API: {api_provider}")

    results: list[dict] = []
    t_start = time.monotonic()
    for idx, rec in enumerate(records, 1):
        file_name = rec.get("file_name", "")
        text      = rec.get("text", "").strip()
        wav_path  = wav_dir / file_name

        log_fn(f"[{idx}/{total}] {file_name}")

        # 音響特徴量抽出
        if wav_path.exists():
            try:
                features = _extract_acoustic_features(wav_path)
                log_fn(f"  音響: pitch={features['pitch_mean_hz']}Hz "
                       f"energy={features['energy_mean']:.4f} "
                       f"rate={features['speech_rate_syllables_per_sec']}/s")
            except Exception as e:
                log_fn(f"  [WARN] 音響解析失敗: {e} → テキストのみでLLMに渡します")
                features = {}
        else:
            log_fn(f"  [WARN] wavファイルが見つかりません: {wav_path} → テキストのみ")
            features = {}

        # ── LLM呼び出し1: 絵文字キャプション（text列・v5では行わない） ──
        # EMOJI_ANNOTATIONSシステムプロンプトのみ使用。音声分析ルールとは完全分離。
        emoji_text = text
        if emoji_annotation:
            for attempt in range(retry_count + 1):
                emoji_text = _call_llm_emoji(
                    text, features,
                    api_provider=api_provider,
                    api_key=api_key,
                    api_base_url=api_base_url,
                    model_name=model_name,
                    system_prompt=emoji_prompt,
                    log_fn=log_fn,
                )
                if emoji_text is not None:
                    break
                if attempt < retry_count:
                    log_fn(f"  リトライ {attempt + 1}/{retry_count}")
                    time.sleep(1)

        # ── LLM呼び出し2: 音声分析キャプション（caption列・音声分析caption生成が有効な場合のみ） ──
        # VOICE_ANALYSIS_CAPTION_RULESシステムプロンプトのみ使用。
        # 文字起こしテキストは渡さず、音響特徴量パラメーターのみを入力とする。
        # 無効なバージョン（caption列なし / voice_caption無効）では実行しない。
        if voice_analysis:
            voice_caption_text = ""
            if features:
                voice_caption_text = _call_llm_voice_caption(
                    features,
                    api_provider=api_provider,
                    api_key=api_key,
                    api_base_url=api_base_url,
                    model_name=model_name,
                    system_prompt=voice_prompt,
                    log_fn=log_fn,
                )
            if not voice_caption_text:
                log_fn("  [WARN] 音声分析キャプション生成失敗。空文字列を設定します。")
                voice_caption_text = ""
            log_fn(f"  → text: {emoji_text}")
            log_fn(f"  → caption: {voice_caption_text}")
            updated = dict(rec)
            updated["text"] = emoji_text
            updated["caption"] = voice_caption_text
        else:
            # text列のみ絵文字付きに更新。speaker/caption列はそのまま維持。
            log_fn(f"  → text: {emoji_text}")
            updated = dict(rec)
            updated["text"] = emoji_text

        # ── LLM呼び出し3: v5タグcaption（text列のインラインタグ + voice_captions/style_captions列） ──
        # TAG_CAPTION_RULESシステムプロンプトのみ使用。音響特徴量を根拠に生成する。
        # text列は「タグ除去で原文と一致」し、スコープタグが7種規約に合う場合のみ更新する。
        # 絵文字caption（v1〜v4のtext注釈）はv5では使わない。
        if tag_analysis:
            voice_caps, style_caps, tagged_text = _call_llm_tags(
                text, features,
                api_provider=api_provider,
                api_key=api_key,
                api_base_url=api_base_url,
                model_name=model_name,
                system_prompt=tag_prompt,
                log_fn=log_fn,
            )
            if not voice_caps and not style_caps and tagged_text is None:
                log_fn("  [WARN] v5タグcaption生成失敗。caption列の既存値・text列を維持します。")
                updated["voice_captions"] = rec.get("voice_captions", "") or ""
                updated["style_captions"] = rec.get("style_captions", "") or ""
            else:
                new_text = _validated_tagged_text(text, tagged_text, log_fn=log_fn)
                if new_text != text:
                    updated["text"] = new_text
                    text = new_text
                if voice_caps:
                    updated["voice_captions"] = _serialize_caption_cell(voice_caps)
                if style_caps:
                    updated["style_captions"] = _serialize_caption_cell(style_caps)
                log_fn(f"  → text: {text}")
                log_fn(f"  → voice_captions: {updated.get('voice_captions', '')}")
                log_fn(f"  → style_captions: {updated.get('style_captions', '')}")

        results.append(updated)

    # CSV上書き保存（列仕様は model_version に従う）
    fieldnames = list(records[0].keys()) if records else ["file_name", "text"]
    if want_caption_col:
        # caption列を持つバージョン: 音声分析caption生成が無効なら既存のcaption値をそのまま維持する
        if "caption" not in fieldnames:
            fieldnames.append("caption")
    else:
        fieldnames = [f for f in fieldnames if f != "caption"]
    if want_caption_pair:
        # v5: voice/style caption列を持つ。音声分析が無効なら既存値をそのまま維持する
        for col in V5_CAPTION_COLUMNS:
            if col not in fieldnames:
                fieldnames.append(col)
        for r in results:
            for col in V5_CAPTION_COLUMNS:
                r.setdefault(col, "")
    else:
        fieldnames = [f for f in fieldnames if f not in V5_CAPTION_COLUMNS]
    if keep_speaker:
        # speaker列がなければ追加（話者ID未入力でもヘッダーは維持）
        if "speaker" not in fieldnames:
            fieldnames.append("speaker")
        for r in results:
            r.setdefault("speaker", "")
    else:
        fieldnames = [f for f in fieldnames if f != "speaker"]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    if tag_analysis:
        mode_label = "v5音声スタイルcaption生成（voice/style列・text列へインラインタグ挿入）"
    elif voice_analysis and keep_speaker:
        mode_label = "絵文字キャプション＋音声分析キャプション（speaker列維持）"
    elif voice_analysis:
        mode_label = "絵文字＋音声分析キャプション"
    else:
        mode_label = "絵文字キャプション（text列のみ）"
    log_fn(f"\n{mode_label}完了: {len(results)}/{total} 件 → {csv_path}（所要 {_fmt_elapsed(time.monotonic() - t_start)}）")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# pipeline: slice → caption を一括実行
# ─────────────────────────────────────────────────────────────────────────────

def pipeline(
    input_path: Path,
    slice_output: Path,
    output_manifest: Path,
    *,
    min_sec: float = 2.0,
    max_sec: float = 30.0,
    threshold: float = 0.5,
    min_silence_ms: int = 300,
    speech_pad_ms: int = 30,
    target_sr: int | None = None,
    model_name: str = DEFAULT_WHISPER_MODEL,
    language: str | None = "ja",
    speaker_id: str | None = None,
    voice_design: bool = False,
    voice_design_caption: str | None = None,
    model_version: str | None = None,
    caption_source: str | None = None,
    output_format: str = "jsonl",
    device: str | None = None,
    model_cache_dir: Path | str | None = None,
    log_fn=print,
) -> list[dict]:
    """スライス → キャプション を連続実行するパイプライン。"""
    log_fn("=" * 60)
    log_fn("STEP 1/2: 音声スライス")
    log_fn("=" * 60)
    sliced = slice_audio(
        input_path, slice_output,
        min_sec=min_sec, max_sec=max_sec,
        threshold=threshold, min_silence_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        target_sr=target_sr, recursive=False,
        device=device, log_fn=log_fn,
    )
    if not sliced:
        log_fn("[WARN] スライス結果が0件のためキャプションをスキップします。")
        return []

    log_fn("\n" + "=" * 60)
    log_fn("STEP 2/2: キャプション生成")
    log_fn("=" * 60)
    records = caption_audio(
        slice_output, output_manifest,
        model_name=model_name, language=language, speaker_id=speaker_id,
        voice_design=voice_design, voice_design_caption=voice_design_caption,
        model_version=model_version, caption_source=caption_source,
        output_format=output_format, recursive=False, device=device,
        model_cache_dir=model_cache_dir, log_fn=log_fn,
    )
    return records


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _add_slice_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input",  required=True, help="入力ファイルまたはフォルダ")
    p.add_argument("--output", required=True, help="スライス済みWAVの保存先フォルダ")
    p.add_argument("--min-sec",        type=float, default=2.0,  help="最小セグメント長（秒）[default: 2.0]")
    p.add_argument("--max-sec",        type=float, default=30.0, help="最大セグメント長（秒）[default: 30.0]")
    p.add_argument("--threshold",      type=float, default=0.5,  help="VAD発話判定閾値 0.0〜1.0 [default: 0.5]")
    p.add_argument("--min-silence-ms", type=int,   default=300,  help="無音と判定する最短時間ms [default: 300]")
    p.add_argument("--speech-pad-ms",  type=int,   default=30,   help="発話前後のパディングms [default: 30]")
    p.add_argument("--target-sr",      type=int,   default=None, help="出力リサンプルSR（省略=元のまま）")
    p.add_argument("--device",                     default=None, help="cuda / cpu（省略=自動）")
    p.add_argument("--recursive", action="store_true", help="フォルダを再帰検索")


def _add_caption_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", required=True, help="入力ファイルまたはフォルダ")
    p.add_argument("--output-manifest", required=True, help="出力manidestファイルパス")
    p.add_argument("--format", dest="output_format", choices=["jsonl", "csv"], default="jsonl",
                   help="出力フォーマット [default: jsonl]")
    p.add_argument("--model", default=DEFAULT_WHISPER_MODEL,
                   help=f"Whisperモデル名 [default: {DEFAULT_WHISPER_MODEL}]")
    p.add_argument("--language", default="ja", help="言語コード（ja/en/None=自動）[default: ja]")
    p.add_argument("--speaker-id", default=None, help="全ファイルに付与する話者ID（省略可）")
    p.add_argument("--voice-design", action="store_true",
                   help="[互換] VoiceDesignモード（model_version未指定時のcaption列出力フラグ）")
    p.add_argument("--voice-design-caption", default=None,
                   help="caption仕様 'fixed' 時に全ファイルへ付与するcaptionテキスト")
    p.add_argument("--model-version", choices=list(MODEL_VERSION_KEYS), default=None,
                   help="対象モデルバージョン別のmanifest列仕様 "
                        "(v1/v2=textのみ, v3=+speaker, v3_voicedesign=+caption, v4=+speaker+caption, "
                        "v5=+speaker+voice_captions+style_captions)。"
                        "未指定時は --voice-design による従来挙動")
    p.add_argument("--caption-source", choices=list(CAPTION_SOURCES), default=None,
                   help="caption列の内容仕様: fixed=固定テキスト / transcript=文字起こしそのまま / "
                        "acoustic=空で出力しemoji_caption(音声分析)で後から埋める")
    p.add_argument("--device", default=None, help="cuda / cpu（省略=自動）")
    p.add_argument("--model-cache-dir", default=None,
                   help="Whisperモデルのキャッシュ先ディレクトリ（省略=~/.cache/huggingface/hub）")
    p.add_argument("--recursive", action="store_true", help="フォルダを再帰検索")


def _add_emoji_caption_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--csv",     required=True, help="入力CSVファイルパス（file_name,text）")
    p.add_argument("--wav-dir", required=True, help="wavファイルが格納されているフォルダ")
    p.add_argument("--api",     default="lm_studio",
                   choices=["none", "lm_studio", "groq", "openai", "together"],
                   help="使用するAPIプロバイダー [default: lm_studio]")
    p.add_argument("--api-key",      default="", help="外部APIキー（LM Studioは不要）")
    p.add_argument("--api-base-url", default="", help="APIベースURL（省略=自動）")
    p.add_argument("--model",        default="", help="モデル名（省略=デフォルト）")
    p.add_argument("--voice-design", action="store_true",
                   help="[互換] VoiceDesignモード: caption列（音声分析）を生成する。省略時はtext列（絵文字）のみ")
    p.add_argument("--model-version", choices=list(MODEL_VERSION_KEYS), default=None,
                   help="対象モデルバージョン。出力CSVの列保持仕様を決める"
                        "（v4=speaker列維持+caption列、v5=speaker列維持+voice_captions/style_captions列、"
                        "v3=speaker列維持、v1/v2=両方なし）")
    p.add_argument("--voice-caption", action="store_true",
                   help="caption列を音声分析キャプションで生成・上書きする（caption列を持つバージョンでのみ有効）")
    p.add_argument("--tag-caption", action="store_true",
                   help="v5のvoice_captions/style_captions列（各2〜4候補・日英）を音声分析で生成・上書きし、"
                        "根拠のあるインラインタグをtext列へ挿入する（v5でのみ有効）")
    p.add_argument("--emoji-prompt-file", default=None,
                   help=f"絵文字キャプション用システムプロンプトtxt "
                        f"[default: {DEFAULT_EMOJI_PROMPT_FILE}]")
    p.add_argument("--voice-prompt-file", default=None,
                   help=f"音声分析キャプション用システムプロンプトtxt "
                        f"[default: {DEFAULT_VOICE_PROMPT_FILE}]")
    p.add_argument("--tag-prompt-file", default=None,
                   help=f"v5音声スタイルcaption用システムプロンプトtxt "
                        f"[default: {DEFAULT_TAG_PROMPT_FILE}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="音声スライス & Whisperキャプション & 絵文字キャプション ツール",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--gui", action="store_true", help="GUIモードで起動")
    sub = parser.add_subparsers(dest="command")

    # ── slice サブコマンド ──
    p_slice = sub.add_parser("slice", help="無音区間ベースで音声をスライス")
    _add_slice_args(p_slice)

    # ── caption サブコマンド ──
    p_cap = sub.add_parser("caption", help="Whisperで音声をキャプションしmanifest出力")
    _add_caption_args(p_cap)

    # ── pipeline サブコマンド ──
    p_pipe = sub.add_parser("pipeline", help="スライス → キャプションを一括実行")
    p_pipe.add_argument("--input",           required=True)
    p_pipe.add_argument("--slice-output",    required=True)
    p_pipe.add_argument("--output-manifest", required=True)
    p_pipe.add_argument("--format", dest="output_format", choices=["jsonl", "csv"], default="jsonl")
    p_pipe.add_argument("--min-sec",        type=float, default=2.0)
    p_pipe.add_argument("--max-sec",        type=float, default=30.0)
    p_pipe.add_argument("--threshold",      type=float, default=0.5)
    p_pipe.add_argument("--min-silence-ms", type=int,   default=300)
    p_pipe.add_argument("--speech-pad-ms",  type=int,   default=30)
    p_pipe.add_argument("--target-sr",      type=int,   default=None)
    p_pipe.add_argument("--model",          default=DEFAULT_WHISPER_MODEL)
    p_pipe.add_argument("--language",       default="ja")
    p_pipe.add_argument("--speaker-id",     default=None)
    p_pipe.add_argument("--voice-design", action="store_true")
    p_pipe.add_argument("--voice-design-caption", default=None)
    p_pipe.add_argument("--model-version", choices=list(MODEL_VERSION_KEYS), default=None)
    p_pipe.add_argument("--caption-source", choices=list(CAPTION_SOURCES), default=None)
    p_pipe.add_argument("--device",         default=None)
    p_pipe.add_argument("--model-cache-dir", default=None)

    # ── emoji_caption サブコマンド ──
    p_emoji = sub.add_parser("emoji_caption", help="CSVから絵文字キャプションを生成")
    _add_emoji_caption_args(p_emoji)

    args = parser.parse_args()

    # GUIモード
    if args.gui or args.command is None:
        _launch_gui()
        return

    if args.command == "slice":
        slice_audio(
            Path(args.input), Path(args.output),
            min_sec=args.min_sec, max_sec=args.max_sec,
            threshold=args.threshold, min_silence_ms=args.min_silence_ms,
            speech_pad_ms=args.speech_pad_ms,
            target_sr=args.target_sr, recursive=args.recursive,
            device=args.device,
        )

    elif args.command == "caption":
        lang = None if args.language.lower() in ("none", "auto", "") else args.language
        caption_audio(
            Path(args.input), Path(args.output_manifest),
            model_name=args.model, language=lang,
            speaker_id=args.speaker_id, output_format=args.output_format,
            voice_design=args.voice_design,
            voice_design_caption=args.voice_design_caption,
            model_version=args.model_version, caption_source=args.caption_source,
            recursive=args.recursive, device=args.device,
            model_cache_dir=args.model_cache_dir,
        )

    elif args.command == "pipeline":
        lang = None if args.language.lower() in ("none", "auto", "") else args.language
        pipeline(
            Path(args.input), Path(args.slice_output), Path(args.output_manifest),
            min_sec=args.min_sec, max_sec=args.max_sec,
            threshold=args.threshold, min_silence_ms=args.min_silence_ms,
            speech_pad_ms=args.speech_pad_ms,
            target_sr=args.target_sr,
            model_name=args.model, language=lang,
            speaker_id=args.speaker_id, output_format=args.output_format,
            voice_design=args.voice_design,
            voice_design_caption=args.voice_design_caption,
            model_version=args.model_version, caption_source=args.caption_source,
            device=args.device, model_cache_dir=args.model_cache_dir,
        )

    elif args.command == "emoji_caption":
        emoji_caption(
            Path(args.csv), Path(args.wav_dir),
            api_provider=args.api,
            api_key=args.api_key,
            api_base_url=args.api_base_url,
            model_name=args.model,
            voice_design=args.voice_design,
            model_version=args.model_version,
            voice_caption=args.voice_caption,
            emoji_prompt_file=args.emoji_prompt_file,
            voice_prompt_file=args.voice_prompt_file,
            tag_caption=args.tag_caption,
            tag_prompt_file=args.tag_prompt_file,
        )


# ─────────────────────────────────────────────────────────────────────────────
# GUI  (tkinter)
# ─────────────────────────────────────────────────────────────────────────────

def _launch_gui() -> None:
    """tkinter GUIを起動する。"""
    import tkinter as tk
    from tkinter import ttk, filedialog, scrolledtext

    root = tk.Tk()
    root.title("Dataset Tools")
    root.resizable(True, True)

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=10)

    # ── 共通ログウィジェット生成ヘルパー ──
    def _make_log(frame):
        log = scrolledtext.ScrolledText(frame, height=10, state="disabled",
                                        font=("Consolas", 9))
        log.pack(fill="both", expand=True, padx=5, pady=5)
        def write(msg):
            log.config(state="normal")
            log.insert("end", msg + "\n")
            log.see("end")
            log.config(state="disabled")
            root.update_idletasks()
        return write

    def _browse_file(var, filetypes=None):
        path = filedialog.askopenfilename(filetypes=filetypes or [("All", "*.*")])
        if path:
            var.set(path)

    def _browse_dir(var):
        path = filedialog.askdirectory()
        if path:
            var.set(path)

    def _browse_save(var, filetypes=None):
        path = filedialog.asksaveasfilename(filetypes=filetypes or [("All", "*.*")])
        if path:
            var.set(path)

    def _row(frame, label, widget, row):
        tk.Label(frame, text=label, anchor="w").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        widget.grid(row=row, column=1, sticky="ew", padx=5, pady=3)
        frame.columnconfigure(1, weight=1)

    # ══════════════════════════════════════════════════════
    # タブ1: スライス
    # ══════════════════════════════════════════════════════
    tab_slice = ttk.Frame(notebook)
    notebook.add(tab_slice, text="スライス")

    sf = ttk.LabelFrame(tab_slice, text="設定", padding=8)
    sf.pack(fill="x", padx=10, pady=5)

    s_input   = tk.StringVar()
    s_output  = tk.StringVar()
    s_min_sec = tk.StringVar(value="2.0")
    s_max_sec = tk.StringVar(value="30.0")
    s_thresh  = tk.StringVar(value="0.5")
    s_silence = tk.StringVar(value="300")
    s_pad     = tk.StringVar(value="30")
    s_device  = tk.StringVar(value="")

    for i, (lbl, var, btn) in enumerate([
        ("入力ファイル/フォルダ", s_input,  lambda: _browse_file(s_input) or _browse_dir(s_input)),
        ("出力フォルダ",         s_output, lambda: _browse_dir(s_output)),
    ]):
        e = tk.Entry(sf, textvariable=var, width=50)
        b = tk.Button(sf, text="参照", command=btn)
        _row(sf, lbl, e, i)
        b.grid(row=i, column=2, padx=5)

    for i, (lbl, var) in enumerate([
        ("最小秒数",     s_min_sec),
        ("最大秒数",     s_max_sec),
        ("VAD閾値",      s_thresh),
        ("最小無音ms",   s_silence),
        ("パディングms", s_pad),
        ("デバイス(cuda/cpu/空=自動)", s_device),
    ], start=2):
        _row(sf, lbl, tk.Entry(sf, textvariable=var, width=20), i)

    s_log = _make_log(tab_slice)

    def _run_slice():
        import threading
        def task():
            slice_audio(
                Path(s_input.get()), Path(s_output.get()),
                min_sec=float(s_min_sec.get()), max_sec=float(s_max_sec.get()),
                threshold=float(s_thresh.get()),
                min_silence_ms=int(s_silence.get()),
                speech_pad_ms=int(s_pad.get()),
                device=s_device.get() or None,
                log_fn=s_log,
            )
        threading.Thread(target=task, daemon=True).start()

    tk.Button(tab_slice, text="▶ スライス実行", command=_run_slice,
              bg="#4CAF50", fg="white", font=("", 11, "bold")).pack(pady=5)

    # ══════════════════════════════════════════════════════
    # タブ2: キャプション (Whisper)
    # ══════════════════════════════════════════════════════
    tab_cap = ttk.Frame(notebook)
    notebook.add(tab_cap, text="キャプション(Whisper)")

    cf = ttk.LabelFrame(tab_cap, text="設定", padding=8)
    cf.pack(fill="x", padx=10, pady=5)

    c_input   = tk.StringVar()
    c_output  = tk.StringVar()
    c_model   = tk.StringVar(value=DEFAULT_WHISPER_MODEL)
    c_lang    = tk.StringVar(value="ja")
    c_speaker = tk.StringVar(value="")
    c_format  = tk.StringVar(value="csv")
    c_device  = tk.StringVar(value="")

    for i, (lbl, var, is_save) in enumerate([
        ("入力フォルダ/ファイル", c_input,  False),
        ("出力manifestパス",     c_output, True),
    ]):
        e = tk.Entry(cf, textvariable=var, width=50)
        cmd = (lambda v=var: _browse_save(v, [("CSV","*.csv"),("JSONL","*.jsonl"),("All","*.*")])) \
              if is_save else (lambda v=var: _browse_dir(v))
        b = tk.Button(cf, text="参照", command=cmd)
        _row(cf, lbl, e, i)
        b.grid(row=i, column=2, padx=5)

    _row(cf, "Whisperモデル", tk.Entry(cf, textvariable=c_model, width=20), 2)
    _row(cf, "言語コード",    tk.Entry(cf, textvariable=c_lang,  width=10), 3)
    _row(cf, "話者ID(省略可)", tk.Entry(cf, textvariable=c_speaker, width=20), 4)
    _row(cf, "出力形式", ttk.Combobox(cf, textvariable=c_format,
         values=["csv","jsonl"], width=10, state="readonly"), 5)
    _row(cf, "デバイス(cuda/cpu/空=自動)", tk.Entry(cf, textvariable=c_device, width=15), 6)

    c_log = _make_log(tab_cap)

    def _run_caption():
        import threading
        def task():
            lang = None if c_lang.get().lower() in ("none","auto","") else c_lang.get()
            caption_audio(
                Path(c_input.get()), Path(c_output.get()),
                model_name=c_model.get(), language=lang,
                speaker_id=c_speaker.get() or None,
                output_format=c_format.get(),
                device=c_device.get() or None,
                log_fn=c_log,
            )
        threading.Thread(target=task, daemon=True).start()

    tk.Button(tab_cap, text="▶ キャプション実行", command=_run_caption,
              bg="#2196F3", fg="white", font=("", 11, "bold")).pack(pady=5)

    # ══════════════════════════════════════════════════════
    # タブ3: パイプライン
    # ══════════════════════════════════════════════════════
    tab_pipe = ttk.Frame(notebook)
    notebook.add(tab_pipe, text="パイプライン")

    pf = ttk.LabelFrame(tab_pipe, text="設定", padding=8)
    pf.pack(fill="x", padx=10, pady=5)

    p_input    = tk.StringVar()
    p_sliceout = tk.StringVar()
    p_manifest = tk.StringVar()
    p_model    = tk.StringVar(value=DEFAULT_WHISPER_MODEL)
    p_lang     = tk.StringVar(value="ja")
    p_format   = tk.StringVar(value="csv")

    for i, (lbl, var, is_save) in enumerate([
        ("入力音声ファイル",    p_input,    False),
        ("スライス出力フォルダ", p_sliceout, False),
        ("manifest出力パス",   p_manifest, True),
    ]):
        e = tk.Entry(pf, textvariable=var, width=50)
        cmd = (lambda v=var: _browse_save(v, [("CSV","*.csv"),("JSONL","*.jsonl")])) \
              if is_save else (lambda v=var: _browse_file(v) if i == 0 else _browse_dir(v))
        b = tk.Button(pf, text="参照", command=cmd)
        _row(pf, lbl, e, i)
        b.grid(row=i, column=2, padx=5)

    _row(pf, "Whisperモデル", tk.Entry(pf, textvariable=p_model, width=20), 3)
    _row(pf, "言語コード",    tk.Entry(pf, textvariable=p_lang,  width=10), 4)
    _row(pf, "出力形式", ttk.Combobox(pf, textvariable=p_format,
         values=["csv","jsonl"], width=10, state="readonly"), 5)

    p_log = _make_log(tab_pipe)

    def _run_pipeline():
        import threading
        def task():
            lang = None if p_lang.get().lower() in ("none","auto","") else p_lang.get()
            pipeline(
                Path(p_input.get()), Path(p_sliceout.get()), Path(p_manifest.get()),
                model_name=p_model.get(), language=lang,
                output_format=p_format.get(), log_fn=p_log,
            )
        threading.Thread(target=task, daemon=True).start()

    tk.Button(tab_pipe, text="▶ パイプライン実行", command=_run_pipeline,
              bg="#9C27B0", fg="white", font=("", 11, "bold")).pack(pady=5)

    # ══════════════════════════════════════════════════════
    # タブ4: 絵文字キャプション (新機能)
    # ══════════════════════════════════════════════════════
    tab_emoji = ttk.Frame(notebook)
    notebook.add(tab_emoji, text="🎭 絵文字キャプション")

    ef = ttk.LabelFrame(tab_emoji, text="ファイル設定", padding=8)
    ef.pack(fill="x", padx=10, pady=5)

    e_csv     = tk.StringVar()
    e_wavdir  = tk.StringVar()

    for i, (lbl, var, is_file) in enumerate([
        ("入力CSV（file_name,text）", e_csv,    True),
        ("wavファイルフォルダ",        e_wavdir, False),
    ]):
        ent = tk.Entry(ef, textvariable=var, width=50)
        cmd = (lambda v=var: _browse_file(v, [("CSV","*.csv"),("All","*.*")])) \
              if is_file else (lambda v=var: _browse_dir(v))
        b = tk.Button(ef, text="参照", command=cmd)
        _row(ef, lbl, ent, i)
        b.grid(row=i, column=2, padx=5)

    # システムプロンプトファイル（外部テキスト参照。既定=gui_setting/内の初期テキスト）
    e_eprompt = tk.StringVar(value=str(DEFAULT_EMOJI_PROMPT_FILE))
    e_vprompt = tk.StringVar(value=str(DEFAULT_VOICE_PROMPT_FILE))
    e_tprompt = tk.StringVar(value=str(DEFAULT_TAG_PROMPT_FILE))
    for i, (lbl, var) in enumerate([
        ("システムプロンプト(絵文字)ファイル", e_eprompt),
        ("システムプロンプト(音声分析)ファイル", e_vprompt),
        ("システムプロンプト(v5音声スタイル)ファイル", e_tprompt),
    ], start=2):
        ent = tk.Entry(ef, textvariable=var, width=50)
        b = tk.Button(ef, text="参照",
                      command=lambda v=var: _browse_file(v, [("テキスト", "*.txt"), ("All", "*.*")]))
        _row(ef, lbl, ent, i)
        b.grid(row=i, column=2, padx=5)

    # 対象モデルバージョン・caption生成設定（未指定=従来動作のまま）
    e_modelver = tk.StringVar(value="")
    e_voicecap = tk.BooleanVar(value=False)
    e_tagcap = tk.BooleanVar(value=False)
    ver_combo = ttk.Combobox(ef, textvariable=e_modelver, width=15, state="readonly",
                             values=[""] + list(MODEL_VERSION_KEYS))
    _row(ef, "対象モデルバージョン（空=従来動作）", ver_combo, 5)
    tk.Checkbutton(
        ef, text="v3-VoiceDesign/v4: caption列を音声分析で生成（--voice-caption）",
        variable=e_voicecap,
    ).grid(row=6, column=0, columnspan=3, sticky="w", padx=4)
    tk.Checkbutton(
        ef, text="v5: voice/style caption列（各2〜4候補・日英）を生成し、text列へインラインタグ挿入（--tag-caption）",
        variable=e_tagcap,
    ).grid(row=7, column=0, columnspan=3, sticky="w", padx=4)

    # API設定フレーム
    af = ttk.LabelFrame(tab_emoji, text="API設定", padding=8)
    af.pack(fill="x", padx=10, pady=5)

    e_api      = tk.StringVar(value="なし（従来通り）")
    e_apikey   = tk.StringVar(value="")
    e_baseurl  = tk.StringVar(value="")
    e_model    = tk.StringVar(value="")
    e_lm_model = tk.StringVar(value="")

    # API選択プルダウン
    api_label_to_key = API_PROVIDERS  # {"なし（従来通り）": "none", ...}
    api_combo = ttk.Combobox(
        af, textvariable=e_api,
        values=list(api_label_to_key.keys()),
        state="readonly", width=30,
    )
    _row(af, "APIプロバイダー", api_combo, 0)

    # 動的に表示切り替えするフレーム
    api_detail_frame = ttk.Frame(af)
    api_detail_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=3)
    af.columnconfigure(1, weight=1)

    lbl_apikey  = tk.Label(api_detail_frame, text="APIキー", anchor="w")
    ent_apikey  = tk.Entry(api_detail_frame, textvariable=e_apikey, width=40, show="*")
    lbl_baseurl = tk.Label(api_detail_frame, text="ベースURL（省略=自動）", anchor="w")
    ent_baseurl = tk.Entry(api_detail_frame, textvariable=e_baseurl, width=40)
    lbl_model   = tk.Label(api_detail_frame, text="モデル名（省略=デフォルト）", anchor="w")
    ent_model   = tk.Entry(api_detail_frame, textvariable=e_model, width=40)

    def _refresh_api_fields(*_):
        key = api_label_to_key.get(e_api.get(), "none")
        # 全ウィジェットを一度非表示
        for w in api_detail_frame.winfo_children():
            w.grid_forget()

        if key == "none":
            tk.Label(api_detail_frame,
                     text="LLM処理なし：CSVのtextをcaptionにそのままコピーします",
                     fg="gray").grid(row=0, column=0, columnspan=2, sticky="w", padx=5)
            return

        row = 0
        if key != "lm_studio":
            lbl_apikey.grid( row=row, column=0, sticky="w", padx=5, pady=2)
            ent_apikey.grid( row=row, column=1, sticky="ew", padx=5, pady=2)
            row += 1

        lbl_baseurl.grid(row=row, column=0, sticky="w", padx=5, pady=2)
        ent_baseurl.grid(row=row, column=1, sticky="ew", padx=5, pady=2)
        row += 1

        lbl_model.grid(row=row, column=0, sticky="w", padx=5, pady=2)
        ent_model.grid(row=row, column=1, sticky="ew", padx=5, pady=2)

        # デフォルトモデルをヒント表示
        default_m = API_DEFAULT_MODELS.get(key, "")
        ent_model.config(fg="black")
        if not e_model.get():
            ent_model.delete(0, "end")
            ent_model.insert(0, default_m)

        api_detail_frame.columnconfigure(1, weight=1)

    api_combo.bind("<<ComboboxSelected>>", _refresh_api_fields)
    _refresh_api_fields()  # 初期表示

    e_log = _make_log(tab_emoji)

    def _run_emoji():
        import threading
        api_key_str = api_label_to_key.get(e_api.get(), "none")

        if api_key_str == "none":
            # なし：textをそのままcaptionにコピー
            def task_none():
                csv_path = Path(e_csv.get())
                if not csv_path.exists():
                    e_log(f"[ERROR] CSVが見つかりません: {csv_path}")
                    return
                rows = []
                with open(csv_path, encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    fieldnames = list(reader.fieldnames or [])
                    rows = list(reader)
                if "caption" not in fieldnames:
                    fieldnames.append("caption")
                for r in rows:
                    r["caption"] = r.get("text", "")
                with open(csv_path, "w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                e_log(f"完了: textをcaptionにコピーしました ({len(rows)}件) → {csv_path}")
            threading.Thread(target=task_none, daemon=True).start()
            return

        def task():
            emoji_caption(
                Path(e_csv.get()), Path(e_wavdir.get()),
                api_provider=api_key_str,
                api_key=e_apikey.get(),
                api_base_url=e_baseurl.get(),
                model_name=e_model.get(),
                model_version=e_modelver.get().strip() or None,
                voice_caption=e_voicecap.get(),
                tag_caption=e_tagcap.get(),
                emoji_prompt_file=e_eprompt.get().strip() or None,
                voice_prompt_file=e_vprompt.get().strip() or None,
                tag_prompt_file=e_tprompt.get().strip() or None,
                log_fn=e_log,
            )
        threading.Thread(target=task, daemon=True).start()

    tk.Button(tab_emoji, text="▶ 絵文字キャプション実行", command=_run_emoji,
              bg="#FF5722", fg="white", font=("", 11, "bold")).pack(pady=8)

    root.mainloop()


if __name__ == "__main__":
    main()
