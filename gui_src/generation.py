"""generation. gui_src へ分割された GUI 機能モジュール（gradio_app.py 由来）。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from gui_src.paths import FIXED_SECONDS, OUTPUTS_DIR
from gui_src.runtime import (
    _build_runtime_key,
    _codec_repo_for_latent_dim,
    _detect_model_version_from_runtime,
    _peek_model_version_from_checkpoint,
    _resolve_checkpoint_path_infer,
)
from gui_src.utils import (
    _coerce_gradio_file_path,
    _format_timings,
    _parse_optional_float,
    _parse_optional_int,
    _resolve_ref_wavs,
)
from irodori_tts import model_version
from irodori_tts.inference_runtime import (
    RuntimeKey as V5RuntimeKey,
)
from irodori_tts.inference_runtime import (
    SamplingRequest as V5SamplingRequest,
)
from irodori_tts.inference_runtime import (
    get_cached_runtime as get_v5_cached_runtime,
)
from irodori_tts.inference_runtime import (
    save_wav as save_wav_v5,
)
from irodori_tts.legacy_v4.inference_runtime import (
    SamplingRequest,
    get_cached_runtime,
    save_wav,
)


def _run_generation(
    checkpoint, model_device, model_precision, codec_device, codec_precision, enable_watermark,
    lora_adapter, lora_scale, lora_disabled_modules_raw,
    text, caption_text, uploaded_audio, spk_ref_latent_path, spk_ref_embed_path,
    num_steps, seed_raw, t_schedule_mode, sway_coeff,
    cfg_guidance_mode, cfg_scale_text, cfg_scale_speaker,
    cfg_scale_caption,
    cfg_scale_raw, cfg_min_t, cfg_max_t, context_kv_cache,
    max_caption_len_raw,
    truncation_factor_raw, rescale_k_raw, rescale_sigma_raw,
    speaker_kv_scale_raw, speaker_kv_min_t_raw, speaker_kv_max_layers_raw,
    num_candidates: int = 1,
    multiline_mode: str = "デフォルト",
    silence_sec: float = 0.1,
    # v5専用入力（v5チェックポイント時のみ使用。フォーク拡張: 版数ディスパッチ）
    v5_voice_caption: str = "",
    v5_style_caption: str = "",
    v5_original_text: str = "",
    v5_continuation_wav: object = None,
    v5_max_seconds_raw: str = "",
    v5_split_rare_tokens: bool = False,
    v5_cfg_scale_voice: float = 3.0,
    v5_cfg_scale_style: float = 5.0,
    v5_cfg_scale_tag: float = 5.0,
) -> tuple[list[tuple[str, str]], str, str]:
    def stdout_log(msg: str) -> None:
        print(msg, flush=True)

    # ckpt設定からモデル版数を判定し、v5は上流v5ランタイム、v1〜v4はlegacyランタイムへ
    # ディスパッチする（infer.pyと同じ規則。フォーク拡張: 版数ディスパッチ）。
    _ckpt_path = _resolve_checkpoint_path_infer(str(checkpoint).strip())
    _is_v5 = _peek_model_version_from_checkpoint(_ckpt_path) == "v5"
    if _is_v5:
        _v5_info = model_version.version_info("v5")
        auto_codec_repo = _v5_info.codec_repo
        runtime_key = V5RuntimeKey(
            checkpoint=_ckpt_path,
            model_device=str(model_device),
            codec_repo=auto_codec_repo,
            model_precision=str(model_precision),
            codec_device=str(codec_device),
            codec_precision=str(codec_precision),
            split_rare_tokens=bool(v5_split_rare_tokens),
            enable_watermark=bool(enable_watermark),
        )
        # v5のLoRAはSamplingRequest.lora_adapterでアダプタ単位に適用する
        _v5_lora_path = None
        _la = str(lora_adapter).strip() if lora_adapter else ""
        if _la and _la != "（なし）":
            _lp = Path(_la)
            if _lp.is_dir() and (_lp / "adapter_config.json").exists():
                _v5_lora_path = str(_lp)
    else:
        # ロード済みモデルの codec_repo を優先使用（v1/v2 自動対応）
        info = _detect_model_version_from_runtime()
        auto_codec_repo = (
            info[1] if info is not None
            else _codec_repo_for_latent_dim(32)  # フォールバック: v2
        )
        runtime_key = _build_runtime_key(
            checkpoint, model_device, model_precision,
            codec_device, codec_precision, enable_watermark,
            lora_adapter, codec_repo=auto_codec_repo,
        )
    if str(text).strip() == "":
        raise ValueError("テキストを入力してください。")

    cfg_scale        = _parse_optional_float(cfg_scale_raw, "cfg_scale")
    max_caption_len  = _parse_optional_int(max_caption_len_raw, "max_caption_len")
    truncation_factor= _parse_optional_float(truncation_factor_raw, "truncation_factor")
    rescale_k        = _parse_optional_float(rescale_k_raw, "rescale_k")
    rescale_sigma    = _parse_optional_float(rescale_sigma_raw, "rescale_sigma")
    speaker_kv_scale = _parse_optional_float(speaker_kv_scale_raw, "speaker_kv_scale")
    speaker_kv_min_t = _parse_optional_float(speaker_kv_min_t_raw, "speaker_kv_min_t")
    speaker_kv_max_layers = _parse_optional_int(speaker_kv_max_layers_raw, "speaker_kv_max_layers")
    seed = _parse_optional_int(seed_raw, "seed")

    if _is_v5 and cfg_scale is not None:
        # v5のSamplingRequestには一括上書きフィールドがないため、
        # テキスト・話者スケールを同値にして同じ挙動を再現する。
        cfg_scale_text = float(cfg_scale)
        cfg_scale_speaker = float(cfg_scale)

    # lora_disabled_modules: カンマ区切り文字列 → tuple[str, ...]
    _disabled_raw = str(lora_disabled_modules_raw).strip() if lora_disabled_modules_raw else ""
    lora_disabled_modules: tuple[str, ...] = (
        tuple(m.strip() for m in _disabled_raw.split(",") if m.strip())
        if _disabled_raw else ()
    )

    # 参照音声の優先順位: Speaker Inversion embedding > スピーカーライブラリ > 直接アップロード > no-reference
    _spk_embed = str(spk_ref_embed_path).strip() if spk_ref_embed_path else ""
    _spk_pt = str(spk_ref_latent_path).strip() if spk_ref_latent_path else ""
    ref_latent_path: str | None = None
    ref_embed_path: str | None = None
    ref_wavs: list[str] = []

    if _spk_embed and Path(_spk_embed).is_file():
        ref_embed_path = _spk_embed
        no_ref = False
    elif _spk_pt and Path(_spk_pt).is_file():
        ref_latent_path = _spk_pt
        no_ref = False
    else:
        # 複数参照音声: 表示順（ドラッグで並び替え可）で連結して使用（上流の ref_wavs 仕様）
        ref_wavs = _resolve_ref_wavs(uploaded_audio)
        no_ref = not ref_wavs
    if ref_wavs:
        stdout_log(f"[gradio] reference clips: {len(ref_wavs)}")

    # ── 改行分割モードの判定 ────────────────────────────────────────
    _multiline_mode = str(multiline_mode).strip()
    _use_multiline = _multiline_mode in (
        "改行ごとに連続生成で終了",
        "改行ごとに連続生成後に連結",
    )
    _use_concat = _multiline_mode == "改行ごとに連続生成後に連結"

    # 改行分割モード時は候補数を強制的に1に固定
    if _use_multiline:
        num_candidates = 1
    else:
        num_candidates = max(1, int(num_candidates))

    if _is_v5:
        runtime, reloaded = get_v5_cached_runtime(runtime_key)
    else:
        runtime, reloaded = get_cached_runtime(runtime_key)
    stdout_log(f"[gradio] runtime: {'reloaded' if reloaded else 'reused'}")
    # v5のcaptionはvoice/style分割の専用欄を使うため、legacyのcaption条件は使わない
    use_voice_design = (not _is_v5) and bool(getattr(runtime.model_cfg, "use_caption_condition", False))
    caption_value = str(caption_text).strip() if use_voice_design and caption_text is not None else ""

    # モデルバージョン情報をログに記録
    if _is_v5:
        _ver_str = f"{_v5_info.label} (latent_dim={_v5_info.latent_dim})"
    else:
        _ver_info = _detect_model_version_from_runtime()
        _ver_str = f"{_ver_info[0]} (latent_dim={_ver_info[2]})" if _ver_info else "unknown"
    stdout_log(f"[gradio] model_version: {_ver_str}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    gallery_items: list[tuple[str, str]] = []
    all_detail_lines: list[str] = [
        "runtime: reloaded" if reloaded else "runtime: reused",
        f"model_version: {_ver_str}",
        f"multiline_mode: {_multiline_mode}",
    ]
    if not _is_v5 and runtime_key.lora_path:
        all_detail_lines.append(f"lora: {Path(runtime_key.lora_path).name}")
    elif _is_v5 and _v5_lora_path:
        all_detail_lines.append(
            f"lora: {Path(_v5_lora_path).name} "
            f"(scale={float(lora_scale)}, disabled={', '.join(lora_disabled_modules) or '無し'})"
        )
    if _is_v5:
        # v5のウォーターマークは上流では無条件だが、フォークでは check box と同じ flag
        # で制御する（Phase A1）。
        all_detail_lines.append(
            "watermark: " + ("有効（利用可能な場合に適用）" if enable_watermark else "無効")
        )
    last_timing_text = ""
    _save_wav = save_wav_v5 if _is_v5 else save_wav

    # ── 共通のsynthesize呼び出しヘルパー ───────────────────────────
    def _synthesize_line(line_text: str, line_seed) -> object:
        request_seconds = None if getattr(runtime.model_cfg, "use_duration_predictor", False) else FIXED_SECONDS
        # 0 は自動設定（MeanFlow=4 / RF=40）。ランタイムの自動選択に委ねる。
        request_steps = None if int(num_steps) <= 0 else int(num_steps)
        if _is_v5:
            # v5パス: voice/style分割caption・continuation・秒上限（上流のrequestフィールド）
            _voice = str(v5_voice_caption).strip() if v5_voice_caption else ""
            _style = str(v5_style_caption).strip() if v5_style_caption else ""
            _orig_text = str(v5_original_text).strip() if v5_original_text else ""
            _cont_wav = _coerce_gradio_file_path(v5_continuation_wav)
            if bool(_cont_wav) != bool(_orig_text):
                raise ValueError(
                    "continuation 生成には continuation元テキスト と continuation元音声 の両方が必要です。"
                )
            return runtime.synthesize(
                V5SamplingRequest(
                    text=str(line_text),
                    ref_wavs=ref_wavs or None, ref_latent=ref_latent_path,
                    ref_embed=ref_embed_path,
                    voice_caption=_voice or None, style_caption=_style or None,
                    original_text=_orig_text or None, continuation_wav=_cont_wav or None,
                    max_seconds=_parse_optional_float(v5_max_seconds_raw, "max_seconds"),
                    seconds=request_seconds, duration_scale=1.0,
                    max_ref_seconds=None, max_text_len=None,
                    num_steps=request_steps, seed=line_seed, num_candidates=1,
                    cfg_guidance_mode=str(cfg_guidance_mode),
                    cfg_scale_text=float(cfg_scale_text),
                    cfg_scale_speaker=float(cfg_scale_speaker),
                    cfg_scale_voice=float(v5_cfg_scale_voice),
                    cfg_scale_style=float(v5_cfg_scale_style),
                    cfg_scale_tag=float(v5_cfg_scale_tag),
                    cfg_min_t=float(cfg_min_t), cfg_max_t=float(cfg_max_t),
                    truncation_factor=truncation_factor, rescale_k=rescale_k, rescale_sigma=rescale_sigma,
                    context_kv_cache=bool(context_kv_cache),
                    speaker_kv_scale=speaker_kv_scale, speaker_kv_min_t=speaker_kv_min_t,
                    speaker_kv_max_layers=speaker_kv_max_layers,
                    t_schedule_mode=str(t_schedule_mode), sway_coeff=float(sway_coeff),
                    trim_tail=True,
                    lora_adapter=_v5_lora_path,
                    # v5のLoRA scale/無効化はフォーク拡張（レガシーと同じ意味。Phase A2）
                    lora_scale=float(lora_scale),
                    lora_disabled_modules=lora_disabled_modules,
                ),
                log_fn=stdout_log,
            )
        return runtime.synthesize(
            SamplingRequest(
                text=str(line_text), ref_wavs=ref_wavs or None, ref_latent=ref_latent_path, no_ref=bool(no_ref),
                ref_embed=ref_embed_path,
                t_schedule_mode=str(t_schedule_mode), sway_coeff=float(sway_coeff),
                seconds=request_seconds, duration_scale=1.0, max_ref_seconds=None, max_text_len=None,
                caption=caption_value or None,
                max_caption_len=max_caption_len,
                num_steps=request_steps,
                seed=line_seed,
                cfg_guidance_mode=str(cfg_guidance_mode),
                cfg_scale_text=float(cfg_scale_text),
                cfg_scale_caption=float(cfg_scale_caption),
                cfg_scale_speaker=float(cfg_scale_speaker),
                cfg_scale=cfg_scale, cfg_min_t=float(cfg_min_t), cfg_max_t=float(cfg_max_t),
                truncation_factor=truncation_factor, rescale_k=rescale_k, rescale_sigma=rescale_sigma,
                context_kv_cache=bool(context_kv_cache),
                speaker_kv_scale=speaker_kv_scale, speaker_kv_min_t=speaker_kv_min_t,
                speaker_kv_max_layers=speaker_kv_max_layers, trim_tail=True,
                lora_scale=float(lora_scale) if runtime_key.lora_path else 1.0,
                lora_disabled_modules=lora_disabled_modules if runtime_key.lora_path else (),
            ),
            log_fn=stdout_log,
        )

    # ── 改行分割モード ──────────────────────────────────────────────
    if _use_multiline:
        import torch as _torch

        lines = [ln for ln in str(text).split("\n") if ln.strip()]
        if not lines:
            raise ValueError("有効なテキスト行がありません。")

        all_detail_lines.append(f"分割行数: {len(lines)}")
        if _use_concat:
            all_detail_lines.append(f"無音区間: {silence_sec:.1f}秒")

        line_results = []
        for li, line in enumerate(lines):
            line_seed = None if seed is None else (seed + li)
            stdout_log(f"[gradio] generating line {li + 1}/{len(lines)}: {line[:40]!r} ...")
            result = _synthesize_line(line, line_seed)
            line_results.append(result)
            all_detail_lines.append(
                f"[行 {li + 1}] seed={result.used_seed}  text={line[:40]!r}"
            )
            for msg in result.messages:
                all_detail_lines.append(f"  {msg}")
            last_timing_text = _format_timings(result.stage_timings, result.total_to_decode)

        if _use_concat:
            # ── 連結モード: 無音区間を挟んで1ファイルに結合 ──────────
            sample_rate = line_results[0].sample_rate
            silence_samples = int(silence_sec * sample_rate)

            audio_segments = []
            for li, result in enumerate(line_results):
                audio_segments.append(result.audio.float())
                if li < len(line_results) - 1 and silence_samples > 0:
                    silence_tensor = _torch.zeros(
                        result.audio.shape[0] if result.audio.dim() > 1 else 1,
                        silence_samples,
                        dtype=_torch.float32,
                    ) if result.audio.dim() > 1 else _torch.zeros(
                        silence_samples,
                        dtype=_torch.float32,
                    )
                    audio_segments.append(silence_tensor)

            if line_results[0].audio.dim() > 1:
                concatenated = _torch.cat(audio_segments, dim=-1)
            else:
                concatenated = _torch.cat(audio_segments, dim=0)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = _save_wav(
                OUTPUTS_DIR / f"sample_{stamp}_concat.wav",
                concatenated,
                sample_rate,
            )
            caption = f"連結音声  {len(lines)}行  無音{silence_sec:.1f}秒"
            gallery_items.append((str(out_path), caption))
            all_detail_lines.append(f"連結保存: {out_path}")
            stdout_log(f"[gradio] concatenated saved: {out_path}")

        else:
            # ── 個別保存モード: 行ごとに別ファイルとして保存 ──────────
            stamp_base = datetime.now().strftime("%Y%m%d_%H%M%S")
            for li, result in enumerate(line_results):
                out_path = _save_wav(
                    OUTPUTS_DIR / f"sample_{stamp_base}_line{li + 1}.wav",
                    result.audio.float(),
                    result.sample_rate,
                )
                caption = f"行 {li + 1}  seed={result.used_seed}"
                gallery_items.append((str(out_path), caption))
                all_detail_lines.append(f"[行 {li + 1}] saved={out_path}")
                stdout_log(f"[gradio] line {li + 1} saved: {out_path}")

    # ── 通常モード（デフォルト） ────────────────────────────────────
    else:
        for i in range(num_candidates):
            candidate_seed = None if seed is None else (seed + i)
            stdout_log(f"[gradio] generating candidate {i + 1}/{num_candidates} ...")

            result = _synthesize_line(str(text), candidate_seed)

            stamp    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = _save_wav(
                OUTPUTS_DIR / f"sample_{stamp}_c{i + 1}.wav",
                result.audio.float(),
                result.sample_rate,
            )
            caption = f"候補 {i + 1}  seed={result.used_seed}"
            gallery_items.append((str(out_path), caption))

            all_detail_lines.append(
                f"[候補 {i + 1}] seed={result.used_seed}  saved={out_path}"
            )
            for msg in result.messages:
                all_detail_lines.append(f"  {msg}")

            last_timing_text = _format_timings(result.stage_timings, result.total_to_decode)
            stdout_log(f"[gradio] candidate {i + 1} saved: {out_path}")

    detail_text = "\n".join(all_detail_lines)
    return gallery_items, detail_text, last_timing_text
