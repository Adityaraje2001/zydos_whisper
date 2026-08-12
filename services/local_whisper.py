"""Local Hugging Face Transformers Whisper transcription."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Optional

from loguru import logger

_PIPELINE = None
_PIPELINE_KEY: Optional[tuple[str, str]] = None


def resolve_device(device: str = "auto") -> str:
    """Return torch device string: cuda / cpu."""
    requested = (device or "auto").strip().lower()
    if requested in {"cpu", "cuda"}:
        if requested == "cuda":
            import torch

            if not torch.cuda.is_available():
                logger.warning("HF_WHISPER_DEVICE=cuda but CUDA unavailable; using CPU")
                return "cpu"
        return requested

    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info("CUDA available | device={} | vram_gb={:.1f}", name, vram)
            return "cuda"
    except Exception:
        logger.opt(exception=True).debug("CUDA probe failed; using CPU")

    logger.info("Using CPU for local Whisper")
    return "cpu"


def get_pipeline(model_id: str, device: str = "auto"):
    """Lazy-load and cache the ASR pipeline for the process."""
    global _PIPELINE, _PIPELINE_KEY

    resolved = resolve_device(device)
    key = (model_id, resolved)
    if _PIPELINE is not None and _PIPELINE_KEY == key:
        return _PIPELINE, resolved

    logger.info(
        "Loading local Hugging Face Whisper pipeline | model={} | device={}",
        model_id,
        resolved,
    )
    start = time.perf_counter()

    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    except ImportError as exc:
        logger.opt(exception=True).error(
            "Missing local Whisper dependencies. Install: pip install torch transformers accelerate soundfile"
        )
        raise RuntimeError(
            "Local Whisper requires torch, transformers, accelerate, and soundfile. "
            "Run: pip install torch transformers accelerate soundfile"
        ) from exc

    torch_dtype = torch.float16 if resolved == "cuda" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(resolved)
    processor = AutoProcessor.from_pretrained(model_id)

    _PIPELINE = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=0 if resolved == "cuda" else -1,
    )
    _PIPELINE_KEY = key
    logger.info(
        "Local Whisper pipeline ready | model={} | device={} | load_s={:.1f}",
        model_id,
        resolved,
        time.perf_counter() - start,
    )
    return _PIPELINE, resolved


def _load_and_resample_audio(
    audio_bytes: bytes, file_name: str, target_sr: int = 16000
) -> tuple[np.ndarray, int]:
    """Load audio bytes in Python and resample to target_sr to avoid external ffmpeg dependency."""
    import io
    import math
    import numpy as np

    data = None
    samplerate = None

    try:
        import soundfile as sf

        data, samplerate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception as sf_err:
        logger.debug("soundfile failed to read {}: {}", file_name, sf_err)

    if data is None:
        try:
            from scipy.io import wavfile

            samplerate, data = wavfile.read(io.BytesIO(audio_bytes))
            if data.dtype == np.int16:
                data = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                data = data.astype(np.float32) / 2147483648.0
            elif data.dtype == np.uint8:
                data = (data.astype(np.float32) - 128.0) / 128.0
            elif data.dtype != np.float32:
                data = data.astype(np.float32)
        except Exception as scipy_err:
            logger.debug("scipy.io.wavfile failed to read {}: {}", file_name, scipy_err)

    if data is None:
        raise ValueError(
            f"Failed to decode audio '{file_name}' using soundfile or scipy. "
            "Please ensure the audio is a valid WAV/FLAC/OGG file or install ffmpeg."
        )

    if data.ndim > 1:
        data = data.mean(axis=1)

    if samplerate == target_sr:
        return data.astype(np.float32), target_sr

    try:
        import scipy.signal

        gcd = math.gcd(samplerate, target_sr)
        up = target_sr // gcd
        down = samplerate // gcd
        resampled = scipy.signal.resample_poly(data, up, down)
        return resampled.astype(np.float32), target_sr
    except Exception as poly_err:
        logger.debug("scipy.signal.resample_poly failed: {}", poly_err)

    num_samples = int(round(len(data) * target_sr / samplerate))
    resampled = np.interp(
        np.linspace(0, len(data), num_samples, endpoint=False),
        np.arange(len(data)),
        data,
    )
    return resampled.astype(np.float32), target_sr


def transcribe_local(
    audio_bytes: bytes,
    file_name: str,
    model_id: str = "openai/whisper-large-v3-turbo",
    device: str = "auto",
) -> str:
    """Transcribe audio bytes with a local HF Whisper model."""
    pipe, resolved = get_pipeline(model_id, device)
    suffix = Path(file_name).suffix.lower() or ".wav"

    logger.info(
        "Local Whisper transcription starting | file={} | size_bytes={} | model={} | device={}",
        file_name,
        len(audio_bytes),
        model_id,
        resolved,
    )
    start = time.perf_counter()

    try:
        inputs = None
        try:
            audio_array, sr = _load_and_resample_audio(audio_bytes, file_name, target_sr=16000)
            inputs = {"raw": audio_array, "sampling_rate": sr}
        except Exception as load_err:
            logger.warning(
                "In-memory audio decoding failed for {}; falling back to file path input: {}",
                file_name,
                load_err,
            )

        if inputs is not None:
            result = pipe(
                inputs,
                return_timestamps=True,
                generate_kwargs={"task": "transcribe"},
            )
        else:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            try:
                result = pipe(
                    tmp_path,
                    return_timestamps=True,
                    generate_kwargs={"task": "transcribe"},
                )
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        if isinstance(result, dict):
            text = (result.get("text") or "").strip()
        else:
            text = str(result).strip()

        if not text:
            logger.error("Local Whisper returned empty transcript | file={}", file_name)
            raise RuntimeError("Local Whisper returned an empty transcript.")

        logger.info(
            "Local Whisper completed | file={} | duration_s={:.2f} | transcript_chars={} | device={}",
            file_name,
            time.perf_counter() - start,
            len(text),
            resolved,
        )
        logger.debug("Local transcript preview (first 200 chars): {!r}", text[:200])
        return text
    except Exception:
        logger.opt(exception=True).error(
            "Local Whisper failed | file={} | model={} | device={}",
            file_name,
            model_id,
            resolved,
        )
        raise
