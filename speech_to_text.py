"""Speech-to-Text backend with Gemini multimodal audio, cached Whisper, and CTC support."""

from __future__ import annotations

import importlib.util
import io
import mimetypes
import os
import struct
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

import gemini_sdk

DEFAULT_GEMINI_STT_MODEL = "gemini-2.5-flash"
WHISPER_MODEL_ID = "openai/whisper-tiny"
CTC_MODEL_ID = os.getenv("STT_MODEL", "fractalego/personal-speech-to-text-model")
TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB safety limit

_MODEL_LOCK = threading.Lock()
_MIC_LOCK = threading.Lock()
_WHISPER_CACHE: tuple[Any, Any] | None = None
_CTC_CACHE: tuple[Any, Any] | None = None
_ACTIVE_MIC: dict[str, Any] | None = None


def _has_transformers_torch() -> bool:
    """Return True if local transformers + torch libraries are installed."""
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )


def _has_server_mic() -> bool:
    """Return True if local `sounddevice` and `numpy` are installed for OS mic capture."""
    return (
        importlib.util.find_spec("sounddevice") is not None
        and importlib.util.find_spec("numpy") is not None
    )


def is_available() -> bool:
    """Return True if at least one speech-to-text engine is usable."""
    return gemini_sdk.is_configured() or _has_transformers_torch()


def get_status() -> dict[str, Any]:
    """Return active speech-to-text availability and engine metadata."""
    gemini_ready = gemini_sdk.is_configured()
    local_ready = _has_transformers_torch()
    if gemini_ready:
        active_model = DEFAULT_GEMINI_STT_MODEL
        reason = None
    elif local_ready:
        active_model = WHISPER_MODEL_ID
        reason = None
    else:
        active_model = DEFAULT_GEMINI_STT_MODEL
        reason = "Configure GEMINI_API_KEY in .env or install transformers+torch for offline STT."

    return {
        "available": gemini_ready or local_ready,
        "loaded": _WHISPER_CACHE is not None or _CTC_CACHE is not None or gemini_ready,
        "server_mic": _has_server_mic(),
        "model": active_model,
        "reason": reason,
    }


def _guess_mime_type(
    audio_bytes: bytes,
    filename: str | None = None,
    explicit_mime: str | None = None,
) -> str:
    """Detect audio MIME type from magic header bytes, explicit header, or filename."""
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "audio/wav"
    if audio_bytes[:3] == b"ID3" or audio_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mp3"
    if audio_bytes[:4] == b"OggS":
        return "audio/ogg"
    if audio_bytes[:4] == b"fLaC":
        return "audio/flac"
    if audio_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return "audio/webm"

    if explicit_mime:
        base_mime = explicit_mime.split(";")[0].strip().lower()
        if base_mime.startswith("audio/"):
            return base_mime

    if filename:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed and guessed.startswith("audio/"):
            return guessed

    return "audio/wav"


def _decode_wav_stdlib(audio_bytes: bytes) -> tuple[list[float], int]:
    """Decode uncompressed PCM WAV bytes using Python's built-in `wave` module."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if channels <= 0 or sample_rate <= 0:
        raise ValueError("Invalid WAV audio metadata.")

    if sampwidth == 1:
        samples = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 2:
        count = len(raw) // 2
        ints = struct.unpack(f"<{count}h", raw[: count * 2])
        samples = [v / 32768.0 for v in ints]
    elif sampwidth == 4:
        count = len(raw) // 4
        ints = struct.unpack(f"<{count}i", raw[: count * 4])
        samples = [v / 2147483648.0 for v in ints]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit.")

    if channels > 1:
        mono: list[float] = []
        for idx in range(0, len(samples) - channels + 1, channels):
            mono.append(sum(samples[idx : idx + channels]) / channels)
        samples = mono

    return samples, sample_rate


def _encode_pcm16_wav(samples: list[float], sample_rate: int) -> bytes:
    """Encode normalized mono float samples [-1, 1] into 16-bit PCM WAV bytes."""
    clipped = [max(-1.0, min(1.0, s)) for s in samples]
    pcm_vals = [int(s * 32767.0) for s in clipped]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm_vals)}h", *pcm_vals))
    return buf.getvalue()


def _normalize_quiet_wav(audio_bytes: bytes) -> tuple[bytes, float | None]:
    """Boost quiet PCM WAV audio gently and return (normalized_wav_bytes, duration_s)."""
    if audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        return audio_bytes, None
    try:
        samples, sr = _decode_wav_stdlib(audio_bytes)
    except Exception:
        return audio_bytes, None
    if not samples:
        raise ValueError("Audio clip contains no samples.")
    duration_s = len(samples) / float(sr)
    if duration_s < 0.08:
        raise ValueError("Audio clip is too short to transcribe.")

    peak = max((abs(s) for s in samples), default=0.0)
    if peak < 0.00005:
        raise ValueError("No microphone sound detected (audio is silent).")

    if peak < 0.55:
        gain = min(40.0, 0.85 / peak)
        boosted = [s * gain for s in samples]
        return _encode_pcm16_wav(boosted, sr), duration_s
    return audio_bytes, duration_s


def _resample_waveform(samples: Any, orig_sr: int, target_sr: int) -> Any:
    """Resample 1D float32 numpy waveform to `target_sr`."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Audio contains no samples.")
    if orig_sr == target_sr:
        return arr

    if importlib.util.find_spec("scipy") is not None:
        from math import gcd
        from scipy.signal import resample_poly

        divisor = gcd(int(orig_sr), int(target_sr))
        return resample_poly(arr, int(target_sr) // divisor, int(orig_sr) // divisor).astype(
            np.float32
        )

    target_len = max(1, int(round(arr.size * (target_sr / orig_sr))))
    old_x = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    new_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(new_x, old_x, arr).astype(np.float32)


def _decode_audio_bytes(audio_bytes: bytes) -> tuple[Any, float]:
    """Decode audio bytes into a 16 kHz mono float32 numpy array and duration in seconds."""
    import numpy as np

    waveform: Any = None
    sample_rate = TARGET_SAMPLE_RATE

    if importlib.util.find_spec("soundfile") is not None:
        import soundfile as sf

        try:
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            waveform = arr
            sample_rate = int(sr)
        except Exception:
            waveform = None

    if waveform is None:
        if audio_bytes[:4] == b"RIFF":
            samples, sample_rate = _decode_wav_stdlib(audio_bytes)
            waveform = np.asarray(samples, dtype=np.float32)
        else:
            raise ValueError("Unsupported audio format for local decoder.")

    duration_s = float(waveform.size) / float(sample_rate)
    if duration_s < 0.08:
        raise ValueError("Audio clip is too short to transcribe.")

    resampled = _resample_waveform(waveform, sample_rate, TARGET_SAMPLE_RATE)
    return resampled, duration_s


def _transcribe_with_gemini(audio_bytes: bytes, mime_type: str) -> tuple[str, str]:
    """Transcribe spoken audio accurately using Gemini multimodal input."""
    from google import genai
    from google.genai import types

    key = gemini_sdk.get_api_key()
    client = genai.Client(api_key=key)
    prompt = (
        "Listen carefully to this speech audio and transcribe the exact spoken words. "
        "Output ONLY the transcribed text with natural punctuation. "
        "If there is no intelligible speech, output an empty string."
    )
    response = client.models.generate_content(
        model=DEFAULT_GEMINI_STT_MODEL,
        contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=512),
    )
    text = (response.text or "").strip().strip('"').strip()
    return text, DEFAULT_GEMINI_STT_MODEL


def _load_whisper() -> tuple[Any, Any]:
    """Lazily load and cache `openai/whisper-tiny` (preferring local HF cache)."""
    global _WHISPER_CACHE
    if _WHISPER_CACHE is not None:
        return _WHISPER_CACHE
    with _MODEL_LOCK:
        if _WHISPER_CACHE is not None:
            return _WHISPER_CACHE
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        try:
            processor = AutoProcessor.from_pretrained(WHISPER_MODEL_ID, local_files_only=True)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                WHISPER_MODEL_ID, local_files_only=True
            )
        except Exception:
            processor = AutoProcessor.from_pretrained(WHISPER_MODEL_ID)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER_MODEL_ID)
        model.eval()
        _WHISPER_CACHE = (processor, model)
        return _WHISPER_CACHE


def _transcribe_with_whisper(audio_bytes: bytes) -> tuple[str, str, float]:
    """Transcribe speech locally via `openai/whisper-tiny`."""
    import torch

    waveform, duration_s = _decode_audio_bytes(audio_bytes)
    processor, model = _load_whisper()
    inputs = processor(waveform, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        predicted_ids = model.generate(**inputs)
    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    return text, WHISPER_MODEL_ID, duration_s


def _load_ctc() -> tuple[Any, Any]:
    """Lazily load and cache the CTC speech-to-text model."""
    global _CTC_CACHE
    if _CTC_CACHE is not None:
        return _CTC_CACHE
    with _MODEL_LOCK:
        if _CTC_CACHE is not None:
            return _CTC_CACHE
        from transformers import AutoModelForCTC, AutoProcessor

        processor = AutoProcessor.from_pretrained(CTC_MODEL_ID)
        if importlib.util.find_spec("accelerate") is not None:
            model = AutoModelForCTC.from_pretrained(CTC_MODEL_ID, device_map="auto")
        else:
            model = AutoModelForCTC.from_pretrained(CTC_MODEL_ID)
        model.eval()
        _CTC_CACHE = (processor, model)
        return _CTC_CACHE


def _transcribe_with_ctc(audio_bytes: bytes) -> tuple[str, str, float]:
    """Transcribe speech using `AutoProcessor` and `AutoModelForCTC`."""
    import torch

    waveform, duration_s = _decode_audio_bytes(audio_bytes)
    processor, model = _load_ctc()
    inputs = processor(waveform, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt", padding=True)
    first_param = next(model.parameters(), None)
    if first_param is not None:
        inputs = {
            key: value.to(first_param.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    decoded = processor.batch_decode(predicted_ids)
    text = (decoded[0] if decoded else "").strip()
    return text, CTC_MODEL_ID, duration_s


def transcribe_audio(
    audio_bytes: bytes,
    filename: str | None = None,
    mime_type: str | None = None,
) -> dict[str, Any]:
    """Find spoken words in audio using Gemini audio, cached Whisper, or CTC."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio file exceeds the 25 MB limit.")

    normalized_bytes, wav_duration = _normalize_quiet_wav(audio_bytes)
    detected_mime = _guess_mime_type(normalized_bytes, filename=filename, explicit_mime=mime_type)
    engine = os.getenv("STT_ENGINE", "auto").strip().lower()

    started = time.perf_counter()
    duration_s = wav_duration or 0.0
    text = ""
    used_model = ""

    if engine == "ctc":
        if not _has_transformers_torch():
            raise RuntimeError("CTC speech-to-text requires 'transformers' and 'torch'.")
        text, used_model, duration_s = _transcribe_with_ctc(normalized_bytes)
    elif engine == "whisper":
        if not _has_transformers_torch():
            raise RuntimeError("Whisper speech-to-text requires 'transformers' and 'torch'.")
        text, used_model, duration_s = _transcribe_with_whisper(normalized_bytes)
    elif engine == "gemini":
        text, used_model = _transcribe_with_gemini(normalized_bytes, detected_mime)
    else:
        errors: list[str] = []
        if gemini_sdk.is_configured():
            try:
                text, used_model = _transcribe_with_gemini(normalized_bytes, detected_mime)
            except Exception as exc:
                errors.append(f"Gemini STT: {exc}")
        if (not text or not used_model) and _has_transformers_torch():
            try:
                w_text, w_model, duration_s = _transcribe_with_whisper(normalized_bytes)
                if w_text:
                    text, used_model = w_text, w_model
            except Exception as exc:
                errors.append(f"Whisper STT: {exc}")
        if not used_model:
            if errors:
                raise RuntimeError(" | ".join(errors))
            raise RuntimeError(
                "No speech-to-text engine available. Configure GEMINI_API_KEY in .env or install transformers+torch."
            )

    latency_ms = round((time.perf_counter() - started) * 1000)
    return {
        "text": text,
        "model": used_model,
        "duration_s": round(duration_s, 2),
        "latency_ms": latency_ms,
    }


def start_mic_recording() -> dict[str, Any]:
    """Start recording directly from the host's default microphone via `sounddevice`."""
    global _ACTIVE_MIC
    if not _has_server_mic():
        raise RuntimeError(
            "Server microphone capture requires 'sounddevice' and 'numpy' in the active Python environment."
        )

    import sounddevice as sd

    with _MIC_LOCK:
        if _ACTIVE_MIC is not None:
            try:
                _ACTIVE_MIC["stream"].stop()
                _ACTIVE_MIC["stream"].close()
            except Exception:
                pass
            _ACTIVE_MIC = None

        dev_info = sd.query_devices(kind="input")
        sample_rate = int(dev_info.get("default_samplerate") or 44100)
        chunks: list[Any] = []

        def _callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            chunks.append(indata[:, 0].copy())

        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            callback=_callback,
        )
        stream.start()
        _ACTIVE_MIC = {
            "stream": stream,
            "chunks": chunks,
            "sample_rate": sample_rate,
            "device": dev_info.get("name", "Default Microphone"),
        }
        return {"recording": True, "device": _ACTIVE_MIC["device"], "sample_rate": sample_rate}


def stop_mic_recording() -> dict[str, Any]:
    """Stop local microphone capture and transcribe the captured speech."""
    global _ACTIVE_MIC
    if not _has_server_mic():
        raise RuntimeError("Server microphone capture is not available.")

    import numpy as np

    with _MIC_LOCK:
        active = _ACTIVE_MIC
        _ACTIVE_MIC = None

    if active is None:
        raise ValueError("No active microphone recording.")

    try:
        active["stream"].stop()
        active["stream"].close()
    except Exception:
        pass

    chunks = active["chunks"]
    sample_rate = int(active["sample_rate"])
    if not chunks:
        raise ValueError("No microphone audio frames were captured.")

    mono = np.concatenate(chunks).astype(np.float32)
    resampled = _resample_waveform(mono, sample_rate, TARGET_SAMPLE_RATE)
    wav_bytes = _encode_pcm16_wav(resampled.tolist(), TARGET_SAMPLE_RATE)
    return transcribe_audio(wav_bytes, filename="windows-mic.wav", mime_type="audio/wav")


def _run_cli() -> None:
    """Transcribe a local audio file from the command line."""
    if len(sys.argv) < 2:
        print("Usage: python speech_to_text.py <audio-file.wav>")
        sys.exit(1)

    audio_path = Path(sys.argv[1])
    if not audio_path.is_file():
        print(f"File not found: {audio_path}")
        sys.exit(1)

    result = transcribe_audio(audio_path.read_bytes(), filename=audio_path.name)
    print(f"Model: {result['model']} | Duration: {result['duration_s']}s | {result['latency_ms']} ms")
    print(f"Transcript: {result['text']}")


if __name__ == "__main__":
    _run_cli()
