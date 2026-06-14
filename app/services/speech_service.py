import os
import subprocess

import imageio_ffmpeg
import librosa
import numpy as np
from transformers import pipeline

SAMPLE_RATE = 16000
_FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# Formats browsers typically send; soundfile cannot read webm/mp4.
_FFMPEG_EXTENSIONS = {".webm", ".mp4", ".m4a", ".mp3", ".mpeg", ".mpg"}

pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    device=-1,  # CPU — keep GPU VRAM free for the chat model
)


def _load_with_ffmpeg(path: str, sampling_rate: int = SAMPLE_RATE) -> np.ndarray:
    cmd = [
        _FFMPEG,
        "-i",
        path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sampling_rate),
        "-hide_banner",
        "-loglevel",
        "error",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(stderr or "ffmpeg failed to decode audio")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("Decoded audio is empty")
    return audio


def load_audio(path: str, sampling_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    ext = os.path.splitext(path)[1].lower()
    if ext in _FFMPEG_EXTENSIONS:
        return _load_with_ffmpeg(path, sampling_rate), sampling_rate

    try:
        audio, sr = librosa.load(path, sr=sampling_rate, mono=True)
        return audio, sr
    except Exception:
        return _load_with_ffmpeg(path, sampling_rate), sampling_rate


def transcribe_audio(audio_path: str) -> str:
    audio, sr = load_audio(audio_path)
    result = pipe({"array": audio, "sampling_rate": sr})
    return result["text"]
