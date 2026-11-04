"""Two-endpoint local STT/TTS service."""

from __future__ import annotations

import io
import argparse
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Lock, Thread
from typing import Annotated, Any

import soundfile as sf
import numpy as np
import psutil
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from rich.align import Align
from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

logger = logging.getLogger("jeanclawd_voicebox")


def _configure_logging() -> None:
    log_path = Path(os.getenv("VOICEBOX_LOG_FILE", "logs/voicebox.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not any(isinstance(handler, logging.FileHandler) for handler in logger.handlers):
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s [%(threadName)s]: %(message)s"
        )
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    if not any(type(handler) is logging.StreamHandler for handler in logger.handlers):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(console_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


_configure_logging()


def _device() -> str:
    """Choose the preferred device without making CUDA a startup requirement."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a conventional boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


DEVICE = _device()
WHISPER_MODEL = os.getenv("VOICEBOX_WHISPER_MODEL", "large-v3")
TTS_MODEL = os.getenv(
    "VOICEBOX_TTS_MODEL",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
)
MLX_TTS_MODEL = os.getenv(
    "VOICEBOX_MLX_TTS_MODEL",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
)
QWEN_SAMPLE_RATE = 24_000
FORCE_QWEN = _env_flag("VOICEBOX_FORCE_QWEN")
OLLAMA_MODEL = os.getenv("VOICEBOX_OLLAMA_MODEL", "phonon")
OLLAMA_VOICE = os.getenv("VOICEBOX_OLLAMA_VOICE", "Hugh")
_use_ollama = False
VIBEVOICE_MODEL = os.getenv("VOICEBOX_VIBEVOICE_MODEL", "vibevoice/VibeVoice-1.5B-hf")
VIBEVOICE_VOICE_PRESETS: dict[str, str] = {
    "alice": "https://huggingface.co/datasets/bezzam/vibevoice_samples/resolve/main/voices/en-Alice_woman.wav",
    "frank": "https://huggingface.co/datasets/bezzam/vibevoice_samples/resolve/main/voices/en-Frank_man.wav",
    "carter": "https://huggingface.co/datasets/bezzam/vibevoice_samples/resolve/main/voices/en-Carter_man.wav",
    "maya": "https://huggingface.co/datasets/bezzam/vibevoice_samples/resolve/main/voices/en-Maya_woman.wav",
}
_use_ollama = False
_use_vibevoice = False
_vibevoice_processor = None
_whisper = None
_tts = None
_tts_backend = None
_model_lock = Lock()
_inference_lock = Lock()
_debug_play_audio = False
_dashboard: "VoiceboxDashboard | None" = None


class DashboardLogHandler(logging.Handler):
    """Route application and Uvicorn logs into the Rich live display."""

    def emit(self, record: logging.LogRecord) -> None:
        if _dashboard is not None:
            _dashboard.add_log(self.format(record), record.levelno)


class VoiceboxDashboard:
    """TTY-only server dashboard with inference state and local resource data."""

    def __init__(self) -> None:
        self.logs: deque[tuple[str, int]] = deque(maxlen=18)
        self.model_name = "Not loaded"
        self.backend = "Waiting"
        self.activity = "Idle — waiting for a request"
        self._progress = Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[progress.description]{task.description}"),
            transient=False,
        )
        self._task_id = self._progress.add_task("[dim]Idle", total=None)
        self._live = Live(self._render(), refresh_per_second=4, screen=False)

    def __enter__(self) -> "VoiceboxDashboard":
        self._live.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._live.stop()

    def add_log(self, message: str, level: int = logging.INFO) -> None:
        self.logs.append((message, level))
        self._refresh()

    def set_model(self, runtime: "TTSRuntime") -> None:
        self.backend = runtime.backend.value.replace("_", " ").upper()
        self.model_name = {
            TTSBackend.mlx_qwen: MLX_TTS_MODEL,
            TTSBackend.qwen: TTS_MODEL,
            TTSBackend.ollama: f"Ollama {OLLAMA_MODEL} ({OLLAMA_VOICE})",
            TTSBackend.vibevoice: VIBEVOICE_MODEL,
        }.get(runtime.backend, runtime.backend.value)
        self._refresh()

    @contextmanager
    def inference(self, label: str):
        self.activity = label
        self._progress.update(self._task_id, description=f"[bold cyan]{label}")
        self._refresh()
        try:
            yield
        finally:
            self.activity = "Idle — waiting for a request"
            self._progress.update(self._task_id, description="[dim]Idle")
            self._refresh()

    def _refresh(self) -> None:
        if self._live.is_started:
            self._live.update(self._render(), refresh=True)

    @staticmethod
    def _memory_text(bytes_value: int) -> str:
        return f"{bytes_value / 1024**3:.1f} GiB"

    def _gpu_rows(self) -> list[tuple[str, str]]:
        if torch.cuda.is_available():
            index = torch.cuda.current_device()
            total = torch.cuda.get_device_properties(index).total_memory
            allocated = torch.cuda.memory_allocated(index)
            utilization = "unavailable"
            try:
                utilization = f"{torch.cuda.utilization(index)}%"
            except (AttributeError, RuntimeError):
                pass
            return [
                ("GPU", torch.cuda.get_device_name(index)),
                ("GPU load", utilization),
                ("VRAM", f"{self._memory_text(total - allocated)} free / {self._memory_text(total)}"),
            ]
        if _is_apple_silicon():
            try:
                import mlx.core as mx

                active = mx.get_active_memory()
                cache = mx.get_cache_memory()
                return [
                    ("GPU", "Apple Metal / MLX"),
                    ("GPU load", "MPS utilisation unavailable"),
                    ("MLX memory", f"{self._memory_text(active)} active / {self._memory_text(cache)} cache"),
                ]
            except Exception:
                return [("GPU", "Apple Metal / MLX"), ("GPU load", "not yet initialised")]
        return [("GPU", "No GPU backend")]

    def _render(self) -> Layout:
        memory = psutil.virtual_memory()
        metrics = Table.grid(padding=(0, 1))
        metrics.add_column(style="bold cyan", no_wrap=True)
        metrics.add_column(style="white")
        metrics.add_row("Backend", self.backend)
        metrics.add_row("Model", self.model_name)
        metrics.add_row("CPU", f"{psutil.cpu_percent(interval=None):.0f}%")
        metrics.add_row("Memory", f"{self._memory_text(memory.available)} free / {self._memory_text(memory.total)}")
        for name, value in self._gpu_rows():
            metrics.add_row(name, value)

        log_lines: list[Text] = []
        styles = {
            logging.ERROR: "bold red",
            logging.WARNING: "yellow",
            logging.INFO: "white",
        }
        for line, level in self.logs:
            line_text = line[-220:]
            # Successful inference completion is the primary timing signal in
            # the dashboard, so make it immediately scannable without making
            # ordinary request logs look like successes.
            style = (
                "bold green"
                if re.search(r"\bgenerated in \d+(?:\.\d+)? seconds\b", line_text)
                else styles.get(level, "dim")
            )
            log_lines.append(Text(line_text, style=style))
        if not log_lines:
            log_lines.append(Text("Waiting for server logs…", style="dim"))

        left = Panel(
            Group(self._progress, Text(""), *log_lines),
            title="[bold cyan]Voicebox activity & live logs",
            border_style="cyan",
        )
        right = Panel(metrics, title="[bold magenta]System monitor", border_style="magenta")
        layout = Layout()
        layout.split_row(Layout(left, ratio=3), Layout(right, ratio=2))
        return layout


def _dashboard_activity(label: str):
    """Use a no-op context outside interactive dashboard mode."""
    return _dashboard.inference(label) if _dashboard is not None else nullcontext()


def _enable_dashboard_logging() -> None:
    """Keep persistent logs on disk while sending terminal logs to Rich."""
    # Uvicorn sends normal lifecycle INFO messages through a logger named
    # ``uvicorn.error``. Showing that implementation name makes successful
    # startup look like a failure, so the dashboard presents only severity.
    formatter = logging.Formatter("%(levelname)s: %(message)s")
    for name in ("jeanclawd_voicebox", "uvicorn", "uvicorn.error", "uvicorn.access"):
        target = logging.getLogger(name)
        for handler in list(target.handlers):
            if type(handler) is logging.StreamHandler:
                target.removeHandler(handler)
        handler = DashboardLogHandler()
        handler.setFormatter(formatter)
        target.addHandler(handler)
        target.setLevel(logging.INFO)
        target.propagate = False


class Emotion(str, Enum):
    neutral = "neutral"
    happy = "happy"
    sad = "sad"
    angry = "angry"
    excited = "excited"
    calm = "calm"


class Persona(str, Enum):
    overclocked_ai = "overclocked_ai"
    jean = "jean"
    jerk = "jerk"
    beth = "beth"
    kimi = "kimi"
    borg = "borg"
    fred = "fred"
    ztyntchtch = "ztyntchtch"
    morrow = "morrow"
    riff = "riff"
    mr_meowsky = "mr_meowsky"


PERSONA_INSTRUCTIONS: dict[Persona, str] = {
    Persona.overclocked_ai: (
        "Use brisk, delighted, theatrical confidence with slightly over-the-top futuristic AI energy. "
        "Keep the words friendly, playful, sometimes uncanny, but non-threatening."
    ),
    Persona.jean: (
          "Speak with warm, calm confidence. Friendly and clear, with a measured cadence "
          "that feels reassuring without being over-eager."
      ),
      Persona.jerk: (
          "Deliver lines with barely-concealed impatience: crisp diction, slightly clipped pacing, "
          "a dry sardonic edge at the end of sentences — as if helping is beneath you."
      ),
      Persona.beth: (
          "Speak in a low, slow, subdued tone. Slightly monotone with a quiet, resigned quality. "
          "Never loud or bright; every sentence carries the weight of quiet exhaustion."
      ),
      Persona.kimi: (
          "Speak with bright, bouncy energy. Upward inflections, fast rhythm, warm and light — "
          "like someone genuinely delighted by absolutely everything they are saying."
      ),
      Persona.borg: (
          "Speak in a flat, even monotone. Uniform pacing, no emotional inflection whatsoever. "
          "Clinical and precise; every word chosen for maximum information density."
      ),
      Persona.fred: (
          "Speak in a low, urgent, conspiratorial tone — slightly hushed but intense, "
          "as if sharing classified information. Pace quickens on the dire parts."
      ),
      Persona.ztyntchtch: (
          "Speak with rapid, unsettling alien cadence: unexpected micro-pauses, occasional drawn-out syllables, "
          "and faint wonder at the strangeness of everything being described."
      ),
      Persona.morrow: (
          "Speak calmly and deliberately. Measured pace with thoughtful pauses between ideas — "
          "the tone of a patient mentor who has seen this problem before and knows the way through."
      ),
      Persona.riff: (
          "Speak with theatrical energy and rock musician flair. Dynamic range, punchy emphasis on key words, "
          "playful rhythm — like a guitarist mid-riff who also happens to know the answer."
      ),
      Persona.mr_meowsky: (
          "Speak with sleepy indifference punctuated by sudden alert interest. Languid pace thatoccasionally "
          "sharpens without warning, as if something moving just caught your eye."
      ),
}


def _get_whisper():
    global _whisper
    if _whisper is None:
        with _model_lock:
            if _whisper is None:
                from faster_whisper import WhisperModel

                compute_type = os.getenv(
                    "VOICEBOX_WHISPER_COMPUTE_TYPE",
                    "float16" if DEVICE == "cuda" else "int8",
                )
                with _dashboard_activity(f"Loading Whisper — {WHISPER_MODEL}"):
                    _whisper = WhisperModel(
                        WHISPER_MODEL,
                        device=DEVICE,
                        compute_type=compute_type,
                        cpu_threads=int(os.getenv("VOICEBOX_CPU_THREADS", "4")),
                    )
    return _whisper


class TTSBackend(str, Enum):
    qwen = "qwen"
    mlx_qwen = "mlx_qwen"
    ollama = "ollama"
    vibevoice = "vibevoice"


@dataclass(frozen=True)
class TTSRuntime:
    backend: TTSBackend
    model: Any
    sample_rate: int



def _is_apple_silicon() -> bool:
    """MLX uses Metal on native Apple Silicon builds."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _load_vibevoice() -> TTSRuntime:
    global _vibevoice_processor
    from transformers import AutoProcessor, AutoModelForTextToWaveform

    with _dashboard_activity(f"Loading VibeVoice — {VIBEVOICE_MODEL}"):
        processor = AutoProcessor.from_pretrained(VIBEVOICE_MODEL)
        model = AutoModelForTextToWaveform.from_pretrained(VIBEVOICE_MODEL, device_map="auto")
    _vibevoice_processor = processor
    sample_rate = int(processor.feature_extractor.sampling_rate)
    logger.info("TTS backend selected: vibevoice model=%s sample_rate=%d", VIBEVOICE_MODEL, sample_rate)
    return TTSRuntime(TTSBackend.vibevoice, model, sample_rate)


def _load_mlx_qwen() -> TTSRuntime:
    """Load the configured MLX Qwen3-TTS model from the Hub or a local path."""
    from mlx_audio.tts.utils import load

    with _dashboard_activity("Loading MLX Qwen model"):
        model = load(MLX_TTS_MODEL)
    logger.info("TTS backend selected: MLX Qwen model=%s", MLX_TTS_MODEL)
    return TTSRuntime(TTSBackend.mlx_qwen, model, QWEN_SAMPLE_RATE)


def _tts_inference_context(runtime: TTSRuntime):
    """Apply PyTorch inference mode only to the PyTorch Qwen backend."""
    if runtime.backend is TTSBackend.qwen:
        return torch.inference_mode()
    return nullcontext()


def _get_tts() -> TTSRuntime:
    global _tts, _tts_backend
    if _tts_backend is None:
        with _model_lock:
            if _tts_backend is None and _use_vibevoice:
                _tts_backend = _load_vibevoice()
                _tts = _tts_backend.model
    if _tts_backend is None:
        with _model_lock:
            if _tts_backend is None and _use_ollama:
                if shutil.which("ollama") is None:
                    raise RuntimeError("--ollama requested but 'ollama' executable not found in PATH")
                _tts_backend = TTSRuntime(TTSBackend.ollama, None, 24_000)
                _tts = _tts_backend.model
                logger.info("TTS backend selected: ollama model=%s voice=%s", OLLAMA_MODEL, OLLAMA_VOICE)
    if _tts_backend is None:
        with _model_lock:
            if _tts_backend is None:
                if _is_apple_silicon():
                    try:
                        _tts_backend = _load_mlx_qwen()
                        _tts = _tts_backend.model
                    except Exception:
                        logger.exception("MLX Qwen could not be loaded; trying the next TTS backend")

                if (DEVICE == "cuda" or FORCE_QWEN) and not _is_apple_silicon():
                    if _tts_backend is None:
                        try:
                            from qwen_tts import Qwen3TTSModel

                            with _dashboard_activity("Loading PyTorch Qwen model"):
                                _tts = Qwen3TTSModel.from_pretrained(
                                    TTS_MODEL,
                                    device_map="cuda:0" if DEVICE == "cuda" else DEVICE,
                                    dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32,
                                )
                            _tts_backend = TTSRuntime(TTSBackend.qwen, _tts, QWEN_SAMPLE_RATE)
                            logger.info("TTS backend selected: qwen device=%s", DEVICE)
                        except Exception:
                            logger.exception("Qwen could not be loaded")
    if _tts_backend is None:
        raise RuntimeError("No TTS backend is available")
    if _dashboard is not None:
        _dashboard.set_model(_tts_backend)
    return _tts_backend


class SynthesisSegment(BaseModel):
    """One independently styled piece of a synthesis request."""

    text: str = Field(min_length=1, max_length=10_000)
    emotion: Emotion = Emotion.neutral
    instruction: str | None = Field(default=None, max_length=500)

    @field_validator("text")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        normalized = " ".join(
            line.strip()
            for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if line.strip()
        )
        if not normalized:
            raise ValueError("segment text must contain at least one non-whitespace character")
        return normalized


class SynthesisRequest(BaseModel):
    text: str | None = Field(default=None, max_length=10_000)
    emotion: Emotion = Emotion.neutral
    speaker: str = Field(default="vivian", min_length=1, max_length=64)
    persona: Persona | None = None
    instruction: str | None = Field(default=None, max_length=500)
    language: str = Field(default="English", min_length=2, max_length=32)
    stream: bool = Field(default=True, description="Stream signed 16-bit PCM segments")
    segments: list[SynthesisSegment] | None = Field(default=None, max_length=100)

    @field_validator("text")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        # Normalize line endings so multiline JSON/client requests are stable
        # across TTS backends while retaining words and punctuation.
        normalized = " ".join(line.strip() for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n") if line.strip())
        if not normalized:
            raise ValueError("text must contain at least one non-whitespace character")
        return normalized

    @model_validator(mode="after")
    def require_text_or_segments(self):
        if self.text is None and not self.segments:
            raise ValueError("provide text or at least one synthesis segment")
        if self.text is not None and self.segments:
            raise ValueError("use either text or segments, not both")
        return self


class VoiceInfo(BaseModel):
    id: str
    gender: str


class BackendInfo(BaseModel):
    name: str
    voices: list[VoiceInfo]
    languages: list[str]
    long_audio_single_pass: bool


class PodcastSpeaker(BaseModel):
    """One speaker in a podcast, with an optional voice clone reference."""

    name: str = Field(min_length=1, max_length=64)
    voice: str | None = Field(
        default=None,
        description=(
            "Preset name (alice, frank, carter, maya) or a public URL to a WAV reference clip. "
            "Omit to let VibeVoice assign a voice automatically."
        ),
        max_length=2048,
    )


class PodcastTurn(BaseModel):
    """One spoken turn in a podcast script."""

    speaker_index: int = Field(ge=0, le=3, description="Zero-based index into the speakers list")
    text: str = Field(min_length=1, max_length=50_000)

    @field_validator("text")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        normalized = " ".join(
            line.strip()
            for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if line.strip()
        )
        if not normalized:
            raise ValueError("turn text must contain at least one non-whitespace character")
        return normalized


class PodcastRequest(BaseModel):
    speakers: list[PodcastSpeaker] = Field(min_length=1, max_length=4)
    turns: list[PodcastTurn] = Field(min_length=1, max_length=1000)
    max_new_tokens: int | None = Field(
        default=None,
        description="Cap generation at this many tokens. None means generate until the full script is done.",
        ge=1,
    )
    guidance_scale: float | None = Field(
        default=None,
        description="Classifier-free guidance scale. Higher values increase adherence to the script at the cost of naturalness. Typical range 1.0–2.0; VibeVoice default is ~1.3.",
        ge=0.0,
        le=10.0,
    )
    num_diffusion_steps: int | None = Field(
        default=None,
        description="Number of diffusion denoising steps. More steps improve quality but increase generation time. Typical range 5–20.",
        ge=1,
        le=100,
    )

    @model_validator(mode="after")
    def speaker_indices_in_bounds(self):
        n = len(self.speakers)
        out_of_bounds = [t.speaker_index for t in self.turns if t.speaker_index >= n]
        if out_of_bounds:
            raise ValueError(
                f"turn speaker_index values {out_of_bounds} exceed the speakers list length ({n})"
            )
        return self


def _build_vibevoice_conversation(request: PodcastRequest) -> list[dict]:
    """Convert a PodcastRequest into the VibeVoice chat-template conversation format."""
    voice_urls: dict[int, str] = {}
    for i, speaker in enumerate(request.speakers):
        if speaker.voice is not None:
            voice_urls[i] = VIBEVOICE_VOICE_PRESETS.get(speaker.voice.lower(), speaker.voice)

    seen: set[int] = set()
    conversation: list[dict] = []
    for turn in request.turns:
        idx = turn.speaker_index
        content: list[dict] = [{"type": "text", "text": turn.text}]
        if idx not in seen and idx in voice_urls:
            content.append({"type": "audio", "url": voice_urls[idx]})
        seen.add(idx)
        conversation.append({"role": str(idx), "content": content})
    return conversation


def _emotion_instruction(emotion: Emotion) -> str:
    return {
        Emotion.neutral: "Speak naturally and clearly.",
        Emotion.happy: "Speak in a warm, happy, upbeat tone.",
        Emotion.sad: "Speak gently with a sincere, sad, reflective tone.",
        Emotion.angry: "Speak with controlled anger and firm intensity.",
        Emotion.excited: "Speak with energetic excitement and bright enthusiasm.",
        Emotion.calm: "Speak calmly, warmly, and meditatively.",
    }[emotion]


def _qwen_language(language: str) -> str:
    names = {
        "en": "English",
        "zh": "Chinese",
        "ja": "Japanese",
        "ko": "Korean",
        "de": "German",
        "fr": "French",
        "ru": "Russian",
        "pt": "Portuguese",
        "es": "Spanish",
        "it": "Italian",
    }
    return names.get(language.lower(), language)


def _generation_language(request: SynthesisRequest) -> str:
    """Apply persona-specific language choices before calling a TTS backend."""
    if request.persona is Persona.ztyntchtch:
        return "Japanese"
    return request.language


def _split_text_for_streaming(text: str, max_chars: int = 240) -> list[str]:
    """Make playable segments without splitting ordinary sentences."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?。！？])\s+", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences or [text]:
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = ""
        if len(sentence) <= max_chars:
            current = f"{current} {sentence}".strip()
            continue
        words = sentence.split()
        for word in words:
            if current and len(current) + len(word) + 1 > max_chars:
                chunks.append(current)
                current = ""
            current = f"{current} {word}".strip()
    if current:
        chunks.append(current)
    return chunks


def _synthesis_segments(request: SynthesisRequest) -> list[SynthesisSegment]:
    if request.segments is not None:
        return request.segments
    return [SynthesisSegment(text=request.text or "", emotion=request.emotion, instruction=request.instruction)]


def _segment_instruction(segment: SynthesisSegment, request: SynthesisRequest) -> str:
    instructions = [_emotion_instruction(segment.emotion)]
    if segment.instruction:
        instructions.append(segment.instruction)
    if request.instruction and request.segments:
        instructions.append(request.instruction)
    if request.persona:
        instructions.append(PERSONA_INSTRUCTIONS[request.persona])
    return " ".join(instructions)


def _vibevoice_audio_to_numpy(processor: Any, audio_output: Any) -> tuple[np.ndarray, int]:
    """Decode VibeVoice model output to a float32 numpy array via a temp WAV file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        fn = f.name
    try:
        processor.save_audio(audio_output, fn)
        audio_np, sr = sf.read(fn, dtype="float32")
        return audio_np.reshape(-1), int(sr)
    finally:
        try:
            os.unlink(fn)
        except FileNotFoundError:
            pass


def _audio_array(audio: Any) -> np.ndarray:
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio)


def _generate_audio(
    runtime: TTSRuntime,
    text: str,
    segment: SynthesisSegment,
    request: SynthesisRequest,
    *,
    non_streaming_mode: bool,
) -> tuple[np.ndarray, int]:
    language = _generation_language(request)
    if runtime.backend is TTSBackend.vibevoice:
        conversation = [{"role": "0", "content": [{"type": "text", "text": text}]}]
        inputs = _vibevoice_processor.apply_chat_template(
            conversation, return_dict=True, tokenize=True, add_generation_prompt=True,
        ).to(runtime.model.device, runtime.model.dtype)
        audio_output = runtime.model.generate(**inputs)
        return _vibevoice_audio_to_numpy(_vibevoice_processor, audio_output)

    if runtime.backend is TTSBackend.ollama:
        result = subprocess.run(
            ["ollama", "run", OLLAMA_MODEL, "--voice", OLLAMA_VOICE, text],
            capture_output=True,
            check=True,
        )
        audio_array, sample_rate = sf.read(io.BytesIO(result.stdout), dtype="float32")
        return audio_array.reshape(-1), int(sample_rate)

    if runtime.backend is TTSBackend.mlx_qwen:
        results = runtime.model.generate_custom_voice(
            text=text,
            language=language,
            speaker=request.speaker,
            instruct=_segment_instruction(segment, request),
        )
        result = next(iter(results))
        return _audio_array(result.audio), int(getattr(result, "sample_rate", runtime.sample_rate))

    wavs, sample_rate = runtime.model.generate_custom_voice(
        text=text,
        language=_qwen_language(language),
        speaker=request.speaker,
        instruct=_segment_instruction(segment, request),
        non_streaming_mode=non_streaming_mode,
    )
    return _audio_array(wavs[0]), int(sample_rate)


def _pcm16(audio: np.ndarray) -> bytes:
    samples = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (samples * 32767.0).astype("<i2").tobytes()


def _wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    output = io.BytesIO()
    sf.write(
        output,
        np.frombuffer(pcm, dtype="<i2"),
        sample_rate,
        format="WAV",
        subtype="PCM_16",
    )
    return output.getvalue()


def _autoplay_debug_audio(audio: bytes) -> None:
    """Play generated audio asynchronously when the temporary debug flag is on."""
    if not _debug_play_audio:
        return

    player = shutil.which("ffplay") or shutil.which("mpv") or shutil.which("paplay") or shutil.which("aplay")
    if player is None:
        logger.warning("debug playback requested, but no ffplay/mpv/paplay/aplay executable was found")
        return

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
        audio_file.write(audio)
        audio_path = audio_file.name

    if os.path.basename(player) == "ffplay":
        command = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", "-volume", "100", audio_path]
    elif os.path.basename(player) == "mpv":
        command = [player, "--no-video", "--really-quiet", audio_path]
    else:
        command = [player, audio_path]

    def play_and_cleanup() -> None:
        try:
            result = subprocess.run(command, check=False, capture_output=True, text=True)
            if result.returncode != 0:
                error = (result.stderr or result.stdout or "unknown player error").strip()
                logger.warning(
                    "debug playback failed: player=%s exit_code=%s error=%s",
                    os.path.basename(player),
                    result.returncode,
                    error[-1000:],
                )
            else:
                logger.info("debug playback finished: player=%s", os.path.basename(player))
        finally:
            try:
                os.unlink(audio_path)
            except FileNotFoundError:
                pass

    Thread(target=play_and_cleanup, daemon=True).start()
    logger.info("debug playback started with %s", os.path.basename(player))


def _start_debug_pcm_playback(sample_rate: int) -> subprocess.Popen[bytes] | None:
    """Start ffplay for raw PCM so debug streaming can play each segment immediately."""
    player = shutil.which("ffplay")
    if player is None:
        logger.warning("streaming debug playback requires ffplay, but it was not found")
        return None

    command = [
        player,
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-i",
        "-",
        "-nodisp",
        "-autoexit",
        "-loglevel",
        "quiet",
        "-volume",
        "100",
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.info("streaming debug playback started with ffplay")
    return process


@asynccontextmanager
async def lifespan(_: FastAPI):
    if DEVICE == "cuda":
        logger.info("CUDA available: %s; Qwen will be preferred", torch.cuda.get_device_name(0))
    elif _is_apple_silicon():
        logger.info("Apple Silicon detected; MLX Qwen will be preferred")
        if FORCE_QWEN:
            logger.warning("--force-qwen is ignored on Apple Silicon; MLX Qwen is already preferred")
    elif FORCE_QWEN:
        logger.info("CUDA unavailable; Qwen is forced on CPU")
    else:
        logger.info("CUDA unavailable; use --ollama or --vibevoice for TTS on this host")
    yield
    global _whisper, _tts, _tts_backend
    _whisper = None
    _tts = None
    _tts_backend = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_MULTILINGUAL = [
    "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
]

_BACKEND_VOICES: dict[TTSBackend, list[VoiceInfo]] = {
    TTSBackend.qwen: [VoiceInfo(id="vivian", gender="female")],
    TTSBackend.mlx_qwen: [VoiceInfo(id="vivian", gender="female")],
    TTSBackend.ollama: [],  # populated at runtime; see _build_backend_info
    TTSBackend.vibevoice: [
        VoiceInfo(id="alice", gender="female"),
        VoiceInfo(id="frank", gender="male"),
        VoiceInfo(id="carter", gender="male"),
        VoiceInfo(id="maya", gender="female"),
    ],
}


def _configured_backend() -> TTSBackend | None:
    """Return the backend that will be selected based on current runtime flags."""
    if _use_vibevoice:
        return TTSBackend.vibevoice
    if _use_ollama:
        return TTSBackend.ollama
    if _is_apple_silicon():
        return TTSBackend.mlx_qwen
    if DEVICE == "cuda" or FORCE_QWEN:
        return TTSBackend.qwen
    return None


def _build_backend_info(backend: TTSBackend) -> BackendInfo:
    display_names = {
        TTSBackend.qwen: "Qwen3-TTS (PyTorch)",
        TTSBackend.mlx_qwen: "Qwen3-TTS (MLX)",
        TTSBackend.ollama: f"Ollama / {OLLAMA_MODEL}",
        TTSBackend.vibevoice: "VibeVoice",
    }
    voices = (
        [VoiceInfo(id=OLLAMA_VOICE, gender="neutral")]
        if backend is TTSBackend.ollama
        else _BACKEND_VOICES[backend]
    )
    languages = _MULTILINGUAL if backend in (TTSBackend.qwen, TTSBackend.mlx_qwen) else ["English"]
    long_pass = backend is not TTSBackend.ollama
    return BackendInfo(
        name=display_names[backend],
        voices=voices,
        languages=languages,
        long_audio_single_pass=long_pass,
    )


app = FastAPI(
    title="JeanClawd Voicebox",
    version="0.1.0",
    description="Local Whisper STT with MLX/PyTorch Qwen, Ollama, or VibeVoice TTS",
    lifespan=lifespan,
)


@app.get("/info", response_model=BackendInfo)
async def info():
    """Return the active TTS backend's name, voices, language support, and capabilities.

    Reports the loaded backend if synthesis has already occurred; otherwise reflects
    the backend that will be selected based on the current startup flags.
    """
    backend = _tts_backend.backend if _tts_backend is not None else _configured_backend()
    if backend is None:
        raise HTTPException(status_code=503, detail="No TTS backend is configured. Start with --ollama, --vibevoice, or on a CUDA/Apple Silicon host.")
    return _build_backend_info(backend)


@app.post("/transcribe")
async def transcribe(
    audio: Annotated[UploadFile, File(description="Audio file accepted by ffmpeg/faster-whisper")],
):
    """Transcribe an uploaded audio file with Whisper large-v3."""
    suffix = os.path.splitext(audio.filename or "audio.bin")[1] or ".bin"
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty")

    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    logger.info(
        "[%s] request received, processing transcription: %s",
        request_id,
        audio.filename or "audio",
    )
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as source:
            source.write(data)
            source.flush()
            with _inference_lock:
                with _dashboard_activity(f"Transcribing — {audio.filename or 'audio'}"):
                    segments, info = _get_whisper().transcribe(
                        source.name,
                        beam_size=int(os.getenv("VOICEBOX_BEAM_SIZE", "5")),
                        vad_filter=True,
                        condition_on_previous_text=True,
                    )
                segment_list = list(segments)
        text = " ".join(segment.text.strip() for segment in segment_list).strip()
        logger.info("[%s] started -> transcribed in %.1f seconds", request_id, time.perf_counter() - started)
        return {
            "request_id": request_id,
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration_seconds": info.duration,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text.strip()}
                for s in segment_list
            ],
        }
    except Exception as exc:
        logger.exception("[%s] transcription failed", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed; request_id={request_id}. See the server log.",
        ) from exc


@app.post("/synthesize", response_class=StreamingResponse)
async def synthesize(request: SynthesisRequest):
    """Generate audio as streamed PCM, or a complete WAV when stream=false."""
    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    segments = _synthesis_segments(request)
    character_count = sum(len(segment.text) for segment in segments)
    print(
        f"\033[96m[{request_id}] synthesize parameters:\033[0m "
        f"\033[92m{request.model_dump_json()}\033[0m",
        flush=True,
    )
    logger.info(
        "[%s] request received, processing synthesis: emotion=%s characters=%d",
        request_id,
        ",".join(segment.emotion.value for segment in segments),
        character_count,
    )

    try:
        # Load before returning StreamingResponse so download/model errors still
        # produce a useful HTTP 500 rather than a broken audio stream.
        from starlette.concurrency import run_in_threadpool

        runtime = await run_in_threadpool(_get_tts)
    except Exception as exc:
        logger.exception("[%s] synthesis failed", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Synthesis failed; request_id={request_id}. See the server log.",
            headers={"X-Request-ID": request_id},
        ) from exc

    if not request.stream:
        try:
            pcm_parts: list[bytes] = []
            sample_rate = runtime.sample_rate
            with _inference_lock, _tts_inference_context(runtime):
                for segment in segments:
                    with _dashboard_activity(
                        f"Synthesizing {len(segment.text)} characters — {runtime.backend.value}"
                    ):
                        audio, sample_rate = _generate_audio(
                            runtime,
                            segment.text,
                            segment,
                            request,
                            non_streaming_mode=True,
                        )
                    pcm_parts.append(_pcm16(audio))
            wav = _wav_bytes(b"".join(pcm_parts), int(sample_rate))
            _autoplay_debug_audio(wav)
            logger.info("[%s] started -> generated in %.1f seconds", request_id, time.perf_counter() - started)
            return StreamingResponse(
                io.BytesIO(wav),
                media_type="audio/wav",
                headers={
                    "Content-Disposition": "inline; filename=voicebox.wav",
                    "X-Request-ID": request_id,
                },
            )
        except Exception as exc:
            logger.exception("[%s] synthesis failed", request_id)
            raise HTTPException(
                status_code=500,
                detail=f"Synthesis failed; request_id={request_id}. See the server log.",
                headers={"X-Request-ID": request_id},
            ) from exc

    def pcm_stream():
        sample_rate = runtime.sample_rate
        debug_player = None
        try:
            with _inference_lock:
                stream_index = 0
                for segment in segments:
                    for text_chunk in _split_text_for_streaming(segment.text):
                        with _tts_inference_context(runtime):
                            with _dashboard_activity(
                                f"Synthesizing stream segment {stream_index + 1} — {runtime.backend.value}"
                            ):
                                audio, sample_rate = _generate_audio(
                                    runtime,
                                    text_chunk,
                                    segment,
                                    request,
                                    non_streaming_mode=False,
                                )
                        pcm = _pcm16(audio)
                        stream_index += 1
                        logger.info(
                            "[%s] streamed segment=%d emotion=%s characters=%d",
                            request_id,
                            stream_index,
                            segment.emotion.value,
                            len(text_chunk),
                        )
                        if _debug_play_audio and debug_player is None:
                            debug_player = _start_debug_pcm_playback(sample_rate)
                        if debug_player is not None and debug_player.stdin is not None:
                            try:
                                debug_player.stdin.write(pcm)
                                debug_player.stdin.flush()
                            except BrokenPipeError:
                                logger.warning("streaming debug playback stopped before segment=%d", stream_index)
                                debug_player.stdin.close()
                                debug_player.wait()
                                debug_player = None
                        yield pcm
            logger.info("[%s] started -> generated in %.1f seconds", request_id, time.perf_counter() - started)
        except Exception:
            logger.exception("[%s] synthesis stream failed", request_id)
        finally:
            if debug_player is not None:
                if debug_player.stdin is not None:
                    debug_player.stdin.close()
                debug_player.wait()
                logger.info("streaming debug playback finished: player=ffplay")

    return StreamingResponse(
        pcm_stream(),
        media_type=f"audio/L16;rate={runtime.sample_rate};channels=1",
        headers={
            "X-Request-ID": request_id,
            "X-Audio-Sample-Rate": str(runtime.sample_rate),
            "X-Audio-Format": "s16le",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/podcast", response_class=StreamingResponse)
async def podcast(request: PodcastRequest):
    """Generate a multi-speaker podcast WAV using VibeVoice.

    Requires the server to be started with --vibevoice.
    Returns audio/wav with the full generated audio.
    """
    if not _use_vibevoice:
        raise HTTPException(
            status_code=503,
            detail="VibeVoice is not active. Start the server with --vibevoice.",
        )

    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    total_chars = sum(len(t.text) for t in request.turns)
    logger.info(
        "[%s] podcast request received: speakers=%d turns=%d characters=%d",
        request_id,
        len(request.speakers),
        len(request.turns),
        total_chars,
    )

    try:
        from starlette.concurrency import run_in_threadpool

        runtime = await run_in_threadpool(_get_tts)
    except Exception as exc:
        logger.exception("[%s] podcast synthesis failed during model load", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"VibeVoice model load failed; request_id={request_id}. See the server log.",
            headers={"X-Request-ID": request_id},
        ) from exc

    def _generate() -> bytes:
        conversation = _build_vibevoice_conversation(request)
        inputs = _vibevoice_processor.apply_chat_template(
            conversation, return_dict=True, tokenize=True, add_generation_prompt=True,
        ).to(runtime.model.device, runtime.model.dtype)
        generate_kwargs: dict = {"monitor_progress": True}
        if request.max_new_tokens is not None:
            generate_kwargs["max_new_tokens"] = request.max_new_tokens
        if request.guidance_scale is not None:
            generate_kwargs["guidance_scale"] = request.guidance_scale
        if request.num_diffusion_steps is not None:
            generate_kwargs["num_diffusion_steps"] = request.num_diffusion_steps
        with _dashboard_activity(
            f"VibeVoice podcast — {len(request.turns)} turns, {len(request.speakers)} speakers"
        ):
            audio_output = runtime.model.generate(**inputs, **generate_kwargs)
        audio_np, sr = _vibevoice_audio_to_numpy(_vibevoice_processor, audio_output)
        return _wav_bytes(_pcm16(audio_np), sr)

    try:
        from starlette.concurrency import run_in_threadpool

        with _inference_lock:
            wav = await run_in_threadpool(_generate)
        _autoplay_debug_audio(wav)
        logger.info("[%s] podcast generated in %.1f seconds", request_id, time.perf_counter() - started)
        return StreamingResponse(
            io.BytesIO(wav),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "inline; filename=podcast.wav",
                "X-Request-ID": request_id,
            },
        )
    except Exception as exc:
        logger.exception("[%s] podcast synthesis failed", request_id)
        raise HTTPException(
            status_code=500,
            detail=f"Podcast synthesis failed; request_id={request_id}. See the server log.",
            headers={"X-Request-ID": request_id},
        ) from exc


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="JeanClawd Voicebox STT/TTS server")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="temporarily autoplay generated TTS audio using a local audio player",
    )
    parser.add_argument(
        "--force-qwen",
        action="store_true",
        help="force the PyTorch Qwen CPU backend when CUDA is unavailable (non-Apple hosts only)",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="show a Rich live dashboard with inference stages, logs, and system telemetry",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help=f"use Ollama TTS backend (model={OLLAMA_MODEL}, voice={OLLAMA_VOICE})",
    )
    parser.add_argument(
        "--vibevoice",
        action="store_true",
        help=f"use VibeVoice multi-speaker TTS backend (model={VIBEVOICE_MODEL}); enables /podcast endpoint",
    )
    args = parser.parse_args()
    global _debug_play_audio, FORCE_QWEN, _dashboard, _use_ollama, _use_vibevoice
    _debug_play_audio = args.debug
    FORCE_QWEN = FORCE_QWEN or args.force_qwen
    _use_ollama = args.ollama
    _use_vibevoice = args.vibevoice
    run_options = {
        "host": os.getenv("VOICEBOX_HOST", "0.0.0.0"),
        "port": int(os.getenv("VOICEBOX_PORT", "8000")),
        "reload": False,
    }
    if args.dashboard:
        _dashboard = VoiceboxDashboard()
        _enable_dashboard_logging()
        with _dashboard:
            uvicorn.run("jeanclawd_voicebox.server:app", log_config=None, **run_options)
        _dashboard = None
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
        uvicorn.run("jeanclawd_voicebox.server:app", **run_options)


if __name__ == "__main__":
    main()
