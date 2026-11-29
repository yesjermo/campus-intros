"""Configurable speech-to-text adapter (TRANSCRIBER=mock|none|openai).

Raw audio is written to a temp file only for as long as transcription takes and
is deleted afterwards unless KEEP_RAW_AUDIO=true. Every transcript goes back to
the user for review before anything is extracted or saved.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

from ..config import settings


class TranscriptionUnavailable(RuntimeError):
    """Raised when no adapter is configured; the client falls back to typing."""


@dataclass
class TranscriptResult:
    text: str
    adapter: str
    audio_deleted: bool


class MockTranscriber:
    """Offline demo adapter. It does not listen to the audio: it returns a
    fixed sample so the review-and-edit flow can be exercised end to end."""
    name = "mock"
    SAMPLE = "Something outdoors, maybe a hike on Sunday afternoon. Nothing too pricey."

    def transcribe(self, path: str, hint: str | None = None) -> str:
        return hint or self.SAMPLE


class OpenAICompatibleTranscriber:
    """Any server exposing POST {TRANSCRIBE_URL}/audio/transcriptions."""
    name = "openai"

    def __init__(self):
        self.url = os.environ.get("TRANSCRIBE_URL", "https://api.openai.com/v1")
        self.key = os.environ.get("TRANSCRIBE_API_KEY")
        self.model = os.environ.get("TRANSCRIBE_MODEL", "whisper-1")
        if not self.key:
            raise TranscriptionUnavailable("TRANSCRIBE_API_KEY is not set")

    def transcribe(self, path: str, hint: str | None = None) -> str:
        import httpx

        with open(path, "rb") as fh:
            r = httpx.post(f"{self.url}/audio/transcriptions", headers={"Authorization": f"Bearer {self.key}"},
                           data={"model": self.model}, files={"file": (os.path.basename(path), fh)}, timeout=60)
        r.raise_for_status()
        return r.json()["text"]


def get_transcriber(name: str | None = None):
    name = name or settings.transcriber
    if name == "mock":
        return MockTranscriber()
    if name == "openai":
        return OpenAICompatibleTranscriber()
    raise TranscriptionUnavailable("voice check-ins are turned off; please type your answer")


def transcribe_bytes(data: bytes, suffix: str = ".webm", hint: str | None = None, adapter: str | None = None) -> TranscriptResult:
    t = get_transcriber(adapter)
    os.makedirs(settings.audio_dir, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=suffix, dir=settings.audio_dir)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    try:
        text = t.transcribe(path, hint)
    finally:
        deleted = False
        if not settings.keep_raw_audio:
            os.remove(path)
            deleted = True
    return TranscriptResult(text.strip(), t.name, deleted)
