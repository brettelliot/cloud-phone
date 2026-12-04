"""Speech-to-text via either OpenAI Whisper or the Wispr Flow REST API.

Select with the STT_PROVIDER env var ("openai", the default, or "wispr").
Wispr docs: https://api-docs.wisprflow.ai/rest_api_transcribe
Both providers accept the 16kHz WAV bytes produced by
audio_io.audio_to_wav_bytes() directly.
"""

import base64

import httpx
from openai import OpenAI, RateLimitError

from . import config
from .errors import QuotaExceededError

_WISPR_API_URL = "https://platform-api.wisprflow.ai/api/v1/dash/api"

_openai_client = OpenAI(api_key=config.OPENAI_API_KEY)


def warm_up() -> None:
    """Forces DNS/TLS/connection-pool setup at startup instead of on the first real call."""
    try:
        _openai_client.models.list()
    except Exception as e:
        print(f"[warmup] OpenAI STT warm-up failed (harmless, will retry on first real call): {e}")


def _transcribe_openai(wav_bytes: bytes) -> str:
    try:
        result = _openai_client.audio.transcriptions.create(
            model=config.STT_MODEL,
            file=("speech.wav", wav_bytes, "audio/wav"),
        )
    except RateLimitError as e:
        raise QuotaExceededError("OpenAI Whisper", e.message) from e
    return result.text.strip()


def _transcribe_wispr(wav_bytes: bytes) -> str:
    if not config.WISPR_FLOW_API_KEY:
        raise RuntimeError("WISPR_FLOW_API_KEY is not set (required when STT_PROVIDER=wispr)")

    response = httpx.post(
        _WISPR_API_URL,
        headers={"Authorization": f"Bearer {config.WISPR_FLOW_API_KEY}"},
        json={
            "audio": base64.b64encode(wav_bytes).decode("ascii"),
            "language": [config.WISPR_FLOW_LANGUAGE],
        },
        timeout=30,
    )
    if response.status_code == 429:
        raise QuotaExceededError("Wispr Flow", response.text)
    response.raise_for_status()
    return response.json()["text"].strip()


_PROVIDERS = {
    "openai": _transcribe_openai,
    "wispr": _transcribe_wispr,
}


def transcribe(wav_bytes: bytes) -> str:
    try:
        provider = _PROVIDERS[config.STT_PROVIDER]
    except KeyError:
        raise ValueError(
            f"Unknown STT_PROVIDER: {config.STT_PROVIDER!r} (expected 'openai' or 'wispr')"
        ) from None
    return provider(wav_bytes)
