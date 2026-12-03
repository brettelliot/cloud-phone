import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import audio_io, config, connectivity, safety, stt, tts
from .assistant import Conversation
from .errors import AllProvidersFailedError, QuotaExceededError
from .trigger import get_trigger

# When stdout isn't a terminal (e.g. piped to journald under systemd), Python
# fully block-buffers it, so prints only reach the journal in bursts on exit
# instead of live. Force line buffering so `journalctl -f` shows lines as they
# happen. This is independent of PYTHONUNBUFFERED so it works regardless of
# how the process is launched.
sys.stdout.reconfigure(line_buffering=True)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "greetings"
MESSAGES_DIR = ASSETS_DIR.parent  # offline.pcm, quota.pcm, unavailable.pcm


def _load_greeting_audio(provider: str) -> bytes:
    """Loads the pre-recorded greeting for `provider` so it can be played with zero
    TTS latency at pickup. Generate/refresh it with scripts/generate_greeting.py.
    """
    path = ASSETS_DIR / f"{provider}.pcm"
    if not path.exists():
        raise RuntimeError(
            f"Missing greeting asset for provider {provider!r}: {path}. "
            f"Run `python scripts/generate_greeting.py {provider}` to generate it."
        )
    return path.read_bytes()


def _load_message_audio(name: str) -> bytes | None:
    """Loads a pre-recorded system message (offline, quota, unavailable). These are
    pre-recorded because they're played exactly when live TTS can't be trusted: no
    internet, or OpenAI (the TTS provider) out of credits. Missing is tolerated
    (with a warning) so a stale checkout still runs; that case then ends silently.
    """
    path = MESSAGES_DIR / f"{name}.pcm"
    if not path.exists():
        print(
            f"[{name}] warning: {path} is missing, so the phone can't say this message. "
            f"Run `python scripts/generate_greeting.py {name}` to generate it."
        )
        return None
    return path.read_bytes()


@contextmanager
def timed(label: str):
    start = time.perf_counter()
    yield
    print(f"[timing] {label}: {time.perf_counter() - start:.2f}s")


def _play_message(audio: bytes | None, trigger) -> None:
    if audio:
        audio_io.play_pcm_stream([audio], tts.PCM_SAMPLE_RATE, trigger)


def _wait_for_hangup(trigger) -> None:
    """After the call has been ended on our side (offline, quota, ...), wait for the
    handset to go back down. Otherwise a still-lifted handset counts as a fresh
    pickup and the greeting immediately plays again.
    """
    while not trigger.is_hung_up():
        time.sleep(0.1)


def handle_call(trigger, greeting_audio: bytes, messages: dict[str, bytes | None]) -> None:
    if not connectivity.is_online():
        print("[offline] no internet connection")
        _play_message(messages["offline"], trigger)
        _wait_for_hangup(trigger)
        print("Call ended.\n")
        return

    conversation = Conversation()
    with timed("greeting playback"):
        audio_io.play_pcm_stream([greeting_audio], tts.PCM_SAMPLE_RATE, trigger)

    while not trigger.is_hung_up():
        with timed("record (includes caller's speaking time)"):
            samples = audio_io.record_until_silence(trigger)

        if trigger.poll_hung_up():
            break

        wav_bytes = audio_io.audio_to_wav_bytes(samples)
        result = {"heard": None, "reply": None}

        def produce():
            with timed("stt"):
                result["heard"] = stt.transcribe(wav_bytes)
            if not result["heard"] or trigger.poll_hung_up():
                return
            with timed("llm"):
                result["reply"] = conversation.ask(result["heard"])
            if trigger.poll_hung_up():
                return
            with timed("tts:synthesize"):
                yield from tts.synthesize_stream(result["reply"])

        try:
            with timed("reply (wait+playback)"):
                audio_io.play_with_comfort_noise(produce, tts.PCM_SAMPLE_RATE, trigger)
        except Exception as e:
            # Check connectivity first, so an offline failure gets the offline message
            # rather than a misleading quota/unavailable one.
            if not connectivity.is_online():
                print(f"[offline] turn failed: {e!r}")
                _play_message(messages["offline"], trigger)
            elif isinstance(e, QuotaExceededError):
                print(f"[quota] {e}")
                _play_message(messages["quota"], trigger)
            elif isinstance(e, AllProvidersFailedError):
                print(f"[fallback] {e}")
                _play_message(messages["unavailable"], trigger)
            else:
                raise
            _wait_for_hangup(trigger)
            break

        heard = result["heard"]
        if not heard:
            continue
        print(f"You said: {heard}")

        reply = result["reply"]
        if reply is None:
            break
        print(f"{conversation.last_provider}: {reply}")

    print("Call ended.\n")


def main() -> None:
    trigger = get_trigger(config.PHONE_TRIGGER, config.HOOK_GPIO_PIN)
    greeting_audio = _load_greeting_audio(config.LLM_PROVIDER_CHAIN[0])
    messages = {name: _load_message_audio(name) for name in ("offline", "quota", "unavailable")}
    with timed("warmup"):
        tts.warm_up()
        if config.STT_PROVIDER == "openai":
            stt.warm_up()
        if config.CHILD_SAFETY_ENABLED:
            safety.warm_up()
    print(f"Ready. Using '{config.PHONE_TRIGGER}' trigger.")
    while True:
        trigger.wait_for_pickup()
        handle_call(trigger, greeting_audio, messages)


if __name__ == "__main__":
    main()
