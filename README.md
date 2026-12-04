# cloud-phone

Turn an old landline handset into a voice interface for an LLM. Pick up the
handset, talk, and Claude, Gemini, or ChatGPT talks back — powered by a
Raspberry Pi, the Anthropic, Google, and OpenAI APIs (with automatic fallback
between them), and speech-to-text/text-to-speech.

## How it works

`cloud_phone/main.py` runs a simple loop:

1. Wait for the phone to be picked up (hook switch, or Enter key for testing).
2. Play a greeting through the earpiece. This is a pre-recorded clip (one per
   provider, in `assets/greetings/`) rather than a live TTS call, so there's
   no synthesis latency before the caller hears anything. The greeting used
   is for the first provider in `LLM_PROVIDERS`.
3. Record until the caller stops talking (silence detection), transcribe it
   (`stt.py`, via OpenAI Whisper or Wispr Flow), send it to the `LLM_PROVIDERS`
   fallback chain (`assistant.py`, keeping the conversation history for the
   call; if a provider fails for any reason, the next one in the chain is
   tried automatically), and speak the reply back (`tts.py`, via OpenAI TTS).
   While all that's happening, the caller hears quiet comfort noise
   (`comfort_noise.py`) instead of dead air.
4. Repeat until the handset goes back on the hook, then reset the
   conversation for the next call.

The pickup/hangup detection is abstracted behind `trigger.py` so you can
develop entirely on a laptop (`PHONE_TRIGGER=keyboard`) before wiring up real
hardware (`PHONE_TRIGGER=gpio`).

## Parts list

- Raspberry Pi (3B+, 4, or Zero 2 W all work) + power supply + microSD card
- An old landline handset with its hook switch (either a full phone body, or
  just a handset + cradle/switch assembly)
- USB sound card / audio adapter with a mic-in and headphone-out (the Pi has
  no built-in mic input, so this is required)
- Multimeter, for identifying the handset's wire pairs
- Jumper wires (female-to-female, or male-to-female) for the hook switch
- Soldering iron, solder, heat shrink
- Small enclosure or perfboard to mount the Pi and wiring inside/behind the
  phone (optional, but recommended once it's working)

## Hardware build

### Wiring the handset to the USB sound card

Old handsets connect via a 4-wire cable (usually an RJ9/RJ22 modular plug):
one pair for the earpiece (receiver) and one pair for the microphone
(transmitter). Cut the cable and use a multimeter's continuity/resistance
mode to tell the pairs apart — the mic pair is typically much higher
resistance than the earpiece pair.

- Solder the earpiece pair to a 3.5mm TRS plug and connect it to the sound
  card's headphone/speaker-out jack.
- Solder the mic pair to a 3.5mm TRS plug and connect it to the sound card's
  mic-in jack.

Most electret handset mics work fine off the small bias voltage a USB sound
card's mic input provides. If your handset has an old carbon-granule
microphone (common on very old rotary phones) it won't work directly off a
sound card mic input and will need a bias/amplifier circuit — swapping in a
modern electret capsule is usually simpler.

Once connected, list audio devices from the Pi to get the exact names/indices:

```bash
python -m sounddevice
```

Set `INPUT_DEVICE` / `OUTPUT_DEVICE` in `.env` if the sound card isn't picked
up as the system default (see Configuration below).

### Wiring the hook switch

The hook switch is just a mechanical switch that opens or closes when the
handset is lifted. Wire one leg to a GPIO pin and the other to any ground pin
on the Pi's header — the code uses gpiozero's internal pull-up
(`Button(pin, pull_up=True)`), so no external resistor is needed.

- Signal leg → GPIO17 (BCM numbering, physical pin 11) by default, or
  whichever pin you set as `HOOK_GPIO_PIN`
- Other leg → any GND pin (e.g. physical pin 9)

`gpiozero`'s `Button.is_pressed` is `True` when the switch contact is closed.
`trigger.py` assumes closed == handset lifted. Old phones vary in which state
the switch is in when on-hook vs. off-hook, so test it: run with
`PHONE_TRIGGER=gpio`, watch the logs while lifting/hanging up the handset,
and if pickup/hangup are backwards, swap the assumption in
`GPIOTrigger.is_hung_up()` (`cloud_phone/trigger.py`).

## Setting up the Pi

1. Flash Raspberry Pi OS (Lite is fine — this runs headless) with the
   Raspberry Pi Imager. In the imager's settings, enable SSH and configure
   Wi-Fi so you can connect without a monitor.
2. SSH in and install system dependencies:

   ```bash
   ping brett-pi.local
   ssh brett@brett-pi.local
   sudo apt update && sudo apt install git -y
   sudo apt update
   sudo apt install -y python3-venv python3-pip portaudio19-dev libsndfile1
   ```

   (`portaudio19-dev` is required for `sounddevice`; `libsndfile1` for
   `soundfile`.)
3. Clone the repo and set up a virtualenv:

   ```bash
   git clone <this-repo-url> cloud-phone
   cd cloud-phone
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   python3 -m venv --system-site-packages /home/brett/cloud-phone/venv
   ```
4. Copy the env file and fill in your keys:

   ```bash
   cp .env.example .env
   ```
5. Plug in the USB sound card and run `python -m sounddevice` to confirm it's
   detected, setting `INPUT_DEVICE`/`OUTPUT_DEVICE` in `.env` if needed.
6. Test the software first with `PHONE_TRIGGER=keyboard` (no hardware wiring
   required — see Running below) before wiring up the hook switch.
7. Once the hook switch is wired, set `PHONE_TRIGGER=gpio` in `.env` and test
   with the real handset.

## Configuration

All configuration is via environment variables, loaded from `.env`
(`cloud_phone/config.py`). See `.env.example` for the full list with
defaults; the notable ones:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Required. Used for TTS, STT (with the default `STT_PROVIDER=openai`), moderation, and replies if `openai` is in `LLM_PROVIDERS`. |
| `LLM_PROVIDERS` | Comma-separated fallback chain of `claude`, `gemini`, `openai`, tried in order per reply. Defaults to `gemini,openai,claude`; falls through to the next provider on any failure (overloaded, out of quota, network error, missing key, etc.) within the same turn. |
| `ANTHROPIC_API_KEY` | Required if `claude` is in `LLM_PROVIDERS`. |
| `CLAUDE_MODEL` | Defaults to `claude-sonnet-5`. |
| `GEMINI_API_KEY` | Required if `gemini` is in `LLM_PROVIDERS`. Get one at https://aistudio.google.com/apikey. |
| `GEMINI_MODEL` | Defaults to `gemini-flash-latest`. |
| `OPENAI_CHAT_MODEL` | Used for replies if `openai` is in `LLM_PROVIDERS`. Defaults to `gpt-4o-mini`. |
| `STT_PROVIDER` | `openai` (default, Whisper via `OPENAI_API_KEY`) or `wispr`. |
| `WISPR_FLOW_API_KEY` | Required if `STT_PROVIDER=wispr`. Get one at https://platform.wisprflow.ai/. |
| `PHONE_TRIGGER` | `keyboard` (default, for development) or `gpio` (real hook switch). |
| `HOOK_GPIO_PIN` | BCM pin number for the hook switch. Default `17`. |
| `INPUT_DEVICE` / `OUTPUT_DEVICE` | Override the audio device used, if not the system default. |
| `OUTPUT_VOLUME` | Software gain multiplier applied to playback. Defaults to `1.5`. |
| `COMFORT_NOISE_ENABLED` | Play quiet R2D2-style beeps/chirps while waiting for STT/LLM/TTS instead of dead air. Defaults to `true`. |
| `COMFORT_NOISE_VOLUME` | Comfort noise loudness before `OUTPUT_VOLUME` scaling. Defaults to `0.11`. |
| `CHILD_SAFETY_ENABLED` | Moderate every LLM reply via OpenAI's moderation API before speaking it, swapping in a canned safe reply if flagged (or if the check itself fails). Defaults to `true`. |
| `CHILD_SAFETY_FALLBACK_REPLY` | Spoken instead of a reply that fails the moderation check. Defaults to `"Let's talk about something else -- what else are you curious about?"` |
| `TTS_MODEL` / `TTS_VOICE` | OpenAI TTS model/voice. Defaults `tts-1` / `alloy`. |
| `SILENCE_THRESHOLD` / `SILENCE_DURATION` | Tune end-of-speech detection sensitivity. |
| `MAX_RECORDING_SECONDS` | Hard cap on a single turn's recording length. |

## Updating the greeting

The greeting played at pickup (`config.GREETINGS`, one line per provider) is
pre-recorded to `assets/greetings/<provider>.pcm` rather than synthesized
live. If you change the greeting text, `TTS_VOICE`, or `TTS_MODEL`,
regenerate the affected asset(s) and commit the result:

```bash
python scripts/generate_greeting.py            # regenerate every provider
python scripts/generate_greeting.py gemini     # or just one
```

The app fails fast at startup if the first provider in `LLM_PROVIDERS`
doesn't have a greeting asset.

## When the Pi is offline

At pickup, and whenever a turn fails, the phone checks that it can reach
`ONLINE_CHECK_HOST` (default `api.openai.com`). If it can't, it plays
`assets/offline.pcm` ("I'm offline. Please connect me to a wifi network so I
can answer your questions.") and waits for the handset to be hung up. That
clip is pre-recorded because text-to-speech needs the internet too. After
changing `OFFLINE_MESSAGE` in `cloud_phone/config.py`, regenerate it:

```bash
python scripts/generate_greeting.py offline
```

## When a provider is out of credits

If a turn fails because a provider is out of credits or rate-limited, the phone
plays `assets/quota.pcm` ("Sorry, I've run out of credits…") and ends the call.
If every model in `LLM_PROVIDERS` fails, it plays `assets/unavailable.pcm`. Both
are pre-recorded for the same reason as the offline clip: the provider that ran
out is often OpenAI, which also does text-to-speech, so a live apology would fail
too. The journal (`journalctl -u cloud-phone`) says which provider failed. After
changing `QUOTA_MESSAGE` or `UNAVAILABLE_MESSAGE` in `cloud_phone/config.py`:

```bash
python scripts/generate_greeting.py quota
python scripts/generate_greeting.py unavailable
```

## Running

```bash
source venv/bin/activate
python -m cloud_phone.main
```

With `PHONE_TRIGGER=keyboard`, press Enter to "pick up," talk, press Enter
between turns, and type `hangup` to end the call. With `PHONE_TRIGGER=gpio`,
it just waits for the real handset.

## Running on boot

To have the phone come alive automatically when the Pi powers on, add a
systemd service:

```ini
# /etc/systemd/system/cloud-phone.service
[Unit]
Description=cloud-phone
After=network-online.target sound.target
Wants=network-online.target

[Service]
WorkingDirectory=/home/brett/cloud-phone
Environment=PYTHONUNBUFFERED=1
ExecStart=/home/brett/cloud-phone/venv/bin/python -m cloud_phone.main
Restart=on-failure
User=brett

[Install]
WantedBy=multi-user.target
```

```bash
sudo cp cloud-phone.service.example /etc/systemd/system/cloud-phone.service
```

or:
```bash
sudo nano /etc/systemd/system/cloud-phone.service
```

Then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now cloud-phone
sudo systemctl start cloud-phone.service
sudo systemctl status cloud-phone.service
journalctl -u cloud-phone -f   # to watch logs
```

## Pushing changes
When this repo changes ssh into device then:
```bash
   ping brett-pi.local
   ssh brett@brett-pi.local
   cd cloud-phone
   git pull
   sudo systemctl daemon-reload && sudo systemctl restart cloud-phone
   journalctl -u cloud-phone -f   # if you want to watch logs
```

## Changing the Wi-Fi network

The Pi only knows the network it was flashed with. To move it to a new one
without a keyboard or monitor, pull the SD card, mount it on the Mac (only the
`bootfs` partition shows up; macOS can't read the ext4 root), and edit three
files in `/Volumes/bootfs`:

1. `network-config` — replace the `access-points` block with the new SSID and
   password. A plain-text password is fine and works better than a hashed PSK
   on a WPA2/WPA3 mixed-mode router:

   ```yaml
   access-points:
     "NEW_SSID":
       password: "NEW_PASSWORD"
   ```

2. `meta-data` — change the `instance-id` to any new value.
3. `cmdline.txt` — change the `i=` value after `ds=nocloud;` to the **same**
   new value. This is the step that's easy to miss: cloud-init only re-applies
   `network-config` when the instance ID changes, and the kernel command line
   overrides `meta-data`, so bumping `meta-data` alone does nothing.

Eject the card, boot the Pi, and wait two to three minutes (the new instance ID
triggers a full cloud-init first-run). The SSH host key is regenerated on that
boot, so clear the old one before connecting:

```bash
ssh-keygen -R brett-pi.local
ping brett-pi.local
ssh brett@brett-pi.local
```

The user password is also reset to the one set in the Imager.

## Troubleshooting

- **No audio devices found / wrong device picked**: run
  `python -m sounddevice` to list devices and their indices/names, and set
  `INPUT_DEVICE`/`OUTPUT_DEVICE` in `.env` explicitly.
- **Pickup/hangup logic seems inverted**: see "Wiring the hook switch" above
  — flip the assumption in `GPIOTrigger.is_hung_up()`.
- **`WISPR_FLOW_API_KEY is not set` error**: you have `STT_PROVIDER=wispr`;
  either set the key, or switch back to the default `STT_PROVIDER=openai`.
