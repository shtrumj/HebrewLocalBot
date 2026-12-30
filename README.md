# WhisperASR

Live Hebrew-first voice conversation app:

1. Speak into the microphone  
2. Local Whisper (MLX) transcribes your speech  
3. An assistant replies in text  
4. Local BlueTTS V3 speaks the reply  

The browser UI supports continuous conversation with voice-activity detection: pause after a sentence and the bot answers automatically, then keeps listening.

---

## What runs where

| Component | Default | Local? |
|---|---|---|
| Speech → text | `mlx-community/ivrit-ai-whisper-large-v3-turbo-mlx` | Yes (Apple Silicon / MLX) |
| Text → voice | BlueTTS V3 (`noa`) | Yes |
| Fallback TTS | macOS `say` (Carmit) | Yes |
| Answer text | Anthropic Claude Haiku (via `ANTHROPIC_API_KEY`) | No (cloud) |

If no LLM API key is set, a simple local fallback reply is used.

---

## Requirements

- macOS on Apple Silicon (recommended)
- Python **3.12+** for BlueTTS (managed by `uv`)
- Python **3.12–3.15** for the WhisperASR app venv
- [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- Microphone access in the browser
- Optional: `ANTHROPIC_API_KEY` in your environment for smart replies

Disk for BlueTTS V3 ONNX bundle: roughly **1–2 GB**.

---

## Quick start

### 1. Clone / open the project

```bash
cd /path/to/WhisperASR
```

### 2. Create the app virtualenv and install Python deps

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Download & set up BlueTTS V3 (local Hebrew TTS)

```bash
mkdir -p vendor
cd vendor

# Clone BlueTTS (once)
git clone --depth 1 https://github.com/maxmelichov/BlueTTS.git
cd BlueTTS

# Install BlueTTS runtime (creates its own Python 3.12 .venv)
uv sync
uv sync --extra server

# Download BlueV3 ONNX bundle + voices + Hebrew frontend
uv run python -c "from huggingface_hub import snapshot_download as d; d('notmax123/BlueV3-onnx', allow_patterns=['onnx/*', 'voices/*', 'frontend/*'], local_dir='bluev3_onnx')"

# Install bundled G2P wheel (macOS Apple Silicon included)
uv pip install --no-index --find-links ./bluev3_onnx/frontend polyg2p==0.1.0

# Optional: better Hebrew number/date reading
uv pip install hebrew-num2words

cd ../..
```

### 4. Configure credentials

```bash
cp credentials.example.json credentials.json
```

Edit `credentials.json` as needed. Defaults:

```json
{
  "host": "127.0.0.1",
  "port": 8000,
  "language": "he",
  "model": "mlx-community/ivrit-ai-whisper-large-v3-turbo-mlx",
  "llm_provider": "auto",
  "voice_reply": true,
  "tts_engine": "blue",
  "tts_voice": "noa"
}
```

For smart answers, export an API key before starting the server:

```bash
export ANTHROPIC_API_KEY="your-key"
```

Keys are read from the environment. Do not commit real secrets into `credentials.json`.

### 5. Start the server

```bash
source venv/bin/activate
export WHISPER_TTS_ENGINE=blue
python -m server.app
```

Open: [http://127.0.0.1:8000](http://127.0.0.1:8000)

First launch may take longer while the Whisper model downloads/warms up and BlueTTS loads.

---

## How to use the UI

1. Choose your **microphone** (for example AirPods) and click **רענון** if needed  
2. Keep language **עברית** and voice **Noa (BlueTTS V3)**  
3. Click **התחל שיחה**  
4. Wait for the bot greeting — cue becomes **אפשר לדבר עכשיו**  
5. Speak, then pause ~1 second  
6. The app transcribes → answers → speaks → listens again  
7. Click **סיים שיחה** when done  

Conversation history is saved under `data/conversations.jsonl` and shown in the UI for debugging.

---

## TTS engines

Set in `credentials.json` (`tts_engine`) or env `WHISPER_TTS_ENGINE`:

| Value | Engine | Notes |
|---|---|---|
| `blue` | BlueTTS V3 | Best local Hebrew quality (default) |
| `macos` | macOS `say` | Faster / simpler fallback (Carmit) |
| `edge` | Microsoft Edge online TTS | Cloud, slower |

BlueTTS voices include: `noa`, `maya`, `tamar`, `adam`, and more under `vendor/BlueTTS/bluev3_onnx/voices/`.

---

## Project layout

```text
WhisperASR/
  server/           FastAPI app, streaming ASR, assistant, TTS
  static/           Browser UI (mic + live transcript + voice replies)
  test/             Pytest suite
  vendor/BlueTTS/   Local BlueTTS V3 runtime + ONNX bundle
  data/             Saved Q&A history (created at runtime)
  credentials.json  Local config
  transcribe.py     CLI single-file transcription helper
  requirements.txt  App dependencies
```

---

## Useful API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/assistant` | LLM/TTS locality + available Blue voices |
| `GET` | `/api/metrics` | Transcription / reply timing |
| `POST` | `/api/reply` | Generate assistant text reply |
| `POST` | `/api/tts` | Synthesize speech audio |
| `GET` | `/api/history` | Recent Q&A turns |
| `WS` | `/ws/transcribe` | Streaming microphone PCM transcription |

Example TTS check:

```bash
curl -X POST http://127.0.0.1:8000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"שלום מה נשמע","language":"he","voice":"noa"}' \
  --output hello.wav
```

---

## Tests

```bash
source venv/bin/activate
export WHISPER_SKIP_WARMUP=1
export WHISPER_TTS_ENGINE=blue
pytest -q
```

---

## CLI transcription (files)

```bash
source venv/bin/activate
python transcribe.py /path/to/audio.wav --language he
```

---

## Troubleshooting

**Mic not found / switches to another device**  
Select AirPods explicitly, click **רענון**, then start. The app remembers the chosen device by label.

**Delay after “התחל שיחה”**  
Normal: mic + websocket + greeting TTS warm up. Wait for the spoken greeting / green cue **אפשר לדבר עכשיו**.

**BlueTTS errors**  
Confirm the bundle exists:

```bash
ls vendor/BlueTTS/bluev3_onnx/onnx
ls vendor/BlueTTS/bluev3_onnx/voices
```

Re-run the BlueTTS download steps above if missing.

**English-sounding voice**  
Use BlueTTS (`tts_engine: "blue"`, voice `noa`) — not browser `speechSynthesis`.

**No smart replies**  
Set `ANTHROPIC_API_KEY`. Without it, the app uses a simple local fallback.

---

## Tika

The PBX talks to Tika with `TIKA_API_CONTACTS_QUERY` in the `X-API-Key` header. The key can look up, create, and update contacts, search customers, push call summaries and reminders, and use the duplex call channel. The endpoint list and payloads are in [docs/tika-api.md](docs/tika-api.md).

---

## License notes

- This app code: project-local  
- Whisper model: see the Hugging Face model card for `mlx-community/ivrit-ai-whisper-large-v3-turbo-mlx`  
- BlueTTS / BlueV3: MIT / model licenses from [BlueTTS](https://github.com/maxmelichov/BlueTTS) and Hugging Face (`notmax123/BlueV3-onnx`)
