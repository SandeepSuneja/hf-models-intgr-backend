# Text Speech AI — Backend

FastAPI service that powers the [text-speech-ai-frontend](https://github.com/) app with:

- **Speech-to-text** — transcribes uploaded audio using [OpenAI Whisper](https://huggingface.co/openai/whisper-base) (`openai/whisper-base`)
- **Translation** — translates English text into Indian and other languages using [Meta M2M100](https://huggingface.co/facebook/m2m100_418M) (`facebook/m2m100_418M`)

Models are loaded from Hugging Face on first request and cached locally (typically under your user profile `.cache/huggingface` directory).

## Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- **pip**
- **~2 GB free disk space** for Python packages and downloaded model weights
- **Internet access** on first run (models are downloaded automatically)

Optional:

- **NVIDIA GPU + CUDA** — PyTorch will use GPU if available; CPU works but is slower for transcription and translation
- **Hugging Face account + token** — only required if you switch to a gated model (see [Environment variables](#environment-variables))

## Project structure

```
text-speech-ai-backend/
├── app/
│   ├── main.py                 # FastAPI app, CORS, route registration
│   ├── routes/
│   │   ├── speech.py           # POST /speech-to-text
│   │   └── translation.py      # POST /translate
│   └── services/
│       ├── speech_service.py   # Whisper ASR + audio decoding (ffmpeg/librosa)
│       └── translation_service.py
├── uploads/                    # Runtime audio uploads (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd text-speech-ai-backend
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** Installing `torch` can take several minutes. On first startup, Hugging Face will download Whisper and M2M100 weights (hundreds of MB each).

### 4. Configure environment variables (optional)

Create a `.env` file in the project root if you need custom settings:

```env
# Optional — only required for gated Hugging Face models
HF_TOKEN=hf_xxxxxxxxxxxxxxxx

# Optional — default is facebook/m2m100_418M
TRANSLATION_MODEL=facebook/m2m100_418M
```

Load these into your shell before starting the server, or use a tool such as [python-dotenv](https://pypi.org/project/python-dotenv/) if you add it to the project.

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | No | — | Hugging Face access token for gated models |
| `TRANSLATION_MODEL` | No | `facebook/m2m100_418M` | Hugging Face model ID for translation |

The default translation model is public and does **not** require a token.

### 5. Run the development server

From the project root (with the virtual environment activated):

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:

- **Base URL:** `http://localhost:8000`
- **Interactive docs:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

CORS is enabled for all origins so the Angular frontend (`http://localhost:4200`) can call the API during local development.

## Frontend integration

The companion frontend expects the backend at `http://localhost:8000` (see `environment.apiBaseUrl` in the frontend repo). Start both services:

1. Backend: `uvicorn app.main:app --reload --port 8000`
2. Frontend: `ng serve` (typically on port 4200)

## API reference

### `POST /speech-to-text`

Transcribes an audio file to text.

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` or `audio` | file | Yes | Audio upload (e.g. `.webm`, `.wav`, `.mp3`, `.m4a`) |
| `language` | string | No | Reserved for future use; Whisper auto-detects language today |

**Example (curl)**

```bash
curl -X POST "http://localhost:8000/speech-to-text" \
  -F "file=@recording.webm"
```

**Success response (200)**

```json
{
  "text": "Hello, this is a test.",
  "language": null
}
```

**Error responses**

- `422` — missing audio file
- `400` — unsupported or corrupt audio

Supported formats include browser recordings (`.webm`, `.mp4`) via bundled ffmpeg, plus common formats handled by librosa.

---

### `POST /translate`

Translates **English** text to a target language.

**Content-Type:** `application/json`

**Request body**

```json
{
  "text": "Hello, how are you?",
  "target_lang": "hi"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | Yes | Source text (English) |
| `target_lang` | string | Yes | ISO 639-1 language code |

**Supported target languages (examples)**

`hi`, `ta`, `kn`, `ml`, `mr`, `gu`, `bn`, `pa`, `or`, `ur`, `te`, `fr`, `de`, and others supported by M2M100.

**Example (curl)**

```bash
curl -X POST "http://localhost:8000/translate" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Hello, how are you?\", \"target_lang\": \"hi\"}"
```

**Success response (200)**

```json
{
  "translated_text": "नमस्ते, आप कैसे हैं?"
}
```

**Error responses**

- `422` — invalid request body
- `500` — unsupported `target_lang` (ValueError from service layer)

## How it works

### Speech-to-text

1. Uploaded audio is saved temporarily under `uploads/`.
2. Audio is decoded to 16 kHz mono (ffmpeg for web formats, librosa as fallback).
3. Whisper (`openai/whisper-base`) produces a transcript string.

### Translation

1. Input text is tokenized as English (`src_lang = "en"`).
2. M2M100 generates output in the requested `target_lang`.
3. Result is returned as `translated_text`.

To use a different model (e.g. IndicTrans2), request access on Hugging Face, set `HF_TOKEN`, update `TRANSLATION_MODEL`, and adjust `translation_service.py` if the API differs from M2M100.

## Troubleshooting

| Issue | Suggestion |
|-------|------------|
| Slow first request | Models download and load on startup/first use; subsequent requests are faster |
| Out of memory | Use a smaller translation model or run on a machine with more RAM/VRAM |
| `ffmpeg failed to decode audio` | Ensure the upload is a valid audio file; try re-recording or converting format |
| CORS errors from frontend | Confirm backend is on port 8000 and CORS middleware is active (`app/main.py`) |
| Gated model access denied | Set `HF_TOKEN` and accept the model license on huggingface.co |

## Dependencies

Key packages (see `requirements.txt` for the full list):

- **fastapi** / **uvicorn** — HTTP API
- **transformers** / **torch** / **torchaudio** — ML models
- **librosa** — audio loading
- **imageio-ffmpeg** — ffmpeg binary for browser audio formats
- **python-multipart** — file uploads

## License

Add your license here if applicable.
