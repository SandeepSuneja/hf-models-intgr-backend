# hf-models-intgr-backend

FastAPI service that powers the **hf-models-intgr-ui** React frontend with:

- **Chat** — ChatGPT-style multi-turn conversations using [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) (`Qwen/Qwen3-14B`)
- **Speech-to-text** — transcribes uploaded audio using [OpenAI Whisper](https://huggingface.co/openai/whisper-base) (`openai/whisper-base`)
- **Translation** — translates English text into Indian and other languages using [Meta M2M100](https://huggingface.co/facebook/m2m100_418M) (`facebook/m2m100_418M`)

Whisper and M2M100 load at startup (on **CPU** to preserve GPU VRAM for chat). The chat model loads **lazily on the first `/chat` request**. All weights are downloaded from Hugging Face and cached locally (typically under `%USERPROFILE%\.cache\huggingface` on Windows).

## Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- **pip**
- **Internet access** on first run (models download automatically)

**Disk space**

| Component | Approx. download |
|-----------|------------------|
| Python packages + PyTorch (CUDA) | ~3–5 GB |
| Whisper + M2M100 | ~1 GB |
| Qwen3-14B (4-bit, full weights cached) | ~29 GB |
| Qwen3-14B-AWQ (pre-quantized alternative) | ~10 GB |

**GPU (recommended for chat)**

| Model variant | VRAM needed | Example hardware |
|---------------|-------------|------------------|
| Qwen3-14B + 4-bit (default) | ~10 GB | RTX 4070 / 4070 SUPER (12 GB) |
| Qwen3-14B-AWQ | ~10 GB | RTX 4070 / 4070 SUPER (12 GB) |
| Qwen3-14B full FP16/BF16 | ~30 GB | A100, RTX 4090 24 GB+ |

Optional:

- **NVIDIA GPU + CUDA PyTorch** — required for practical chat latency; CPU works for Whisper/translation but Qwen3-14B on CPU is very slow
- **Hugging Face account + token** — only required for gated models (see [Environment variables](#environment-variables))

## Project structure

```
hf-models-intgr-backend/
├── app/
│   ├── main.py                 # FastAPI app, CORS, route registration
│   ├── routes/
│   │   ├── chat.py             # GET /chat/status, POST /chat
│   │   ├── speech.py           # POST /speech-to-text
│   │   └── translation.py      # POST /translate
│   └── services/
│       ├── chat_service.py     # Qwen3 chat + GPU/VRAM handling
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
git clone https://github.com/SandeepSuneja/hf-models-intgr-backend.git
cd hf-models-intgr-backend
```

### 2. Create and activate a virtual environment

**Always create a fresh venv in this project** — do not copy a `venv` folder from another repo. Copied venvs leave stale launcher paths and break `pip` / `uvicorn`.

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

Prefer `python -m pip` over bare `pip` if you see launcher errors (see [Troubleshooting](#troubleshooting)).

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Install CUDA PyTorch (NVIDIA GPU)

The default `pip install torch` from PyPI is often **CPU-only**. For GPU chat inference, install the CUDA build explicitly:

**Windows / Linux (CUDA 12.4 — works with recent NVIDIA drivers)**

```powershell
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install bitsandbytes
```

Verify:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

Expected output includes `True` and your GPU name (e.g. `NVIDIA GeForce RTX 4070 SUPER`).

> **Note:** Installing PyTorch can take several minutes. The first `/chat` request downloads Qwen3 weights (~29 GB for the full checkpoint, quantized at load time in 4-bit mode).

### 5. Configure environment variables (optional)

Set variables in your shell or a `.env` file (load with [python-dotenv](https://pypi.org/project/python-dotenv/) if you add it to the project):

```env
# Optional — gated Hugging Face models only
HF_TOKEN=hf_xxxxxxxxxxxxxxxx

# Translation
TRANSLATION_MODEL=facebook/m2m100_418M

# Chat (Qwen3)
CHAT_MODEL=Qwen/Qwen3-14B
CHAT_LOAD_IN_4BIT=true
CHAT_MAX_NEW_TOKENS=2048
CHAT_CPU_OFFLOAD=false
CHAT_GPU_MEMORY_GIB=10.5
```

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | No | — | Hugging Face token for gated models |
| `TRANSLATION_MODEL` | No | `facebook/m2m100_418M` | Translation model ID |
| `CHAT_MODEL` | No | `Qwen/Qwen3-14B` | Chat model ID; use `Qwen/Qwen3-14B-AWQ` for pre-quantized weights |
| `CHAT_LOAD_IN_4BIT` | No | `true` | 4-bit quantization via bitsandbytes (recommended for 12 GB GPUs) |
| `CHAT_MAX_NEW_TOKENS` | No | `2048` | Default max tokens per chat reply |
| `CHAT_CPU_OFFLOAD` | No | `false` | Allow partial CPU offload when VRAM is tight (slower) |
| `CHAT_GPU_MEMORY_GIB` | No | `10.5` | GPU memory budget when `CHAT_CPU_OFFLOAD=true` |

Default models are public and do **not** require a token.

### 6. Run the development server

```powershell
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:

- **Base URL:** `http://localhost:8000`
- **Interactive docs:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

CORS is enabled for all origins so the React frontend (`http://localhost:4200`) can call the API during local development.

## Frontend integration

The companion frontend expects the backend at `http://localhost:8000` (see `VITE_API_BASE_URL` in the frontend repo). Start both services:

1. Backend: `python -m uvicorn app.main:app --reload --port 8000`
2. Frontend: `npm run dev` (typically on port 4200)

## API reference

### `GET /chat/status`

Reports GPU/CPU capabilities and current chat model configuration. Use this to confirm CUDA is enabled before calling `/chat`.

**Example**

```bash
curl "http://localhost:8000/chat/status"
```

**Success response (200)**

```json
{
  "chat_model": "Qwen/Qwen3-14B",
  "load_in_4bit": true,
  "cpu_offload": false,
  "gpu_memory_budget_gib": "10.5",
  "model_loaded": false,
  "device": "cuda",
  "pytorch_version": "2.6.0+cu124",
  "cuda_available": true,
  "gpu": {
    "name": "NVIDIA GeForce RTX 4070 SUPER",
    "vram_total_gb": 12.0,
    "vram_allocated_gb": 0.0,
    "cuda_version": "12.4"
  },
  "recommended_model": "Qwen/Qwen3-14B",
  "recommended_quantization": "4-bit (CHAT_LOAD_IN_4BIT=true) or Qwen/Qwen3-14B-AWQ",
  "notes": []
}
```

---

### `POST /chat`

ChatGPT-style multi-turn chat completion.

**Content-Type:** `application/json`

**Request body**

```json
{
  "messages": [
    {"role": "user", "content": "Hello! What can you help me with?"}
  ],
  "enable_thinking": false,
  "max_new_tokens": 1024,
  "temperature": 0.7,
  "top_p": 0.8
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `messages` | array | Yes | Conversation history (`system`, `user`, `assistant` roles) |
| `enable_thinking` | boolean | No | Qwen3 reasoning mode (default `false` for fast chat) |
| `max_new_tokens` | integer | No | Max reply length (1–8192; default from `CHAT_MAX_NEW_TOKENS`) |
| `temperature` | float | No | Sampling temperature (defaults: 0.7 chat, 0.6 thinking) |
| `top_p` | float | No | Nucleus sampling (defaults: 0.8 chat, 0.95 thinking) |

**Example (curl)**

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain quantum computing in simple terms.\"}]}"
```

**Success response (200)**

```json
{
  "message": {
    "role": "assistant",
    "content": "Quantum computing uses quantum bits..."
  },
  "model": "Qwen/Qwen3-14B",
  "usage": {
    "prompt_tokens": 42,
    "completion_tokens": 128
  }
}
```

When `enable_thinking` is `true`, the response may include a `thinking` field on `message` with the model's internal reasoning trace.

**Error responses**

- `422` — empty or invalid `messages`
- `500` — model load or generation failure (often VRAM-related; see [Troubleshooting](#troubleshooting))

---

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
- `500` — unsupported `target_lang`

## How it works

### Chat (Qwen3-14B)

1. Whisper and M2M100 are pinned to **CPU** so the GPU is reserved for chat.
2. On the first `/chat` request, Qwen3 is loaded with **4-bit quantization** (bitsandbytes) when `CHAT_LOAD_IN_4BIT=true` and CUDA is available.
3. Messages are formatted with Qwen3's chat template (`apply_chat_template`).
4. The model generates a reply; optional thinking content is parsed when `enable_thinking=true`.

**VRAM tips for 12 GB GPUs**

- Keep `CHAT_LOAD_IN_4BIT=true` (default).
- Close other GPU-heavy applications before the first chat request.
- If you see CPU/disk dispatch errors, set `CHAT_CPU_OFFLOAD=true` or switch to `Qwen/Qwen3-14B-AWQ`:

  ```powershell
  $env:CHAT_MODEL = "Qwen/Qwen3-14B-AWQ"
  $env:CHAT_LOAD_IN_4BIT = "false"
  ```

Requires `transformers>=4.51.0` for Qwen3 support (older versions raise `KeyError: 'qwen3'`).

### Speech-to-text

1. Uploaded audio is saved temporarily under `uploads/`.
2. Audio is decoded to 16 kHz mono (ffmpeg for web formats, librosa as fallback).
3. Whisper (`openai/whisper-base`) on CPU produces a transcript string.

### Translation

1. Input text is tokenized as English (`src_lang = "en"`).
2. M2M100 on CPU generates output in the requested `target_lang`.
3. Result is returned as `translated_text`.

To use a different translation model (e.g. IndicTrans2), request access on Hugging Face, set `HF_TOKEN`, update `TRANSLATION_MODEL`, and adjust `translation_service.py` if the API differs from M2M100.

## Troubleshooting

| Issue | Suggestion |
|-------|------------|
| `Fatal error in launcher` / stale `python.exe` path | Venv was copied from another project. Use `python -m pip` and `python -m uvicorn` instead of `pip` / `uvicorn`, or recreate the venv (see below) |
| `cuda_available: false` in `/chat/status` | Reinstall CUDA PyTorch: `python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124` |
| `Some modules are dispatched on the CPU or the disk` | Not enough VRAM for 4-bit Qwen3. Restart server (Whisper/M2M100 must load on CPU). Set `CHAT_CPU_OFFLOAD=true` or use `Qwen/Qwen3-14B-AWQ` |
| Slow first chat request | Qwen3 weights download and load on first use (~10–20+ min download); later requests are faster |
| Out of GPU memory | Enable 4-bit (`CHAT_LOAD_IN_4BIT=true`), use AWQ model, or set `CHAT_CPU_OFFLOAD=true` |
| Out of system RAM | Qwen3-14B on CPU needs 32+ GB RAM; use a GPU with 4-bit quantization instead |
| `KeyError: 'qwen3'` | Upgrade transformers: `python -m pip install "transformers>=4.51.0"` |
| `ffmpeg failed to decode audio` | Ensure the upload is valid audio; try re-recording or converting format |
| CORS errors from frontend | Confirm backend is on port 8000 and CORS middleware is active (`app/main.py`) |
| Gated model access denied | Set `HF_TOKEN` and accept the model license on huggingface.co |
| Hugging Face symlink warning on Windows | Enable [Developer Mode](https://learn.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development) or ignore (caching still works) |

### Recreate a broken virtual environment

```powershell
deactivate
Remove-Item -Recurse -Force venv
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install bitsandbytes
```

## Dependencies

Key packages (see `requirements.txt` for the full list):

- **fastapi** / **uvicorn** — HTTP API
- **transformers** (≥4.51.0) / **torch** / **torchaudio** — ML models
- **bitsandbytes** — 4-bit quantization for Qwen3 on consumer GPUs
- **accelerate** — device mapping and model loading
- **librosa** — audio loading
- **imageio-ffmpeg** — ffmpeg binary for browser audio formats
- **python-multipart** — file uploads

## License

Add your license here if applicable.
