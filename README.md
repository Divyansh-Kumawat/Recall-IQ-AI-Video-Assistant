# Recall IQ — AI Video / Meeting Assistant

Turn a YouTube link or a recording into a transcript, title, summary, action items,
key decisions and open questions — then chat with it (RAG).

**Pipeline:** yt-dlp / FFmpeg → Whisper (english) or Sarvam AI (hinglish → English)
→ Mistral via LangChain (summary + extraction) → Chroma + MiniLM embeddings (chat).

## Setup

1. Install [FFmpeg](https://ffmpeg.org/download.html) and make sure `ffmpeg` is on your PATH.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows  (source .venv/bin/activate on macOS/Linux)
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your `MISTRAL_API_KEY`
   (and `SARVAM_API_KEY` if you use the hinglish option).

## Run

```bash
streamlit run app.py   # web UI
python main.py         # command-line version
```

## Project  layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `main.py` | CLI |
| `core/pipeline.py` | End-to-end pipeline shared by the UI and CLI |
| `core/config.py` | Loads `.env`; settings helpers |
| `core/llm.py` | Shared Mistral client + prompt chain helper |
| `core/transcriber.py` | Whisper / Sarvam transcription |
| `core/summarizer.py` | Title + map-reduce summary |
| `core/extractor.py` | Action items, decisions, open questions |
| `core/vector_store.py`, `core/rag_engine.py` | Chroma store (one collection per transcript) and chat chain |
| `utils/audio_processor.py` | Download, convert to 16 kHz mono WAV, chunk |

Runtime data is written to `downloads/` (audio) and `vector_db/` (embeddings); both are git-ignored.
