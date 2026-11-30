import os

import requests
import torch
import whisper
from pydub import AudioSegment

from core.config import get_setting, require_setting

# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (with a 5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"

_model = None
_model_name = None


def load_model():
    """Load Whisper once per process (settings are read at call time, after .env is loaded)."""
    global _model, _model_name
    name = get_setting("WHISPER_MODEL", "small")
    if _model is None or _model_name != name:
        print(f"Loading Whisper model: {name} ...")
        _model = whisper.load_model(name)
        _model_name = name
        print("Whisper model loaded.")
    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model()
    # fp16 only works on GPU; passing it explicitly avoids a warning on CPU.
    result = model.transcribe(chunk_path, task="transcribe", fp16=torch.cuda.is_available())
    return result["text"].strip()


def _send_to_sarvam(session: requests.Session, piece_path: str) -> str:
    """Send one ≤30s WAV file to Sarvam and return the English transcript."""
    with open(piece_path, "rb") as f:
        response = session.post(
            SARVAM_STT_TRANSLATE_URL,
            files={"file": (os.path.basename(piece_path), f, "audio/wav")},
            data={
                "model": get_setting("SARVAM_STT_MODEL", "saaras:v2.5"),
                "with_diarization": "false",
            },
            timeout=120,
        )

    if not response.ok:
        raise RuntimeError(f"Sarvam API returned {response.status_code}: {response.text[:500]}")

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Sarvam sync API only accepts ≤30s audio. We split this chunk into
    25-second pieces, send each separately, and join the transcripts.
    """
    api_key = require_setting("SARVAM_API_KEY")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    texts = []
    with requests.Session() as session:
        session.headers["api-subscription-key"] = api_key
        for i, start in enumerate(range(0, len(audio), piece_ms)):
            piece_path = f"{chunk_path}_sv_{i}.wav"
            audio[start: start + piece_ms].export(piece_path, format="wav")
            try:
                print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
                texts.append(_send_to_sarvam(session, piece_path))
            finally:
                if os.path.exists(piece_path):
                    os.remove(piece_path)

    return " ".join(t.strip() for t in texts if t.strip())


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english  → Whisper (local model)
    - hinglish → Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    texts = []
    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        texts.append(transcribe_chunk(chunk, language=language))

    print("Transcription complete.")
    return " ".join(t for t in texts if t).strip()
