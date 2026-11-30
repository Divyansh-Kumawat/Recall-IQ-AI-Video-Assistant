"""The end-to-end pipeline, shared by the Streamlit app and the CLI."""
import tempfile
from collections.abc import Callable

import core.config  # noqa: F401  (loads .env before anything else)
from core.extractor import extract_all
from core.rag_engine import build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from core.vector_store import collection_name_for
from utils.audio_processor import chunk_audio, prepare_audio

# (key, icon, label) in execution order
STEPS = [
    ("audio", "🔊", "Audio processing"),
    ("transcript", "📝", "Transcription"),
    ("title", "🏷️", "Title generation"),
    ("summary", "📋", "Summarisation"),
    ("extract", "🔍", "Extraction"),
    ("rag", "🧠", "RAG engine"),
]

StepCallback = Callable[[str, str], None]  # (step_key, "active" | "done")


def run_pipeline(source: str, language: str = "english", on_step: StepCallback | None = None) -> dict:
    def step(key: str, state: str) -> None:
        if on_step:
            on_step(key, state)

    step("audio", "active")
    wav_path = prepare_audio(source)
    # Chunks are temporary; they are deleted once transcription is done.
    with tempfile.TemporaryDirectory(prefix="recalliq_", ignore_cleanup_errors=True) as tmp:
        chunks = chunk_audio(wav_path, out_dir=tmp)
        print(f"Audio ready — {len(chunks)} chunk(s).")
        step("audio", "done")

        step("transcript", "active")
        transcript = transcribe_all(chunks, language)
    if not transcript:
        raise ValueError("No speech was detected in the audio.")
    step("transcript", "done")

    step("title", "active")
    title = generate_title(transcript)
    step("title", "done")

    step("summary", "active")
    summary = summarize(transcript)
    step("summary", "done")

    step("extract", "active")
    insights = extract_all(transcript)
    step("extract", "done")

    step("rag", "active")
    rag_chain = build_rag_chain(transcript)
    step("rag", "done")

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        **insights,  # action_items, key_decisions, open_questions
        "rag_chain": rag_chain,
        "collection_name": collection_name_for(transcript),
    }


def to_markdown(result: dict) -> str:
    """Render the analysis as a Markdown report."""
    return (
        f"# {result['title']}\n\n"
        f"## Summary\n\n{result['summary']}\n\n"
        f"## Action Items\n\n{result['action_items']}\n\n"
        f"## Key Decisions\n\n{result['key_decisions']}\n\n"
        f"## Open Questions\n\n{result['open_questions']}\n\n"
        f"## Transcript\n\n{result['transcript']}\n"
    )
