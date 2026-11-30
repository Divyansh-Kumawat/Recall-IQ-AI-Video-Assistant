from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.llm import text_chain

MAP_PROMPT = (
    "Summarize this portion of a meeting transcript concisely. "
    "Keep names, numbers, decisions and commitments."
)
REDUCE_PROMPT = (
    "You are an expert meeting summarizer. Combine these partial summaries "
    "into one final professional meeting summary in bullet points."
)
SINGLE_PROMPT = (
    "You are an expert meeting summarizer. Write a professional summary of "
    "this meeting transcript in bullet points."
)
TITLE_PROMPT = (
    "Based on the meeting transcript, generate a short professional meeting title "
    "(max 8 words). Only return the title, nothing else."
)


def split_transcript(transcript: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    chunks = split_transcript(transcript)
    if not chunks:
        return "No content to summarize."

    # Short transcript: one call is enough (no map-reduce round trip).
    if len(chunks) == 1:
        return text_chain(SINGLE_PROMPT).invoke({"text": chunks[0]})

    # Map step runs concurrently instead of one chunk at a time.
    partials = text_chain(MAP_PROMPT).batch(
        [{"text": chunk} for chunk in chunks],
        config={"max_concurrency": 4},
    )
    return text_chain(REDUCE_PROMPT).invoke({"text": "\n\n".join(partials)})


def generate_title(transcript: str) -> str:
    title = text_chain(TITLE_PROMPT).invoke({"text": transcript[:2000]})
    return title.strip().strip('"').strip("*").strip()
