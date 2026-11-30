"""Extract action items, key decisions and open questions from a transcript."""
from langchain_core.runnables import RunnableParallel

from core.llm import text_chain

ACTION_ITEMS_PROMPT = (
    "You are an expert meeting analyst. From the meeting transcript, "
    "extract all action items. For each provide:\n"
    "- Task description\n"
    "- Owner (who is responsible)\n"
    "- Deadline (if mentioned, else write 'Not specified')\n\n"
    "Format as a numbered list. If none found say 'No action items found.'"
)
DECISIONS_PROMPT = (
    "You are an expert meeting analyst. From the meeting transcript, "
    "extract all key decisions made. Format as a numbered list. "
    "If none found say 'No key decisions found.'"
)
QUESTIONS_PROMPT = (
    "You are an expert meeting analyst. From the meeting transcript, extract all "
    "unresolved questions or topics needing follow-up. Format as a numbered list. "
    "If none found say 'No open questions found.'"
)

TEMPERATURE = 0.2


def extract_action_items(transcript: str) -> str:
    return text_chain(ACTION_ITEMS_PROMPT, TEMPERATURE).invoke({"text": transcript})


def extract_key_decisions(transcript: str) -> str:
    return text_chain(DECISIONS_PROMPT, TEMPERATURE).invoke({"text": transcript})


def extract_questions(transcript: str) -> str:
    return text_chain(QUESTIONS_PROMPT, TEMPERATURE).invoke({"text": transcript})


def extract_all(transcript: str) -> dict:
    """Run all three extractions concurrently.

    Returns a dict with keys: action_items, key_decisions, open_questions.
    """
    chain = RunnableParallel(
        action_items=text_chain(ACTION_ITEMS_PROMPT, TEMPERATURE),
        key_decisions=text_chain(DECISIONS_PROMPT, TEMPERATURE),
        open_questions=text_chain(QUESTIONS_PROMPT, TEMPERATURE),
    )
    return chain.invoke({"text": transcript})
