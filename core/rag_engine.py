from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from core.llm import get_llm
from core.vector_store import build_vector_store, get_retriever, load_vector_store

# How many previous chat messages are sent along with a new question.
MAX_HISTORY_MESSAGES = 6

SYSTEM_PROMPT = """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history", optional=True),
    ("human", "{question}"),
])


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _retrieval_query(inputs: dict) -> str:
    # Follow-ups like "who owns that?" retrieve poorly on their own, so
    # include the previous user question in the search query.
    previous = [m.content for m in inputs.get("history", []) if isinstance(m, HumanMessage)]
    if previous:
        return f"{previous[-1]}\n{inputs['question']}"
    return inputs["question"]


def _make_chain(vector_store, k: int = 4):
    retriever = get_retriever(vector_store, k=k)
    return (
        {
            "context": RunnableLambda(_retrieval_query) | retriever | RunnableLambda(format_docs),
            "question": RunnableLambda(lambda x: x["question"]),
            "history": RunnableLambda(lambda x: x.get("history", [])),
        }
        | PROMPT
        | get_llm(0.3)
        | StrOutputParser()
    )


def build_rag_chain(transcript: str):
    return _make_chain(build_vector_store(transcript))


def load_rag_chain(collection_name: str):
    """Rebuild a chain for a previously analysed meeting."""
    return _make_chain(load_vector_store(collection_name))


def _to_messages(history: list[dict] | None) -> list:
    messages = []
    for msg in (history or [])[-MAX_HISTORY_MESSAGES:]:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(cls(content=msg["content"]))
    return messages


def ask_question(rag_chain, question: str, history: list[dict] | None = None) -> str:
    """history: list of {"role": "user"|"assistant", "content": str} from earlier turns."""
    return rag_chain.invoke({"question": question, "history": _to_messages(history)})


def stream_answer(rag_chain, question: str, history: list[dict] | None = None) -> Iterator[str]:
    yield from rag_chain.stream({"question": question, "history": _to_messages(history)})
