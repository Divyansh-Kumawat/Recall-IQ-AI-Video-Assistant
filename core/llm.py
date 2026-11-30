"""Shared Mistral LLM factory and a helper for simple "system prompt + text" chains."""
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from core.config import get_setting, require_setting


@lru_cache(maxsize=None)
def get_llm(temperature: float = 0.3) -> ChatMistralAI:
    return ChatMistralAI(
        model=get_setting("MISTRAL_MODEL", "mistral-small-latest"),
        api_key=require_setting("MISTRAL_API_KEY"),
        temperature=temperature,
    )


def text_chain(system_prompt: str, temperature: float = 0.3):
    """Chain that takes {"text": ...} and returns the model's reply as a string."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}"),
    ])
    return prompt | get_llm(temperature) | StrOutputParser()
