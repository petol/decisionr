from langchain_openai import ChatOpenAI

from decisionr.config import REQUESTY_BASE_URL, REQUESTY_API_KEY


def make_llm(model: str, temperature: float = 0.3) -> ChatOpenAI:
    kwargs: dict = dict(
        model=model,
        base_url=REQUESTY_BASE_URL,
        api_key=REQUESTY_API_KEY,
        temperature=temperature,
    )
    # Gemini thinking models require thought_signatures to be echoed back in
    # tool-call turns, which the OpenAI-compatible client doesn't support.
    # Disable thinking entirely for Google models.
    if model.startswith("google/"):
        kwargs["extra_body"] = {"thinking_config": {"thinking_budget": 0}}
    return ChatOpenAI(**kwargs)
