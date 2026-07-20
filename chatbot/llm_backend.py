"""
LLM backend setup - same pattern as the L1-01 Aria chatbot.

Isolating model instantiation here means the retrieval and prompt logic
never need to know which model/provider is behind the generation step.
"""

import sys

from langchain_ollama import ChatOllama

from chatbot.config import config


def get_llm() -> ChatOllama:
    return ChatOllama(
        model=config.ollama_model,
        base_url=config.ollama_base_url,
        temperature=config.llm_temperature,
    )


def check_ollama_connection() -> bool:
    try:
        import requests

        response = requests.get(f"{config.ollama_base_url}/api/tags", timeout=3)
        response.raise_for_status()
        available_models = [m["name"] for m in response.json().get("models", [])]

        model_found = any(
            config.ollama_model in m or m.startswith(config.ollama_model)
            for m in available_models
        )
        if not model_found:
            print(
                f"[warning] Model '{config.ollama_model}' not found in Ollama.\n"
                f"          Available models: {available_models or 'none'}\n"
                f"          Run: ollama pull {config.ollama_model}",
                file=sys.stderr,
            )
        return True
    except Exception as exc:
        print(
            f"[error] Could not reach Ollama at {config.ollama_base_url}: {exc}\n"
            f"        Make sure Ollama is running (`ollama serve`) and the\n"
            f"        model is pulled (`ollama pull {config.ollama_model}`).",
            file=sys.stderr,
        )
        return False
