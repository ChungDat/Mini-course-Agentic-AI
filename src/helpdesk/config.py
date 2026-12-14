"""Configuration and LLM client factory for TechGear VN Helpdesk."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the OpenAI-compatible local LLM endpoint."""

    base_url: str
    api_key: str
    model: str
    temperature: float = 0.0


def load_llm_config() -> LLMConfig:
    """Load LLM configuration from `.env` and environment variables."""
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "qwen-27b").strip()

    if not base_url:
        raise ValueError(
            "Thiếu LLM_BASE_URL. Vui lòng tạo file .env từ .env.example và điền LLM_BASE_URL."
        )
    if not api_key:
        raise ValueError(
            "Thiếu LLM_API_KEY. Vui lòng tạo file .env từ .env.example và điền LLM_API_KEY."
        )

    return LLMConfig(base_url=base_url, api_key=api_key, model=model)


def create_chat_model(config: LLMConfig | None = None) -> ChatOpenAI:
    """Create a ChatOpenAI instance pointing to the local Qwen 27B endpoint."""
    cfg = config or load_llm_config()
    return ChatOpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        temperature=cfg.temperature,
    )
