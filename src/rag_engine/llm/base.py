"""Abstract interface every generation backend must implement.

Keeping this interface tiny (one method) is what lets `pipeline.py` and the
evaluation scripts swap between the two compared models -- or a future
proprietary backend -- without touching any other module.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .. import config


class LLMBackend(ABC):
    model_key: str

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = config.MAX_NEW_TOKENS,
        temperature: float = config.GENERATION_TEMPERATURE,
    ) -> str:
        """`messages` follows the standard chat format:
        [{"role": "system"|"user"|"assistant", "content": str}, ...]
        """
        raise NotImplementedError
