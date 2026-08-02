"""Hugging Face Transformers generation backend.

Loads one of the two open-source, ungated chat models configured in
`config.LLM_MODELS`, auto-selecting CUDA if available and falling back to
CPU otherwise. Each model is loaded at most once per process via
`get_llm_backend`; `unload_llm_backend` frees it again, which matters when
comparing both models back-to-back on a 4GB GPU that can't hold both at once.
"""
from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .. import config
from .base import LLMBackend


def _resolve_device() -> str:
    if config.RAG_DEVICE_OVERRIDE:
        return config.RAG_DEVICE_OVERRIDE
    return "cuda" if torch.cuda.is_available() else "cpu"


class HFBackend(LLMBackend):
    def __init__(self, model_key: str):
        if model_key not in config.LLM_MODELS:
            raise ValueError(
                f"Unknown model key '{model_key}'. Available: {list(config.LLM_MODELS)}"
            )
        self.model_key = model_key
        self.model_name = config.LLM_MODELS[model_key]
        self.device = _resolve_device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        token = config.HUGGINGFACE_TOKEN
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, dtype=dtype, token=token
        ).to(self.device)
        self.model.eval()
        # Some checkpoints ship a baked-in max_length that otherwise warns
        # on every call once we also pass max_new_tokens.
        self.model.generation_config.max_length = None

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = config.MAX_NEW_TOKENS,
        temperature: float = config.GENERATION_TEMPERATURE,
    ) -> str:
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


_loaded_backends: dict[str, HFBackend] = {}


def get_llm_backend(model_key: str) -> HFBackend:
    if model_key not in _loaded_backends:
        _loaded_backends[model_key] = HFBackend(model_key)
    return _loaded_backends[model_key]


def unload_llm_backend(model_key: str) -> None:
    backend = _loaded_backends.pop(model_key, None)
    if backend is None:
        return
    del backend.model
    del backend.tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
