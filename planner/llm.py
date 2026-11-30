"""LLM backends.

`OpenAICompatible` talks to any chat-completions endpoint (OpenAI, Groq,
Together, vLLM) using the stdlib, so the baseline does not need the openai
package. `HuggingFaceBackend` loads a local transformers model when the
optional train dependencies are installed. Neither is required to run the
classical baseline.
"""

from __future__ import annotations

import json
import os
import urllib.request


from planner.prompt import SYSTEM_PROMPT


class LLMError(RuntimeError):
    pass


class OpenAICompatible:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ):
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        if not self.api_key:
            raise LLMError("OPENAI_API_KEY is not set")

    def complete(self, prompt: str, temperature: float = 0.0) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode())
        return payload["choices"][0]["message"]["content"]


class HuggingFaceBackend:
    """Local causal LM. Optional adapter_path is a LoRA checkpoint."""

    def __init__(self, model_name: str, adapter_path: str | None = None, max_new_tokens: int = 400):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMError(
                f"Hugging Face backend requires train extras ({exc}). Install with: pip install -e '.[train]'"
            ) from exc

        if not torch.cuda.is_available() and not os.environ.get("TGL_ALLOW_CPU_HF"):
            raise LLMError(
                "Hugging Face 7B inference requires CUDA (set TGL_ALLOW_CPU_HF=1 to force CPU)."
            )

        self.model_name = model_name
        self.adapter_path = adapter_path
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise LLMError(f"peft is required to load adapter {adapter_path} ({exc})") from exc

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def complete(self, prompt: str, temperature: float = 0.0) -> str:
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        do_sample = temperature > 1e-6
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=max(temperature, 1e-3) if do_sample else None,
            )
        new_tokens = out[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


class MLXBackend:
    """Local Apple Silicon (Metal) causal LM via mlx-lm, with optional LoRA adapter."""

    def __init__(self, model_name: str, adapter_path: str | None = None, max_new_tokens: int = 320):
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise LLMError(
                f"MLX backend requires mlx-lm ({exc}). Install on Apple Silicon with: uv pip install mlx-lm"
            ) from exc

        self.model_name = model_name
        self.adapter_path = adapter_path
        self.model, self.tokenizer = load(model_name, adapter_path=adapter_path)
        self.max_new_tokens = max_new_tokens

    def complete(self, prompt: str, temperature: float = 0.0) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        sampler = make_sampler(temp=max(0.0, float(temperature)))
        return generate(
            self.model,
            self.tokenizer,
            prompt=text,
            max_tokens=self.max_new_tokens,
            sampler=sampler,
            verbose=False,
        )


def build_client(backend: str = "auto", model: str | None = None, adapter: str | None = None):
    """Return a client, or raise LLMError if the requested backend is unavailable."""
    choice = backend
    if choice == "auto":
        if model or os.environ.get("TGL_HF_MODEL"):
            choice = "hf"
        elif os.environ.get("OPENAI_API_KEY"):
            choice = "openai"
        else:
            raise LLMError(
                "No LLM is configured. Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL, "
                "OPENAI_MODEL) or pass --model for a local Hugging Face / MLX checkpoint. "
                "The classical planners naive, repair, and oracle do not need a model."
            )
    if choice in ("openai", "api"):
        return OpenAICompatible(model=model)
    if choice in ("hf", "transformers"):
        name = model or os.environ.get("TGL_HF_MODEL")
        if not name:
            raise LLMError("Hugging Face backend requires a model name")
        return HuggingFaceBackend(name, adapter_path=adapter)
    if choice == "mlx":
        name = model or os.environ.get("TGL_MLX_MODEL")
        if not name:
            raise LLMError("MLX backend requires a model name")
        return MLXBackend(name, adapter_path=adapter)
    raise LLMError(f"unknown LLM backend {backend!r}")
