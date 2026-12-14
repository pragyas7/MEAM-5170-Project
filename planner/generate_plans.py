#!/usr/bin/env python3
"""Chain-of-thought PDDL plan generation (baseline LLM, local QLoRA/MLX, and in-context feedback).

Examples:
  python planner/generate_plans.py --scenarios data/out/test_id.jsonl --out results/baseline.jsonl --limit 20
  python planner/generate_plans.py --scenarios data/out/test_id.jsonl --dry-run
  python planner/generate_plans.py --provider mlx --model mlx-community/Qwen2.5-3B-Instruct-4bit --adapter runs/mlx_sft_A
  python planner/generate_plans.py --provider hf --model Qwen/Qwen2.5-3B-Instruct --adapter runs/sft_3060_A

The model replies with <reasoning>...</reasoning><plan>...</plan>.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from env.pddl import SymEdge, SymObject, SymWaypoint, SymbolicProblem

ROOT = Path(__file__).resolve().parents[1]
DOMAIN_PATH = ROOT / "domain.pddl"
DOMAIN_TEXT = DOMAIN_PATH.read_text()

DOMAIN_NOTES = """Domain notes:
- The world is a graph of waypoints placed at room centres (rK_c), on both sides of doorways (dK_a, dK_b) and at their centre (dK_m), at alcove mouths (aK_m) and inside alcoves (aK), at floor spots (sK) and at drop zones (zK). A robot and an object at the same waypoint are in contact range.
- Headings are north, east, south, west. The gripper points in the robot's facing direction.
- drive-forward follows an edge in the facing direction. drive-backward follows the edge in the opposite direction and keeps the heading. Held objects move with the robot.
- turn rotates in place and is impossible at no-turn waypoints (listed in the problem).
- push moves an object ahead of the robot (arm extended-low, hand closed, object not held). A pull is: grasp, then drive-backward.
- open-hand also releases whatever is held. The object stays at the robot's waypoint.
"""

OUTPUT_FORMAT_COT = """Output format (exactly):
<reasoning>
numbered steps: goal, initial state, strategy, then the state after each action, then a final check of every precondition and the goal
</reasoning>
<plan>
(action-name arg1 arg2 ...)
one action per line, lowercase, no numbering, no comments
</plan>
"""

OUTPUT_FORMAT_PLAN_ONLY = """Output format (exactly):
<plan>
(action-name arg1 arg2 ...)
one action per line, lowercase, no numbering, no comments, no other text
</plan>
"""

SYSTEM_PROMPT = (
    "You are a symbolic task planner for a wheeled robot with a simple gripper arm.\n"
    "You write plans in PDDL for the domain below. Think step by step, tracking the state after every action, then output the final plan.\n\n"
    + DOMAIN_NOTES
    + "{physics}\n"
    + OUTPUT_FORMAT_COT
)

PHYSICS_HINT = (
    "- The plan will be executed by a real physical robot with limits on force, speed, "
    "turning, stability and corridor width. These limits are not given to you.\n"
)

# ---- few-shot examples (built with the same classes as real problems) ----
_WPS = [
    SymWaypoint(name="r0_c", desc="centre of room r0"),
    SymWaypoint(name="d0_a", desc="approach to doorway d0, inside room r0"),
    SymWaypoint(name="d0_m", desc="centre of doorway d0 (between r0 and r1)"),
    SymWaypoint(name="d0_b", desc="approach to doorway d0, inside room r1"),
    SymWaypoint(name="r1_c", desc="centre of room r1"),
    SymWaypoint(name="a0_m", desc="mouth of alcove a0 in room r1"),
    SymWaypoint(name="a0", desc="inside alcove a0 (room r1)"),
]
_EDGES = [
    SymEdge(a="r0_c", b="d0_a", heading="east"),
    SymEdge(a="d0_a", b="d0_m", heading="east"),
    SymEdge(a="d0_m", b="d0_b", heading="east"),
    SymEdge(a="d0_b", b="r1_c", heading="east"),
    SymEdge(a="r1_c", b="a0_m", heading="north"),
    SymEdge(a="a0_m", b="a0", heading="north"),
]
_COMMON = dict(waypoints=_WPS, edges=_EDGES, no_turn=["d0_m", "a0"])
FEWSHOT = [
    (
        SymbolicProblem(
            id="ex-pull",
            **_COMMON,
            objects=[SymObject(name="box0", loc="a0", labels=["heavy"])],
            robot_loc="r1_c",
            heading="east",
            goal=[["obj-at", "box0", "r1_c"]],
        ),
        """<reasoning>
1. Goal: box0 at r1_c. Initial: robot-at r1_c, facing east, arm stowed, hand-open, box0 at a0.
2. a0 is a no-turn waypoint, so the robot must enter facing north and leave by driving backward. It must face north first, and r1_c allows turning.
3. turn r1_c east north: robot-at r1_c, facing east, r1_c is not no-turn. State: facing north.
4. drive-forward r1_c a0_m north: facing north, edge r1_c a0_m north. State: robot-at a0_m.
5. drive-forward a0_m a0 north: edge a0_m a0 north. State: robot-at a0.
6. move-arm stowed extended-low: arm-at stowed holds. State: arm extended-low.
7. grasp box0 a0: robot-at a0, box0 at a0, hand-open, arm extended-low. State: holding box0, hand-closed.
8. drive-backward a0 a0_m north south: facing north, opposite north south, edge a0 a0_m south. State: robot and box0 at a0_m.
9. drive-backward a0_m r1_c north south: edge a0_m r1_c south. State: robot and box0 at r1_c.
10. open-hand: hand-closed holds. State: box0 released at r1_c.
11. Check: obj-at box0 r1_c holds.
</reasoning>
<plan>
(turn r1_c east north)
(drive-forward r1_c a0_m north)
(drive-forward a0_m a0 north)
(move-arm stowed extended-low)
(grasp box0 a0)
(drive-backward a0 a0_m north south)
(drive-backward a0_m r1_c north south)
(open-hand)
</plan>""",
    ),
    (
        SymbolicProblem(
            id="ex-push",
            **_COMMON,
            objects=[SymObject(name="box1", loc="r0_c", labels=["light"])],
            robot_loc="r0_c",
            heading="east",
            goal=[["obj-at", "box1", "r1_c"]],
        ),
        """<reasoning>
1. Goal: box1 at r1_c. Initial: robot-at r0_c, facing east, arm stowed, hand-open, box1 at r0_c.
2. The goal is straight east along r0_c, d0_a, d0_m, d0_b, r1_c and the robot already faces east, so push box1 along that line.
3. move-arm stowed extended-low: State: arm extended-low.
4. close-hand: hand-open holds. State: hand-closed.
5. push box1 r0_c d0_a east: robot-at r0_c, box1 at r0_c, facing east, edge r0_c d0_a east, arm extended-low, hand-closed. State: robot and box1 at d0_a.
6. push box1 d0_a d0_m east, then push box1 d0_m d0_b east, then push box1 d0_b r1_c east: each edge exists in the facing direction. State: robot and box1 at r1_c.
7. Check: obj-at box1 r1_c holds.
</reasoning>
<plan>
(move-arm stowed extended-low)
(close-hand)
(push box1 r0_c d0_a east)
(push box1 d0_a d0_m east)
(push box1 d0_m d0_b east)
(push box1 d0_b r1_c east)
</plan>""",
    ),
]


def _problem_block(description: str, pddl: str) -> str:
    return f"### Description\n{description}\n\n### Problem (PDDL)\n```pddl\n{pddl}\n```"


def build_messages(
    sc: dict,
    history: list[dict] | None = None,
    fewshot: bool = True,
    physics_hint: bool = False,
    include_domain: bool = True,
) -> tuple[str, list[dict]]:
    """Return `(system, messages)`. `history = [{"response": raw_text, "feedback": text}, ...]`
    appends prior attempts + MuJoCo/PDDL rollout feedback for in-context refinement."""
    system = SYSTEM_PROMPT.format(physics=PHYSICS_HINT if physics_hint else "")
    parts: list[str] = []
    if include_domain:
        parts.append(f"## Domain (PDDL)\n```pddl\n{DOMAIN_TEXT}\n```")
    if fewshot:
        for ex_sc, ex_out in FEWSHOT:
            parts.append(
                f"## Worked example\n{_problem_block(ex_sc.render_description(), ex_sc.render_pddl())}\n\n{ex_out}"
            )
    parts.append(
        f"## Your task\n{_problem_block(sc['description'], sc['pddl_problem'])}\n\nWrite the <reasoning> and <plan> now."
    )
    msgs = [{"role": "user", "content": "\n\n".join(parts)}]
    for h in history or []:
        msgs.append({"role": "assistant", "content": h["response"]})
        msgs.append(
            {
                "role": "user",
                "content": f"Executing that plan failed.\n{h['feedback']}\n\nRevise your reasoning and output a corrected <plan>.",
            }
        )
    return system, msgs


# ------------------------------------------------------------ parsing
def _signatures() -> dict[str, int]:
    sig: dict[str, int] = {}
    for m in re.finditer(r"\(:action\s+([\w-]+)\s+:parameters\s+\((.*?)\)\s+:precondition", DOMAIN_TEXT, re.S):
        sig[m.group(1)] = len(re.findall(r"\?[\w-]+", m.group(2)))
    return sig


SIGNATURES = _signatures()
_ACTION = re.compile(r"^\(\s*([a-z0-9_-]+)((?:\s+[a-z0-9_-]+)*)\s*\)$")


def parse_response(text: str) -> dict:
    reasoning = re.findall(r"<reasoning>(.*?)</reasoning>", text, re.S | re.I)
    blocks = re.findall(r"<plan>((?:(?!</?plan>).)*)</plan>", text, re.S | re.I)
    if not blocks:
        low = text.lower()
        idx = low.rfind("<plan>")
        if idx != -1:
            tail = text[idx + len("<plan>") :]
            end_idx = tail.lower().find("</plan>")
            blocks = [tail[:end_idx] if end_idx != -1 else tail]
    plan: list[list[str]] = []
    errors: list[str] = []
    if not blocks:
        return {
            "reasoning": reasoning[-1].strip() if reasoning else "",
            "plan": [],
            "parse_errors": ["no <plan> block"],
        }
    for raw in blocks[-1].splitlines():
        if raw.strip().startswith("```"):
            continue
        line = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", raw.split(";")[0]).strip().strip("`").lower()
        if not line or line in ("<plan>", "</plan>", "<reasoning>", "</reasoning>"):
            continue
        m = _ACTION.match(line)
        if not m:
            errors.append(f"unparseable line: {raw.strip()!r}")
            continue
        name, args = m.group(1), m.group(2).split()
        if name not in SIGNATURES:
            errors.append(f"unknown action: {name}")
        elif len(args) != SIGNATURES[name]:
            errors.append(f"{name} takes {SIGNATURES[name]} args, got {len(args)}")
        plan.append([name, *args])
    return {
        "reasoning": reasoning[-1].strip() if reasoning else "",
        "plan": plan,
        "parse_errors": errors,
    }


# ------------------------------------------------------------- clients
class LLMError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Network error calling {url}: {exc}") from exc


class AnthropicClient:
    """Anthropic Messages API client (uses SDK if installed, else zero-dep HTTPS)."""

    def __init__(self, model: str, max_tokens: int = 2048, temperature: float | None = 0.0):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.api_key = api_key
        self.model, self.max_tokens, self.temp = model, max_tokens, temperature
        self.c = None
        try:
            import anthropic

            self.c = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            self.c = None

    def complete(self, system: str, messages: list[dict], *, temperature: float | None = None) -> tuple[str, dict]:
        temp = self.temp if temperature is None else temperature
        if self.c is not None:
            kw = {} if temp is None else {"temperature": temp}
            r = self.c.messages.create(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, **kw)
            text = "".join(b.text for b in r.content if b.type == "text")
            return text, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}

        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if temp is not None:
            payload["temperature"] = temp
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        return text, {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}


class OpenAICompatClient:
    """OpenAI-compatible endpoint (OpenAI, OpenRouter, Gemini OpenAI-compat, vLLM, Ollama).

    Uses the `openai` SDK if installed, otherwise falls back to stdlib HTTPS so frontier
    APIs work out-of-the-box with zero extra installs.
    """

    def __init__(
        self,
        model: str,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        base_url: str | None = None,
        api_key: str | None = None,
    ):
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not base_url and not key:
            raise LLMError("OPENAI_API_KEY is not set")
        self.api_key = key or "none"
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.model, self.max_tokens, self.temp = model, max_tokens, temperature
        self.c = None
        try:
            from openai import OpenAI

            self.c = OpenAI(base_url=base_url, api_key=self.api_key)
        except ImportError:
            self.c = None

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        m = model.lower().split("/")[-1]
        return m.startswith(("o1", "o3", "o4", "gpt-5"))

    def complete(self, system: str, messages: list[dict], *, temperature: float | None = None) -> tuple[str, dict]:
        temp = self.temp if temperature is None else temperature
        full_msgs = [{"role": "system", "content": system}, *messages]
        reasoning = self._is_reasoning_model(self.model)

        if self.c is not None:
            kw: dict = {"model": self.model, "messages": full_msgs}
            if reasoning:
                kw["max_completion_tokens"] = self.max_tokens
            else:
                kw["max_tokens"] = self.max_tokens
                kw["temperature"] = float(temp or 0.0)
            r = self.c.chat.completions.create(**kw)
            u = r.usage
            usage = {"input_tokens": u.prompt_tokens if u else 0, "output_tokens": u.completion_tokens if u else 0}
            return r.choices[0].message.content or "", usage

        payload: dict = {"model": self.model, "messages": full_msgs}
        if reasoning:
            payload["max_completion_tokens"] = self.max_tokens
        else:
            payload["max_tokens"] = self.max_tokens
            payload["temperature"] = float(temp or 0.0)
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.api_key}"},
        )
        u = data.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        choices = data.get("choices") or []
        content = (choices[0].get("message") or {}).get("content", "") if choices else ""
        return content or "", usage


class GeminiClient:
    """Google Gemini API client via Gemini OpenAI-compatible endpoint with free-tier pacing & retries."""

    def __init__(self, model: str = "gemini-3.5-flash-lite", max_tokens: int = 2048, temperature: float = 0.0):
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise LLMError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")
        self.min_interval = float(os.environ.get("GEMINI_MIN_INTERVAL", "4.0"))
        self._last_call = 0.0
        self._inner = OpenAICompatClient(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=api_key,
        )

    def complete(self, system: str, messages: list[dict], *, temperature: float | None = None) -> tuple[str, dict]:
        def _call() -> tuple[str, dict]:
            if self.min_interval > 0 and self._last_call > 0:
                wait = self.min_interval - (time.monotonic() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
            self._last_call = time.monotonic()
            return self._inner.complete(system, messages, temperature=temperature)

        return with_retries(_call)


class HuggingFaceClient:
    """Local CUDA 4-bit QLoRA / bf16 transformers client (auto-adapts to RTX 3060 12 GB through A100)."""

    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.0,
        load_in_4bit: bool | str = "auto",
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMError(f"CUDA/HF inference requires .[cuda] extras ({exc})") from exc
        if not torch.cuda.is_available() and not os.environ.get("TGL_ALLOW_CPU_HF"):
            raise LLMError("CUDA GPU required for HuggingFaceClient (set TGL_ALLOW_CPU_HF=1 to force CPU)")

        self.model_name = model
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temp = temperature
        tok_src = adapter_path if (adapter_path and (Path(adapter_path) / "tokenizer_config.json").exists()) else model
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        use_4bit = load_in_4bit
        if isinstance(load_in_4bit, str) and load_in_4bit.lower() == "auto":
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                use_4bit = vram_gb < 20.0
            else:
                use_4bit = False

        kwargs: dict = {"device_map": "auto" if torch.cuda.is_available() else None}
        if use_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if torch.cuda.is_available() else torch.float32)

        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def complete(self, system: str, messages: list[dict], *, temperature: float | None = None) -> tuple[str, dict]:
        import torch

        temp = self.temp if temperature is None else temperature
        full = [{"role": "system", "content": system}, *messages]
        text = self.tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
        dev = next(self.model.parameters()).device
        inputs = self.tokenizer(text, return_tensors="pt").to(dev)
        in_tok = int(inputs["input_ids"].shape[-1])
        do_sample = temp > 1e-6
        gen_kw: dict = {
            "max_new_tokens": self.max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kw["temperature"] = max(float(temp), 1e-3)
        else:
            # Clear Qwen2.5 default sampling fields in generation_config to avoid greedy warnings/errors
            gen_kw["temperature"] = None
            gen_kw["top_p"] = None
            gen_kw["top_k"] = None
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kw)
        new_ids = out[0][in_tok:]
        decoded = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return decoded, {"input_tokens": in_tok, "output_tokens": int(len(new_ids))}


class MLXClient:
    """Local Apple Silicon (Metal) causal LM via mlx-lm, with optional LoRA adapter."""

    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise LLMError(f"MLXClient requires mlx-lm ({exc})") from exc
        self.model_name = model
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temp = temperature
        self.model, self.tokenizer = load(model, adapter_path=adapter_path)

    def complete(self, system: str, messages: list[dict], *, temperature: float | None = None) -> tuple[str, dict]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        temp = self.temp if temperature is None else temperature
        full = [{"role": "system", "content": system}, *messages]
        text = self.tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
        sampler = make_sampler(temp=max(0.0, float(temp)))
        out = generate(
            self.model,
            self.tokenizer,
            prompt=text,
            max_tokens=self.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        return out, {"input_tokens": len(text) // 4, "output_tokens": len(out) // 4}


def build_client(
    provider: str = "auto",
    *,
    model: str | None = None,
    adapter: str | None = None,
    base_url: str | None = None,
    max_tokens: int = 1200,
    temperature: float = 0.0,
):
    choice = provider
    if choice == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            choice = "anthropic"
        elif os.environ.get("OPENAI_API_KEY") or base_url:
            choice = "openai"
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            choice = "gemini"
        elif os.environ.get("OPENROUTER_API_KEY"):
            choice = "openrouter"
        elif model and "mlx-community" in model:
            choice = "mlx"
        elif model:
            choice = "hf"
        else:
            raise LLMError(
                "No LLM configured. Export ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY "
                "or specify provider=mlx|hf with a model name."
            )

    if choice == "anthropic":
        return AnthropicClient(model or os.environ.get("LLM_MODEL", "claude-sonnet-4-20250514"), max_tokens, temperature)
    if choice == "openai":
        return OpenAICompatClient(model or os.environ.get("OPENAI_MODEL", "gpt-4o"), max_tokens, temperature, base_url)
    if choice == "gemini":
        return GeminiClient(model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"), max_tokens, temperature)
    if choice == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        return OpenAICompatClient(
            model or os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4"),
            max_tokens,
            temperature,
            base_url=base_url or "https://openrouter.ai/api/v1",
            api_key=key,
        )
    if choice == "hf":
        if not model:
            raise LLMError("HuggingFaceClient requires a model name")
        return HuggingFaceClient(model, adapter_path=adapter, max_tokens=max_tokens, temperature=temperature)
    if choice == "mlx":
        if not model:
            raise LLMError("MLXClient requires a model name")
        return MLXClient(model, adapter_path=adapter, max_tokens=max_tokens, temperature=temperature)
    raise LLMError(f"Unknown provider {provider!r}")


def with_retries(fn, tries: int = 5):
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if any(code in msg for code in ("HTTP 400", "HTTP 401", "HTTP 403", "HTTP 404")):
                raise
            if k == tries - 1:
                raise
            delay = min(60.0, 4.0 * (2**k)) if ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate" in msg.lower()) else (2**k)
            time.sleep(delay)


def generate_plan(
    client,
    sc: dict,
    history: list[dict] | None = None,
    fewshot: bool = True,
    physics_hint: bool = False,
    include_domain: bool = True,
) -> dict:
    system, msgs = build_messages(
        sc,
        history=history,
        fewshot=fewshot,
        physics_hint=physics_hint,
        include_domain=include_domain,
    )
    text, usage = with_retries(lambda: client.complete(system, msgs))
    return {"raw": text, "usage": usage, **parse_response(text)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="data/out/test_id.jsonl")
    ap.add_argument("--out", default="results/baseline.jsonl")
    ap.add_argument("--provider", choices=["auto", "anthropic", "openai", "gemini", "openrouter", "hf", "mlx"], default="mlx")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--families", default=None)
    ap.add_argument("--no-fewshot", action="store_true")
    ap.add_argument("--physics-hint", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scs = [json.loads(line) for line in open(args.scenarios) if line.strip()]
    if args.families:
        keep = set(args.families.split(","))
        scs = [s for s in scs if s["family"] in keep]
    scs = scs[: args.limit]

    if args.dry_run:
        system, msgs = build_messages(scs[0], fewshot=not args.no_fewshot, physics_hint=args.physics_hint)
        print("=== SYSTEM ===\n" + system + "\n=== USER ===\n" + msgs[0]["content"])
        return

    client = build_client(
        args.provider,
        model=args.model,
        adapter=args.adapter,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["sample"]) for r in map(json.loads, open(out))}
    with open(out, "a") as f:
        for sc in scs:
            for k in range(args.samples):
                if (sc["id"], k) in done:
                    continue
                res = generate_plan(client, sc, fewshot=not args.no_fewshot, physics_hint=args.physics_hint)
                rec = {
                    "id": sc["id"],
                    "family": sc["family"],
                    "sample": k,
                    "round": 0,
                    "model": args.model,
                    "timestamp": time.time(),
                    **res,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{sc['id']} s{k}: {len(res['plan'])} steps, {len(res['parse_errors'])} parse errors")


if __name__ == "__main__":
    main()
