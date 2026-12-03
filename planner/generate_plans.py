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
from pathlib import Path

from env.pddl import SymEdge, SymObject, SymWaypoint, SymbolicProblem

ROOT = Path(__file__).resolve().parents[1]
DOMAIN_PATH = ROOT / "domain.pddl"
DOMAIN_TEXT = DOMAIN_PATH.read_text()

DOMAIN_NOTES = """Domain notes & exact PDDL action signatures:
- Waypoints: room centres (rK_c), doorway sides (dK_a, dK_b) and centre (dK_m), alcove mouths (aK_m) and interiors (aK), floor spots (sK), drop zones (zK). Robot and object at the same waypoint are in contact range.
- Headings: north, east, south, west. Arm configs: stowed, extended-low.
- Actions (exact argument counts):
  (turn loc cur_h new_h)                  ; 3 args — impossible at [no-turn] locs
  (drive-forward a b facing_h)            ; 3 args — follows directed edge facing_h->b; carried obj rides along
  (drive-backward a b facing_h opp_h)     ; 4 args — moves a->b in opp_h while keeping facing_h; carried obj rides along
  (move-arm from_cfg to_cfg)              ; 2 args — stowed <-> extended-low
  (close-hand) / (open-hand)              ; 0 args — open-hand releases any held object at robot's waypoint
  (grasp obj loc)                         ; 2 args — needs arm extended-low, hand open, both at loc
  (push obj a b facing_h)                 ; 4 args — needs arm extended-low, hand closed, not holding obj
- Pull = grasp, then drive-backward along opposite edges.
"""

OUTPUT_FORMAT_COT = """Output format (exactly):
<reasoning>
brief numbered steps: goal & initial state, strategy, grouped high-level path/manipulation legs (keep reasoning concise), and final goal check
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
    "You write plans in PDDL for the domain below. Think concisely in grouped path/manipulation phases, then output the exact PDDL plan.\n\n"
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
1. Goal: (obj-at box0 r1_c). Init: robot@r1_c facing=east arm=stowed hand=open [box0@a0].
2. Strategy: a0 is no-turn, so turn north at r1_c, enter a0, grasp box0, and drive-backward (4 args: from to facing opp=south) to r1_c before releasing.
3. turn r1_c (east->north) -> drive-forward r1_c->a0 (north x2) -> arm stowed->extended-low.
4. grasp box0@a0 -> drive-backward a0->r1_c (facing=north, opp=south x2) -> open-hand.
5. Check: preconditions and goal ((obj-at box0 r1_c)) hold.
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
1. Goal: (obj-at box1 r1_c). Init: robot@r0_c facing=east arm=stowed hand=open [box1@r0_c].
2. Strategy: already facing east toward r1_c; extend arm, close hand, and push box1 straight east.
3. arm stowed->extended-low -> close-hand -> push box1 r0_c->r1_c (east x4).
4. Check: preconditions and goal ((obj-at box1 r1_c)) hold.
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
    for h in (history or [])[-2:]:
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
    blocks = re.findall(r"<plan>(.*?)</plan>", text, re.S | re.I)
    plan: list[list[str]] = []
    errors: list[str] = []
    if not blocks:
        return {
            "reasoning": reasoning[-1].strip() if reasoning else "",
            "plan": [],
            "parse_errors": ["no <plan> block"],
        }
    for raw in blocks[-1].splitlines():
        line = re.sub(r"^\s*\d+[.)]\s*", "", raw.split(";")[0]).strip().strip("`").lower()
        if not line:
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


class AnthropicClient:
    def __init__(self, model: str, max_tokens: int = 2048, temperature: float | None = 0.0):
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError("pip install anthropic required for AnthropicClient") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.c, self.model, self.max_tokens, self.temp = anthropic.Anthropic(), model, max_tokens, temperature

    def complete(self, system: str, messages: list[dict]) -> tuple[str, dict]:
        kw = {} if self.temp is None else {"temperature": self.temp}
        r = self.c.messages.create(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, **kw)
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}


class OpenAICompatClient:
    """OpenAI-compatible endpoint (OpenAI, vLLM serving a fine-tuned LoRA, Ollama, etc.)."""

    def __init__(self, model: str, max_tokens: int = 2048, temperature: float = 0.0, base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("pip install openai required for OpenAICompatClient") from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not base_url and not api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        self.c = OpenAI(base_url=base_url, api_key=api_key or "none")
        self.model, self.max_tokens, self.temp = model, max_tokens, temperature

    def complete(self, system: str, messages: list[dict]) -> tuple[str, dict]:
        r = self.c.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temp or 0.0,
            messages=[{"role": "system", "content": system}, *messages],
        )
        u = r.usage
        usage = {"input_tokens": u.prompt_tokens if u else 0, "output_tokens": u.completion_tokens if u else 0}
        return r.choices[0].message.content or "", usage


class HuggingFaceClient:
    """Local CUDA 4-bit QLoRA / bf16 transformers client (fits RTX 3060 12 GB)."""

    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        load_in_4bit: bool = True,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
        except ImportError as exc:
            raise LLMError(f"CUDA/HF inference requires .[cuda] extras ({exc})") from exc
        if not torch.cuda.is_available() and not os.environ.get("TGL_ALLOW_CPU_HF"):
            raise LLMError("CUDA GPU required for HuggingFaceClient (set TGL_ALLOW_CPU_HF=1 to force CPU)")

        self.model_name = model
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self.temp = temperature
        self._StoppingCriteria = StoppingCriteria
        self._StoppingCriteriaList = StoppingCriteriaList
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path or model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        kwargs: dict = {"device_map": "auto" if torch.cuda.is_available() else None}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def complete(self, system: str, messages: list[dict]) -> tuple[str, dict]:
        import torch

        full = [{"role": "system", "content": system}, *messages]
        text = self.tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        in_tok = int(inputs["input_ids"].shape[-1])
        do_sample = self.temp > 1e-6

        tok = self.tokenizer

        class _StopAfterPlan(self._StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                gen_ids = input_ids[0, in_tok:]
                if gen_ids.numel() < 4:
                    return False
                return "</plan>" in tok.decode(gen_ids[-8:], skip_special_tokens=True)

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=do_sample,
                temperature=max(self.temp, 1e-3) if do_sample else None,
                stopping_criteria=self._StoppingCriteriaList([_StopAfterPlan()]),
            )
        new_ids = out[0][in_tok:]
        decoded = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return decoded, {"input_tokens": in_tok, "output_tokens": int(len(new_ids))}

    def complete_batch(
        self,
        system: str,
        messages_list: list[list[dict]],
        *,
        batch_size: int = 4,
    ) -> list[tuple[str, dict]]:
        """Batched inference with left-padding, </plan> early stop, and OOM-safe auto-backoff."""
        import torch

        if not messages_list:
            return []
        if len(messages_list) == 1 or batch_size <= 1:
            return [self.complete(system, m) for m in messages_list]

        results: list[tuple[str, dict]] = []
        tok = self.tokenizer
        eos_id = tok.eos_token_id
        do_sample = self.temp > 1e-6

        i = 0
        cur_bs = max(1, batch_size)
        while i < len(messages_list):
            chunk = messages_list[i : i + cur_bs]
            if len(chunk) == 1:
                results.append(self.complete(system, chunk[0]))
                i += 1
                continue
            texts = [
                tok.apply_chat_template([{"role": "system", "content": system}, *m], tokenize=False, add_generation_prompt=True)
                for m in chunk
            ]
            try:
                inputs = tok(texts, return_tensors="pt", padding=True).to(self.model.device)
                prompt_len = int(inputs["input_ids"].shape[-1])
                attn = inputs["attention_mask"]

                class _StopBatchAfterPlan(self._StoppingCriteria):
                    def __init__(self, n_seqs: int):
                        self.done = [False] * n_seqs

                    def __call__(self, input_ids, scores, **kwargs) -> bool:
                        for b in range(len(self.done)):
                            if self.done[b]:
                                continue
                            gen = input_ids[b, prompt_len:]
                            if gen.numel() == 0:
                                continue
                            if eos_id is not None and int(gen[-1]) == eos_id:
                                self.done[b] = True
                            elif gen.numel() >= 4 and "</plan>" in tok.decode(gen[-8:], skip_special_tokens=True):
                                self.done[b] = True
                        return all(self.done)

                with torch.inference_mode():
                    out = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_tokens,
                        do_sample=do_sample,
                        temperature=max(self.temp, 1e-3) if do_sample else None,
                        pad_token_id=tok.pad_token_id,
                        stopping_criteria=self._StoppingCriteriaList([_StopBatchAfterPlan(len(chunk))]),
                    )
                for b in range(len(chunk)):
                    in_tok = int(attn[b].sum().item())
                    new_ids = out[b, prompt_len:]
                    decoded = tok.decode(new_ids, skip_special_tokens=True)
                    end_idx = decoded.find("</plan>")
                    if end_idx != -1:
                        decoded = decoded[: end_idx + len("</plan>")]
                    results.append((decoded, {"input_tokens": in_tok, "output_tokens": int(len(new_ids))}))
                i += len(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
        return results


class MLXClient:
    """Local Apple Silicon (Metal) causal LM via mlx-lm, with optional LoRA adapter."""

    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        max_tokens: int = 2048,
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

    def complete(self, system: str, messages: list[dict]) -> tuple[str, dict]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        full = [{"role": "system", "content": system}, *messages]
        text = self.tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=True)
        sampler = make_sampler(temp=max(0.0, float(self.temp)))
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
    max_tokens: int = 2048,
    temperature: float = 0.0,
):
    choice = provider
    if choice == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            choice = "anthropic"
        elif os.environ.get("OPENAI_API_KEY") or base_url:
            choice = "openai"
        elif model and "mlx-community" in model:
            choice = "mlx"
        elif model:
            choice = "hf"
        else:
            raise LLMError("No LLM configured. Specify provider=mlx|hf|anthropic|openai or export API key.")

    if choice == "anthropic":
        return AnthropicClient(model or os.environ.get("LLM_MODEL", "claude-sonnet-4-20250514"), max_tokens, temperature)
    if choice == "openai":
        return OpenAICompatClient(model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), max_tokens, temperature, base_url)
    if choice == "hf":
        if not model:
            raise LLMError("HuggingFaceClient requires a model name")
        return HuggingFaceClient(model, adapter_path=adapter, max_tokens=max_tokens, temperature=temperature)
    if choice == "mlx":
        if not model:
            raise LLMError("MLXClient requires a model name")
        return MLXClient(model, adapter_path=adapter, max_tokens=max_tokens, temperature=temperature)
    raise LLMError(f"Unknown provider {provider!r}")


def with_retries(fn, tries: int = 4):
    for k in range(tries):
        try:
            return fn()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2**k)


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
    ap.add_argument("--provider", choices=["anthropic", "openai", "hf", "mlx"], default="mlx")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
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
    pending: list[tuple[dict, int]] = [
        (sc, k) for sc in scs for k in range(args.samples) if (sc["id"], k) not in done
    ]
    with open(out, "a") as f:
        if pending and hasattr(client, "complete_batch") and args.batch_size > 1:
            bs = args.batch_size
            for start in range(0, len(pending), bs):
                chunk = pending[start : start + bs]
                sys_p = ""
                msgs_list = []
                for sc, _ in chunk:
                    s, m = build_messages(sc, fewshot=not args.no_fewshot, physics_hint=args.physics_hint)
                    sys_p = s
                    msgs_list.append(m)
                outs = client.complete_batch(sys_p, msgs_list, batch_size=bs)
                for (sc, k), (text, usage) in zip(chunk, outs):
                    res = {"raw": text, "usage": usage, **parse_response(text)}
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
        else:
            for sc, k in pending:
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
