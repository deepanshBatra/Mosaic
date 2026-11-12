"""
Minimal OpenRouter chat client shared by the experiment runners.

* pins ONE upstream provider (no silent fallback to a different host/quantisation)
* toggles reasoning ("thinking") on/off for models that support it
* returns real usage: prompt / completion / reasoning tokens and cost (USD)
* retries transient errors and empty completions; raises CallFailed instead of ever
  substituting a default label
* BudgetGuard stops a run when its own spend or the account's remaining credit crosses a limit
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
API = "https://openrouter.ai/api/v1"


def api_key() -> str:
    for name in ("OPENROUTER_API_KEY", "QWEN_8B_BASELINE"):
        k = os.getenv(name, "")
        if k.startswith("sk-or-"):
            return k
    raise RuntimeError("No OpenRouter key (sk-or-...) found in .env (OPENROUTER_API_KEY or QWEN_8B_BASELINE)")


def remaining_credit() -> float:
    r = requests.get(f"{API}/credits", headers={"Authorization": f"Bearer {api_key()}"}, timeout=30)
    r.raise_for_status()
    d = r.json()["data"]
    return float(d["total_credits"]) - float(d["total_usage"])


class CallFailed(Exception):
    pass


class BudgetExceeded(Exception):
    pass


@dataclass
class BudgetGuard:
    run_budget_usd: float
    reserve_usd: float = 0.75          # never let the account drop below this
    spent: float = 0.0
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _last_check: float = 0.0

    def start(self):
        left = remaining_credit()
        if left - self.reserve_usd < 0.05:
            raise BudgetExceeded(f"account has ${left:.2f} left, reserve is ${self.reserve_usd:.2f}")
        print(f"[budget] account ${left:.2f} left; this run may spend up to ${self.run_budget_usd:.2f}")

    def add(self, cost: float):
        with self._lock:
            self.spent += cost
            self.calls += 1
            if self.spent > self.run_budget_usd:
                raise BudgetExceeded(f"run spent ${self.spent:.3f} > budget ${self.run_budget_usd:.2f}")
            check = self.calls % 500 == 0
        if check:
            left = remaining_credit()
            if left < self.reserve_usd:
                raise BudgetExceeded(f"account down to ${left:.2f} (< reserve ${self.reserve_usd:.2f})")


@dataclass
class Result:
    text: str
    reasoning_text: str
    finish_reason: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost: float


@dataclass
class LLM:
    model: str
    provider: str                       # OpenRouter provider name, e.g. "Groq", "DeepInfra"
    max_tokens: int
    reasoning: bool | None = None       # None = don't send the parameter (model default)
    temperature: float = 0.0
    budget: BudgetGuard | None = None
    max_retries: int = 6
    timeout: int = 180

    def chat(self, messages: list[dict]) -> Result:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "usage": {"include": True},
                "provider": {"order": [self.provider], "allow_fallbacks": False}}
        if self.reasoning is not None:
            body["reasoning"] = {"enabled": bool(self.reasoning)}
        headers = {"Authorization": f"Bearer {api_key()}", "X-Title": "MOSAIC-ERC"}
        last = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(f"{API}/chat/completions", headers=headers, json=body, timeout=self.timeout)
                d = r.json()
                if "error" in d:
                    raise RuntimeError(f"API error {d['error'].get('code')}: {d['error'].get('message')}")
                ch = d["choices"][0]
                msg = ch.get("message") or {}
                text = (msg.get("content") or "").strip()
                u = d.get("usage") or {}
                cost = float(u.get("cost") or 0.0)
                if self.budget is not None:
                    self.budget.add(cost)      # count spend even when the completion is unusable
                if not text:
                    raise RuntimeError(f"empty completion (finish_reason={ch.get('finish_reason')})")
                return Result(text=text, reasoning_text=msg.get("reasoning") or "",
                              finish_reason=str(ch.get("finish_reason") or ""), provider=str(d.get("provider") or ""),
                              prompt_tokens=int(u.get("prompt_tokens") or 0),
                              completion_tokens=int(u.get("completion_tokens") or 0),
                              reasoning_tokens=int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                              cost=cost)
            except BudgetExceeded:
                raise
            except Exception as err:  # network, rate limit, provider error, empty output
                last = err
                time.sleep(min(2 ** attempt + 1, 30))
        raise CallFailed(f"{self.model}@{self.provider}: failed after {self.max_retries} attempts: {last}")
