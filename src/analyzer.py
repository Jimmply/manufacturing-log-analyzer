"""
LLM-powered failure analysis — multi-provider support.

Supports:
  - Google Gemini  (free tier — recommended to start)
  - Groq           (free tier — fast inference)
  - Ollama         (free — fully local, no API key)
  - Anthropic      (paid — Claude)
  - OpenAI         (paid — GPT)

Takes structured failure windows from the parser and uses an LLM to:
1. Classify the root cause and failure mode
2. Assess severity and urgency
3. Generate actionable maintenance recommendations
4. Identify cross-machine patterns
"""

import json
import os
import re
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass

FAILURE_MODES = {
    "THERMAL",
    "OPTICAL",
    "PNEUMATIC",
    "MECHANICAL",
    "MATERIAL",
    "ELECTRICAL",
    "UNKNOWN",
}
SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
PROVIDERS = ["gemini", "groq", "ollama", "anthropic", "openai"]


# ---------------------------------------------------------------------------
# Prompt templates (shared across all providers)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert manufacturing engineer specializing in laser cutting \
and welding equipment diagnostics. You analyze machine logs, sensor telemetry, and \
operator notes to identify failure modes, root causes, and recommend corrective actions.

You have deep knowledge of:
- Laser resonator and optical path systems
- CNC motion control and mechanical drive trains
- Assist gas delivery and pressure regulation
- Thermal management and coolant systems
- Material science and cutting parameter optimization

Always respond with structured JSON matching the requested schema. \
Be specific and actionable in your recommendations. Reference actual sensor \
values and operator observations in your reasoning."""

SINGLE_WINDOW_PROMPT = """Analyze the following failure window from machine {machine_id}.

**Failure Window:**
- Time range: {start} → {end} ({duration_minutes} min)
- Events: {event_count}
- Error codes: {error_codes}

**Log entries (chronological):**
{entries_json}

Respond with ONLY valid JSON in this exact schema:
{{
  "root_cause": "Brief description of the most likely root cause",
  "failure_mode": "One of: THERMAL | OPTICAL | PNEUMATIC | MECHANICAL | MATERIAL | ELECTRICAL | UNKNOWN",
  "confidence": 0.0 to 1.0,
  "severity_assessment": "One of: LOW | MEDIUM | HIGH | CRITICAL",
  "evidence": [
    "Specific observation from the logs supporting this diagnosis"
  ],
  "recommended_actions": [
    {{
      "action": "What to do",
      "priority": "IMMEDIATE | NEXT_SHIFT | SCHEDULED",
      "estimated_downtime_hours": 0.0
    }}
  ],
  "parts_at_risk": ["Component names that may need replacement"],
  "pattern_notes": "Any notable patterns in the sensor data or timing"
}}"""

BATCH_SUMMARY_PROMPT = """You have analyzed {num_windows} failure windows across the fleet. \
Here are the individual diagnoses:

{diagnoses_json}

Provide a fleet-level summary. Respond with ONLY valid JSON:
{{
  "executive_summary": "2-3 sentence overview of fleet health",
  "top_issues": [
    {{
      "issue": "Description",
      "affected_machines": ["machine IDs"],
      "frequency": "How often this occurs",
      "business_impact": "Production impact"
    }}
  ],
  "maintenance_priorities": [
    {{
      "action": "What to do",
      "machines": ["machine IDs"],
      "priority": "IMMEDIATE | THIS_WEEK | THIS_MONTH",
      "rationale": "Why this matters"
    }}
  ],
  "trend_alerts": [
    "Any emerging patterns that could become problems"
  ],
  "estimated_downtime_savings_hours": 0.0
}}"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class DiagnosisResult:
    """Result of analyzing a single failure window."""

    machine_id: str
    start: str
    end: str
    root_cause: str
    failure_mode: str
    confidence: float
    severity_assessment: str
    evidence: list[str]
    recommended_actions: list[dict]
    parts_at_risk: list[str]
    pattern_notes: str
    raw_response: dict
    failed: bool = False


@dataclass
class FleetSummary:
    """Result of fleet-level analysis."""

    executive_summary: str
    top_issues: list[dict]
    maintenance_priorities: list[dict]
    trend_alerts: list[str]
    estimated_downtime_savings_hours: float
    raw_response: dict
    failed: bool = False


# ---------------------------------------------------------------------------
# Provider backends
# ---------------------------------------------------------------------------


class LLMBackend(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def call(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        """Send a prompt and return the raw text response."""
        ...


def _import_sdk(provider: str, importer):
    """Import a provider SDK, turning ImportError into an actionable message."""
    try:
        return importer()
    except ImportError as e:
        raise ImportError(
            f"The SDK for '{provider}' is not installed. Install it with:\n"
            f"  {INSTALL_HINTS.get(provider, 'pip install -r requirements.txt')}"
        ) from e


class AnthropicBackend(LLMBackend):
    """Anthropic Claude API backend."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-5-5"):
        anthropic = _import_sdk("anthropic", lambda: __import__("anthropic"))
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def call(self, system_prompt: str, user_prompt: str, max_tokens: int = 4096) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(b.text for b in message.content if b.type == "text")


class OpenAICompatibleBackend(LLMBackend):
    """
    OpenAI-compatible backend.

    Also works with any OpenAI-compatible API:
      - Groq:     base_url="https://api.groq.com/openai/v1"
      - Ollama:   base_url="http://localhost:11434/v1"
      - Together: base_url="https://api.together.xyz/v1"

    Requests JSON mode (`response_format={"type": "json_object"}`). If a
    server rejects that parameter, it falls back to a plain request once and
    stops asking for JSON mode on later calls.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        provider: str = "openai",
    ):
        openai = _import_sdk(provider, lambda: __import__("openai"))
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**kwargs)
        self.model = model
        self.json_mode = True

    def call(self, system_prompt: str, user_prompt: str, max_tokens: int = 4096) -> str:
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        if self.json_mode:
            try:
                response = self.client.chat.completions.create(
                    response_format={"type": "json_object"}, **kwargs
                )
            except Exception as e:
                if _status_code(e) != 400:
                    raise
                self.json_mode = False
                response = self.client.chat.completions.create(**kwargs)
        else:
            response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


class GeminiBackend(LLMBackend):
    """Google Gemini API backend (free tier available, rate-limited)."""

    def __init__(self, api_key: str, model: str = "gemini-3.8-flash"):
        genai = _import_sdk("gemini", lambda: __import__("google.genai", fromlist=["genai"]))
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def call(self, system_prompt: str, user_prompt: str, max_tokens: int = 4096) -> str:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_tokens,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""


# ---------------------------------------------------------------------------
# Error handling helpers
# ---------------------------------------------------------------------------

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _status_code(exc: Exception) -> int | None:
    """Best-effort HTTP status from OpenAI / Anthropic / Gemini SDK errors."""
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _is_retryable(exc: Exception) -> bool:
    """Rate limits, timeouts, server errors and dropped connections are retryable."""
    status = _status_code(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    name = type(exc).__name__.lower()
    return any(word in name for word in ("timeout", "connection", "ratelimit", "unavailable"))


def extract_json(text: str) -> dict:
    """
    Pull a JSON object out of an LLM response.

    Handles bare JSON, ```json fenced blocks, and JSON surrounded by prose.
    Raises ValueError if no JSON object can be decoded.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty response")

    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1).strip())
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])

    error: Exception | None = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as e:
            error = e
            continue
        if isinstance(data, dict):
            return data
        error = ValueError(f"expected a JSON object, got {type(data).__name__}")
    raise ValueError(f"could not parse JSON from response ({error})")


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        if isinstance(value, str):
            match = re.search(r"-?\d+(?:\.\d+)?", value)
            if match:
                return float(match.group())
        return default
    return result if result == result else default  # NaN check


def _as_choice(value, allowed: set, default: str) -> str:
    text = str(value or "").strip().upper()
    return text if text in allowed else default


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1:8b",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
}

ENV_KEYS = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "ollama": None,
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

INSTALL_HINTS = {
    "gemini": "pip install google-genai",
    "groq": "pip install openai",
    "ollama": "pip install openai  # + install Ollama from https://ollama.com",
    "anthropic": "pip install anthropic",
    "openai": "pip install openai",
}

FREE_KEY_URLS = {
    "gemini": "https://aistudio.google.com/apikey",
    "groq": "https://console.groq.com/keys",
}


def create_backend(
    provider: str = "gemini",
    api_key: str | None = None,
    model: str | None = None,
) -> LLMBackend:
    """
    Create an LLM backend for the given provider.

    Args:
        provider: One of "gemini", "groq", "ollama", "anthropic", "openai"
        api_key: API key (auto-detected from env vars if not provided)
        model: Model name (uses sensible default per provider if not provided)

    Returns:
        An LLMBackend instance ready to use.
    """
    provider = (provider or "").lower().strip()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {', '.join(PROVIDERS)}")
    model = model or DEFAULT_MODELS[provider]

    # Resolve API key from env if not provided
    env_key = ENV_KEYS.get(provider)
    if env_key and not api_key:
        api_key = os.environ.get(env_key, "")

    if env_key and not api_key:
        free_url = FREE_KEY_URLS.get(provider, "")
        url_hint = f"\n  Get a free key: {free_url}" if free_url else ""
        raise ValueError(
            f"API key required for {provider}.\n"
            f"  Set {env_key} env var or pass --api-key.{url_hint}\n"
            f"  Install: {INSTALL_HINTS.get(provider, '')}"
        )

    key = api_key or ""  # non-empty here for every provider that needs one

    if provider == "gemini":
        return GeminiBackend(api_key=key, model=model)

    elif provider == "groq":
        return OpenAICompatibleBackend(
            api_key=key,
            model=model,
            base_url="https://api.groq.com/openai/v1",
            provider="groq",
        )

    elif provider == "ollama":
        return OpenAICompatibleBackend(
            api_key="ollama",  # Ollama doesn't check the key
            model=model,
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            provider="ollama",
        )

    elif provider == "anthropic":
        return AnthropicBackend(api_key=key, model=model)

    else:  # openai
        return OpenAICompatibleBackend(api_key=key, model=model)


# ---------------------------------------------------------------------------
# Analyzer (provider-agnostic)
# ---------------------------------------------------------------------------


class ManufacturingAnalyzer:
    """LLM-powered manufacturing log analyzer."""

    def __init__(
        self,
        provider: str = "gemini",
        api_key: str | None = None,
        model: str | None = None,
        backend: LLMBackend | None = None,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ):
        """
        Initialize the analyzer.

        Args:
            provider: LLM provider: "gemini" (free tier), "groq" (free tier),
                      "ollama" (free/local), "anthropic", or "openai"
            api_key: API key (auto-detected from env if not set)
            model: Model override (uses a sensible default per provider)
            backend: Pre-built backend (mainly for tests); skips create_backend
            max_retries: Retries for rate limits / transient API errors
            retry_base_delay: First retry delay in seconds (doubles each retry)
        """
        self.provider = provider
        self.backend = backend or create_backend(provider, api_key, model)
        self.model = getattr(self.backend, "model", model or DEFAULT_MODELS.get(provider, ""))
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

    def _call_llm(self, user_prompt: str, max_tokens: int = 4096) -> dict:
        """
        Send a prompt to the LLM and parse the JSON response.

        Never raises for API or parsing problems: returns {"error": ...}
        instead, so one bad window doesn't abort a whole batch.
        """
        attempt = 0
        while True:
            try:
                text = self.backend.call(SYSTEM_PROMPT, user_prompt, max_tokens)
                break
            except Exception as e:  # SDKs raise many different exception types
                if attempt < self.max_retries and _is_retryable(e):
                    time.sleep(self.retry_base_delay * (2**attempt))
                    attempt += 1
                    continue
                return {"error": f"LLM call failed ({type(e).__name__}): {e}"}

        try:
            return extract_json(text)
        except ValueError as e:
            return {"error": f"Failed to parse LLM response: {e}", "raw_text": text}

    def analyze_window(self, window: dict) -> DiagnosisResult:
        """Analyze a single failure window."""
        entries_json = json.dumps(window["entries"], indent=2, default=str)

        prompt = SINGLE_WINDOW_PROMPT.format(
            machine_id=window["machine_id"],
            start=window["start"],
            end=window["end"],
            duration_minutes=window["duration_minutes"],
            event_count=window["event_count"],
            error_codes=", ".join(str(c) for c in window["error_codes"]) or "none",
            entries_json=entries_json,
        )

        result = self._call_llm(prompt)

        if "error" in result:
            return DiagnosisResult(
                machine_id=window["machine_id"],
                start=window["start"],
                end=window["end"],
                root_cause=f"Analysis failed: {result['error']}",
                failure_mode="UNKNOWN",
                confidence=0.0,
                severity_assessment="UNKNOWN",
                evidence=[],
                recommended_actions=[],
                parts_at_risk=[],
                pattern_notes="",
                raw_response=result,
                failed=True,
            )

        actions = [
            a if isinstance(a, dict) else {"action": str(a)}
            for a in _as_list(result.get("recommended_actions"))
        ]
        return DiagnosisResult(
            machine_id=window["machine_id"],
            start=window["start"],
            end=window["end"],
            root_cause=str(result.get("root_cause") or "Unknown"),
            failure_mode=_as_choice(result.get("failure_mode"), FAILURE_MODES, "UNKNOWN"),
            confidence=min(max(_as_float(result.get("confidence")), 0.0), 1.0),
            severity_assessment=_as_choice(
                result.get("severity_assessment"), SEVERITIES, "UNKNOWN"
            ),
            evidence=[str(e) for e in _as_list(result.get("evidence"))],
            recommended_actions=actions,
            parts_at_risk=[str(p) for p in _as_list(result.get("parts_at_risk"))],
            pattern_notes=str(result.get("pattern_notes") or ""),
            raw_response=result,
        )

    def analyze_batch(
        self,
        windows: list[dict],
        progress_callback=None,
    ) -> list[DiagnosisResult]:
        """Analyze multiple failure windows. Failed windows are kept, marked failed=True."""
        results = []
        for i, window in enumerate(windows):
            if progress_callback:
                progress_callback(i, len(windows), window["machine_id"])
            results.append(self.analyze_window(window))
        return results

    def detect_recurring_patterns(
        self,
        diagnoses: list[DiagnosisResult],
        min_occurrences: int = 2,
    ) -> dict:
        """
        Identify machines and failure modes that appear more than once.
        Failed analyses are ignored.

        Returns a dict with:
          - by_machine:       {machine_id: [failure_modes]}
          - by_mode:          {failure_mode: count}
          - repeat_offenders: machines with >= min_occurrences failures
          - dominant_mode:    most common failure mode across the fleet
        """
        by_machine: dict[str, list[str]] = defaultdict(list)
        mode_counts: Counter = Counter()

        for d in diagnoses:
            if d.failed:
                continue
            by_machine[d.machine_id].append(d.failure_mode)
            mode_counts[d.failure_mode] += 1

        repeat_offenders = sorted(
            m for m, modes in by_machine.items() if len(modes) >= min_occurrences
        )
        dominant_mode = mode_counts.most_common(1)[0][0] if mode_counts else "UNKNOWN"

        return {
            "by_machine": dict(by_machine),
            "by_mode": dict(mode_counts),
            "repeat_offenders": repeat_offenders,
            "dominant_mode": dominant_mode,
        }

    def generate_fleet_summary(
        self,
        diagnoses: list[DiagnosisResult],
    ) -> FleetSummary:
        """Generate a fleet-level summary from individual diagnoses."""
        usable = [d for d in diagnoses if not d.failed]
        if not usable:
            return FleetSummary(
                executive_summary="Summary skipped: no failure window was analyzed successfully.",
                top_issues=[],
                maintenance_priorities=[],
                trend_alerts=[],
                estimated_downtime_savings_hours=0.0,
                raw_response={"error": "no successful diagnoses"},
                failed=True,
            )

        diagnoses_data = [
            {
                "machine_id": d.machine_id,
                "time_range": f"{d.start} → {d.end}",
                "root_cause": d.root_cause,
                "failure_mode": d.failure_mode,
                "severity": d.severity_assessment,
                "recommended_actions": d.recommended_actions,
            }
            for d in usable
        ]

        prompt = BATCH_SUMMARY_PROMPT.format(
            num_windows=len(usable),
            diagnoses_json=json.dumps(diagnoses_data, indent=2, default=str),
        )

        result = self._call_llm(prompt, max_tokens=6000)

        if "error" in result:
            return FleetSummary(
                executive_summary=f"Summary generation failed: {result['error']}",
                top_issues=[],
                maintenance_priorities=[],
                trend_alerts=[],
                estimated_downtime_savings_hours=0.0,
                raw_response=result,
                failed=True,
            )

        return FleetSummary(
            executive_summary=str(result.get("executive_summary") or ""),
            top_issues=[i for i in _as_list(result.get("top_issues")) if isinstance(i, dict)],
            maintenance_priorities=[
                m for m in _as_list(result.get("maintenance_priorities")) if isinstance(m, dict)
            ],
            trend_alerts=[str(a) for a in _as_list(result.get("trend_alerts"))],
            estimated_downtime_savings_hours=max(
                _as_float(result.get("estimated_downtime_savings_hours")), 0.0
            ),
            raw_response=result,
        )


# ---------------------------------------------------------------------------
# Evaluation against ground truth
# ---------------------------------------------------------------------------


def evaluate_diagnoses(
    prepared_windows: list[dict],
    diagnoses: list[DiagnosisResult],
) -> dict:
    """
    Score the LLM's failure-mode classification against ground-truth labels.

    `prepared_windows` must be the list passed to analyze_batch (same order).
    A diagnosis counts as correct when its failure_mode is one of the window's
    `ground_truth_categories`. Windows without labels and failed analyses are
    excluded from accuracy and reported separately.

    Returns: {"labeled", "scored", "correct", "accuracy", "failed", "confusion"}
    where confusion maps "TRUE -> PREDICTED" to a count.
    """
    labeled = scored = correct = failed = 0
    confusion: Counter = Counter()
    for window, diagnosis in zip(prepared_windows, diagnoses, strict=False):
        truth = [c for c in window.get("ground_truth_categories", []) if c]
        if not truth:
            continue
        labeled += 1
        if diagnosis.failed:
            failed += 1
            continue
        scored += 1
        hit = diagnosis.failure_mode in truth
        correct += hit
        actual = diagnosis.failure_mode if hit else truth[0]
        confusion[f"{actual} -> {diagnosis.failure_mode}"] += 1

    return {
        "labeled": labeled,
        "scored": scored,
        "correct": correct,
        "accuracy": (correct / scored) if scored else None,
        "failed": failed,
        "confusion": dict(confusion),
    }
