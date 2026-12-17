# Classifies ITSM ticket descriptions into structured triage output
# via the Groq Chat Completions API (OpenAI-compatible). Uses separate
# system and user roles to isolate untrusted ticket text from instructions,
# loads credentials from .env or environment variables, and validates output.

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"

# System prompt constrains the LLM to return only valid JSON
SYSTEM_RULES = """You are an ITSM ticket triage assistant.
Return ONLY valid JSON with the schema:
{
  "category": "Print|VTC|Network|Endpoint|Access|Other",
  "severity": "Low|Medium|High|Critical",
  "recommended_queue": "East|Central|West",
  "summary": "short one-sentence summary",
  "next_action": "short recommended next step"
}
No extra keys. No markdown. No commentary."""

# Allowed values for validated fields — free-text fields (summary, next_action) are unconstrained
ALLOWED_VALUES = {
    "category": {"Print", "VTC", "Network", "Endpoint", "Access", "Other"},
    "severity": {"Low", "Medium", "High", "Critical"},
    "recommended_queue": {"East", "Central", "West"},
}
REQUIRED_KEYS = {"category", "severity", "recommended_queue", "summary", "next_action"}


def load_env(env_path: Optional[Path] = None) -> None:
    """Load variables from .env without overriding non-empty environment values."""
    target_path = env_path if env_path is not None else ENV_PATH
    if not target_path.exists():
        return

    parsed: Dict[str, str] = {}
    try:
        from dotenv import dotenv_values
        raw_values = dotenv_values(target_path)
        parsed = {k: v for k, v in raw_values.items() if k and v is not None}
    except ImportError:
        with open(target_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                parsed[key.strip()] = value.strip().strip('"').strip("'")

    # Populate missing or blank env vars so editing .env works without restarting
    for key, value in parsed.items():
        if value and not os.environ.get(key, "").strip():
            os.environ[key] = value


def get_groq_api_key(api_key: Optional[str] = None) -> str:
    """Resolve the Groq API key from argument, environment, or .env file."""
    load_env()
    key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
    if not key or key == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is not configured. Add your key to .env or set the GROQ_API_KEY environment variable."
        )
    return key


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Slice out and parse the JSON object from LLM text output."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Model did not return JSON. Raw response:\n{text}")
    return json.loads(text[start:end + 1])


def classify_ticket(
    description: str,
    region_hint: str = "",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Classify a ticket description into structured ITSM triage fields via Groq."""
    key = get_groq_api_key(api_key)
    selected_model = (model or os.getenv("GROQ_MODEL", "") or DEFAULT_MODEL).strip()
    endpoint = os.getenv("GROQ_API_URL", GROQ_URL).strip() or GROQ_URL

    user_message = f"Ticket description:\n{description}\n\nRegion hint (may be blank): {region_hint}"

    # Separate system and user roles so user content can't override instructions
    payload = {
        "model": selected_model,
        "messages": [
            {"role": "system", "content": SYSTEM_RULES},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.0,  # deterministic output for reproducibility
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    response = None
    for attempt in range(max_retries + 1):
        response = requests.post(endpoint, json=payload, headers=headers, timeout=60)
        if response.status_code != 429 or attempt == max_retries:
            break
        retry_after = response.headers.get("Retry-After")
        wait_seconds = min(float(retry_after), 15.0) if retry_after and retry_after.replace(".", "", 1).isdigit() else float(2 ** (attempt + 1))
        time.sleep(wait_seconds)

    response.raise_for_status()

    choices = response.json().get("choices", [])
    if not choices:
        raise ValueError(f"Groq API returned no choices: {response.json()}")

    text = choices[0].get("message", {}).get("content", "").strip()
    data = _extract_json_object(text)

    # Validate required keys are present
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Missing keys {missing}. Parsed JSON:\n{data}")

    # Validate constrained fields contain allowed values
    for field, allowed in ALLOWED_VALUES.items():
        value = data.get(field)
        if value not in allowed:
            raise ValueError(f"Invalid {field}: '{value}'. Allowed: {allowed}")

    return data


if __name__ == "__main__":
    sample = "Print issue reported at Site_0042. User notes: printer is stuck in a reboot loop after toner replacement."
    out = classify_ticket(sample, region_hint="East")
    print(json.dumps(out, indent=2))
