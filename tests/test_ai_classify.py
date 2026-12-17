"""
Unit tests for src/ai_classify.py

Tests cover:
- Loading variables from .env without overriding non-empty host env vars
- Missing or placeholder GROQ_API_KEY validation
- Groq Chat Completions request payload, headers, and response parsing
- Defensive JSON extraction and schema/ALLOWED_VALUES enforcement
- Retry behavior on HTTP 429 rate limits
"""

import json

import pytest

import ai_classify


class _DummyResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestEnvLoading:
    def test_load_env_populates_blank_and_missing_vars(self, tmp_path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text("GROQ_API_KEY=gsk_test_123\nGROQ_MODEL=llama-3.1-8b-instant\n", encoding="utf-8")

        monkeypatch.setenv("GROQ_API_KEY", "")
        monkeypatch.delenv("GROQ_MODEL", raising=False)

        ai_classify.load_env(env_file)

        assert ai_classify.os.environ["GROQ_API_KEY"] == "gsk_test_123"
        assert ai_classify.os.environ["GROQ_MODEL"] == "llama-3.1-8b-instant"

    def test_load_env_preserves_existing_nonempty_env(self, tmp_path, monkeypatch):
        env_file = tmp_path / ".env"
        env_file.write_text("GROQ_API_KEY=from_file\n", encoding="utf-8")

        monkeypatch.setenv("GROQ_API_KEY", "from_host_env")

        ai_classify.load_env(env_file)

        assert ai_classify.os.environ["GROQ_API_KEY"] == "from_host_env"

    def test_get_groq_api_key_rejects_missing_or_placeholder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ai_classify, "ENV_PATH", tmp_path / ".env")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            ai_classify.get_groq_api_key()

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            ai_classify.get_groq_api_key("your_groq_api_key_here")


class TestClassifyTicket:
    def test_sends_groq_payload_and_validates_response(self, monkeypatch):
        captured = {}
        valid_json = {
            "category": "Print",
            "severity": "Medium",
            "recommended_queue": "East",
            "summary": "Printer stuck in reboot loop.",
            "next_action": "Power cycle and inspect toner seating.",
        }

        def fake_post(url, json=None, headers=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            captured["timeout"] = timeout
            return _DummyResponse(
                200,
                {"choices": [{"message": {"content": json_lib.dumps(valid_json)}}]},
            )

        json_lib = json
        monkeypatch.setattr(ai_classify.requests, "post", fake_post)
        monkeypatch.setenv("GROQ_API_KEY", "gsk_live_test")

        result = ai_classify.classify_ticket("Printer reboot loop", region_hint="East")

        assert result == valid_json
        assert captured["url"] == ai_classify.GROQ_URL
        assert captured["headers"]["Authorization"] == "Bearer gsk_live_test"
        assert captured["json"]["model"] == ai_classify.DEFAULT_MODEL
        assert captured["json"]["temperature"] == 0.0
        assert captured["json"]["messages"][0]["role"] == "system"
        assert captured["json"]["messages"][1]["role"] == "user"

    def test_extracts_wrapped_json(self, monkeypatch):
        wrapped = (
            "Here is the classification:\n```json\n"
            + json.dumps({
                "category": "Network",
                "severity": "High",
                "recommended_queue": "Central",
                "summary": "Switch outage at site.",
                "next_action": "Check uplink port status.",
            })
            + "\n```"
        )

        monkeypatch.setattr(
            ai_classify.requests,
            "post",
            lambda *args, **kwargs: _DummyResponse(200, {"choices": [{"message": {"content": wrapped}}]}),
        )

        out = ai_classify.classify_ticket("Core switch unreachable", api_key="gsk_test")
        assert out["category"] == "Network"
        assert out["recommended_queue"] == "Central"

    def test_rejects_missing_keys(self, monkeypatch):
        incomplete = json.dumps({"category": "VTC", "severity": "Low"})
        monkeypatch.setattr(
            ai_classify.requests,
            "post",
            lambda *args, **kwargs: _DummyResponse(200, {"choices": [{"message": {"content": incomplete}}]}),
        )

        with pytest.raises(ValueError, match="Missing keys"):
            ai_classify.classify_ticket("Codec audio echo", api_key="gsk_test")

    def test_rejects_invalid_allowed_value(self, monkeypatch):
        invalid_cat = json.dumps({
            "category": "Hardware",
            "severity": "Low",
            "recommended_queue": "West",
            "summary": "Broken mouse.",
            "next_action": "Replace peripheral.",
        })
        monkeypatch.setattr(
            ai_classify.requests,
            "post",
            lambda *args, **kwargs: _DummyResponse(200, {"choices": [{"message": {"content": invalid_cat}}]}),
        )

        with pytest.raises(ValueError, match="Invalid category"):
            ai_classify.classify_ticket("Broken mouse", api_key="gsk_test")

    def test_retries_on_rate_limit(self, monkeypatch):
        calls = {"count": 0}
        valid = json.dumps({
            "category": "Access",
            "severity": "Low",
            "recommended_queue": "West",
            "summary": "Password reset needed.",
            "next_action": "Verify identity and reset account.",
        })

        def fake_post(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _DummyResponse(429, headers={"Retry-After": "0"})
            return _DummyResponse(200, {"choices": [{"message": {"content": valid}}]})

        monkeypatch.setattr(ai_classify.requests, "post", fake_post)
        monkeypatch.setattr(ai_classify.time, "sleep", lambda _: None)

        out = ai_classify.classify_ticket("Locked account", api_key="gsk_test")
        assert calls["count"] == 2
        assert out["category"] == "Access"
