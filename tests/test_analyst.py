"""Tests for the AI analyst's fallback."""
from __future__ import annotations

import anthropic

from goalcast.config import settings
from goalcast.llm import analyst


def test_claude_errors_are_logged_without_secrets(monkeypatch, caplog):
    def fail(**kwargs):
        raise RuntimeError("bad key sk-test-key in request: secret prompt")

    monkeypatch.setattr(settings, "anthropic_api_key", "sk-test-key")
    monkeypatch.setattr(anthropic, "Anthropic", fail)

    assert analyst._maybe_claude("secret prompt") is None
    assert "RuntimeError" in caplog.text
    assert "sk-test-key" not in caplog.text
    assert "secret prompt" not in caplog.text
