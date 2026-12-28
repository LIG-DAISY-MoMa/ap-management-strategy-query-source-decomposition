import json

import pytest
import requests

from gateway_provenance.matching.semantic_matching import model_from_env


class _Response:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


def _ask(monkeypatch, content):
    monkeypatch.setenv("LLM_API_BASE", "http://model")
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: _Response(content))
    return model_from_env("openai-compatible", "some-model")("prompt")


@pytest.mark.parametrize("content", [
    '<think>The rows are\n{"a": 1}?</think>\n{"a": "x y"}',
    '```json\n{"a": "x y"}\n```',
    '{"a": "x\ny"}',
    '{"a": "x\ty"}',
])
def test_the_answer_is_json_without_reasoning_fence_or_raw_control_character(monkeypatch, content):
    assert json.loads(_ask(monkeypatch, content)) == {"a": "x y"}


def test_no_content_is_an_empty_answer(monkeypatch):
    assert _ask(monkeypatch, None) == ""
