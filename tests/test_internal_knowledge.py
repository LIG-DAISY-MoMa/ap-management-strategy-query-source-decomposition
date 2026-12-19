"""Rows from a model's internal knowledge: the prompt for any knowledge domain."""
import pytest

from gateway_provenance.llm.prompt_internal_knowledge import (
    build_internal_knowledge_prompt,
    uses_plain_internal_results,
)


def test_any_domain_gets_the_plain_internal_knowledge_prompt():
    prompt = build_internal_knowledge_prompt("Racing {circuits}", "How long is Monza?", ["name", "length_km"])
    assert "KNOWLEDGE DOMAIN:\nRacing {circuits}" in prompt and "name, length_km" in prompt
    assert uses_plain_internal_results("Racing circuits") and not uses_plain_internal_results("tpch")
    with pytest.raises(ValueError):
        build_internal_knowledge_prompt("  ", "q")
