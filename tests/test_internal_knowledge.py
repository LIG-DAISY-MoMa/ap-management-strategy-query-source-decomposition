"""Rows from a model's internal knowledge, and the model's rating of them, without the gateway."""
import pytest

from gateway_provenance.explanation.row_probability import resolve_row_probabilities
from gateway_provenance.llm.internal_knowledge import assess_internal_rows, generate_internal_rows, rated_rows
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


def test_rows_from_memory_are_parsed_rated_and_given_a_probability():
    answers = iter([
        "Here: not json",  # read again with the retry reminder
        '[{"name": "Monza", "length_km": 5.793}, {"name": "Monza", "length_km": 5.793},'
        ' {"name": "Imola", "length_km": 4.9}]',
        '{"level": "high", "reason": "well known", "row_assessments": ['
        '{"row_index": 1, "level": "high", "reason": "official length"},'
        '{"row_index": 2, "level": "low", "reason": "rounded"}]}',
    ])
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        return next(answers)

    rows, prompt = generate_internal_rows("How long is each circuit?", "Formula 1 circuits",
                                          ["name", "length_km"], model)
    assert rows == [{"id": 1, "name": "Monza", "length_km": 5.793}, {"id": 2, "name": "Imola", "length_km": 4.9}]
    assert "Previous output failed validation: Invalid JSON" in prompts[1] and "REMINDER" in prompts[1]
    rating = assess_internal_rows("How long is each circuit?", rows, model, generation_prompt=prompt)
    assert [a["level"] for a in rating["row_assessments"]] == ["high", "low"]

    leaf = {"table_name": "lengths", "pipeline": "llm-internal",
            "parsed_output": rated_rows("lengths", [(f"lengths_{r['id']}", r) for r in rows], rating)}
    assert [s["probability"] for s in resolve_row_probabilities([leaf]).values()] == [0.9, 0.3]


def test_a_row_the_rating_skips_gets_no_probability_and_not_the_next_rating():
    rows = [(f"r{i}", {"name": name}) for i, name in enumerate(["Rome", "Milan", "Turin"], start=1)]
    rating = {"row_assessments": [{"row_index": 1, "level": "high"}, {"row_index": 3, "level": "low"}]}
    leaf = {"table_name": "cities", "pipeline": "llm-internal", "parsed_output": rated_rows("cities", rows, rating)}
    probability = resolve_row_probabilities([leaf])
    assert [probability[("cities", f"r{i}")]["probability"] for i in (1, 2, 3)] == [0.9, None, 0.3]


def test_an_unreadable_answer_gives_no_rows_and_no_rating():
    rows, _ = generate_internal_rows("q", "movies", ["title"], lambda prompt: "no idea")
    assert rows == []
    rating = assess_internal_rows("q", [{"id": 1, "title": "Jaws"}], lambda prompt: "{}")
    assert rating["level"] == "unknown" and rating["row_assessments"] == []


def test_a_failing_model_call_is_not_taken_for_an_empty_answer():
    def broken(prompt):
        raise ValueError("LLM_API_BASE is required for openai-compatible calls")

    with pytest.raises(ValueError, match="LLM_API_BASE"):
        generate_internal_rows("q", "movies", ["title"], broken)
    with pytest.raises(ValueError, match="provenance"):  # TPC-H answers are not plain rows
        generate_internal_rows("q", "tpch", ["name"], lambda prompt: "[]")
