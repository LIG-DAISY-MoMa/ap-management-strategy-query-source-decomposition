"""The NL-to-SQL prompt's join rules reach the model, and its SQL comes back."""
from gateway_provenance.planning.nl_to_sql import resolve_query

SCHEMA = {
    "a__people": {"columns": ["person_id", "name", "description"]},
    "b__members": {"columns": ["member_id", "full_name"]},
}


def test_the_prompt_carries_the_join_rules():
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        return "SELECT p.name FROM a__people AS p JOIN b__members AS m ON CAST(p.name AS TEXT) = CAST(m.full_name AS TEXT)"

    answer = resolve_query("Which people are also members?", SCHEMA, model)
    assert answer["sql"].startswith("SELECT p.name")
    assert "Tables of different datasets share no keys" in prompts[0]
    assert "do not also filter on free-text description columns" in prompts[0]
    assert "a flat SELECT filters before it limits" in prompts[0]
