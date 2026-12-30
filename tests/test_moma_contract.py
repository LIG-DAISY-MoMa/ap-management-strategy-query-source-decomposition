"""What MoMa's services read from this library, one test each. A failure here means a MoMa
service breaks, even when the change is right for the library itself: say so in the change, so
MoMa adapts before it takes the new version.

Who reads what (MoMa repositories):
- ap-management: `resolve_query`, `build_query_plan` (each table's `local_predicates`).
- Join sources: `build_query_plan` (also the join columns), `prepare_semantic_joins` and its
  trace, `model_from_env`, `PROBABILITY_COLUMN`.
- Ask model knowledge: `build_internal_knowledge_question`, `internal_knowledge_output_columns`,
  `generate_internal_rows`, `assess_internal_rows`, `normalize_columns`, `rated_rows`,
  `resolve_row_probabilities`, `model_from_env`.
- Ask the web: `build_internal_knowledge_question`, `LEVELS`, `normalize_columns`, `rated_rows`,
  `resolve_row_probabilities`, `model_from_env`.
- Ask the documents: `extract_passage_rows`, `build_internal_knowledge_question`, `normalize_columns`,
  `rated_rows`, `resolve_row_probabilities`, `model_from_env`; scripts/data/prepare_document_chunks.py
  writes its index's passages.
Tables are named `<dataset>__<table>`; the fake models read the prompts as the other tests do.
"""
import csv
import json

import pytest
import requests
import sqlglot
from sqlglot import exp

from gateway_provenance.explanation import row_probability
from gateway_provenance.explanation.row_probability import resolve_row_probabilities
from gateway_provenance.llm.internal_knowledge import (
    LEVELS,
    assess_internal_rows,
    generate_internal_rows,
    normalize_columns,
    rated_rows,
)
from gateway_provenance.llm.prompt_internal_knowledge import (
    build_internal_knowledge_question,
    internal_knowledge_output_columns,
)
from gateway_provenance.matching import semantic_matching
from gateway_provenance.matching.semantic_join_pipeline import prepare_semantic_joins
from gateway_provenance.matching.semantic_matching import model_from_env
from gateway_provenance.planning.nl_to_sql import resolve_query
from gateway_provenance.planning.planner import build_query_plan

JOIN = ("SELECT o.total FROM shop__orders AS o JOIN geo__countries AS c "
        "ON CAST(o.country AS TEXT) = CAST(c.code AS TEXT) WHERE c.name = 'France' AND o.total > 10")
SCHEMA = {
    # The fields ap-management sends for each table.
    "shop__orders": {"dataset": "Shop", "columns": ["id", "country", "total"], "types": {"total": "integer"},
                     "samples": {"country": ["FR", "DE"]}, "semantic_types": {"country": "country code"},
                     "descriptions": {"total": "order total in euros"}},
    "geo__countries": {"dataset": "Geo", "columns": ["code", "name"]},
}


def test_resolve_query_shows_the_schema_and_returns_one_select():
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        return "```sql\n" + JOIN + "\n```"

    sql = resolve_query("What did French customers order?", SCHEMA, model)["sql"]

    # The samples, types and descriptions ap-management sends reach the model.
    assert all(text in prompts[0] for text in ("FR", "integer", "order total in euros"))
    tree = sqlglot.parse_one(sql, read="postgres")
    assert isinstance(tree, exp.Select) and {t.name for t in tree.find_all(exp.Table)} == set(SCHEMA)
    # Refusals are ValueError: ap-management then tries its other strategies.
    for answer in ("UNSUPPORTED", "SELECT total FROM shop.orders"):
        with pytest.raises(ValueError):
            resolve_query("What did French customers order?", SCHEMA, lambda prompt: answer)


def test_the_plan_gives_each_table_its_filters_and_each_join_its_tables():
    plan = build_query_plan(JOIN)

    # Unqualified SQL: Join sources runs it on the table alone, ap-management turns it into the
    # question of the rows a source operator must give.
    assert {t.table_name: t.local_predicates for t in plan.leaf_tasks} == {
        "shop__orders": ["total > 10"], "geo__countries": ["name = 'France'"]}
    assert [{c.table_name for c in j.on_columns} for j in plan.joins] == [{"shop__orders", "geo__countries"}]
    with pytest.raises(ValueError):
        build_query_plan("DELETE FROM shop__orders")


def test_a_filter_a_padded_row_passes_is_not_a_table_filter():
    """Join sources keeps only the rows that pass a table's filters before matching: a filter
    true on the NULL row an outer join adds would drop every row."""
    sql = JOIN.replace(" JOIN ", " LEFT JOIN ").replace("c.name = 'France'", "c.code IS NULL")
    tasks = {t.table_name: t.local_predicates for t in build_query_plan(sql).leaf_tasks}
    assert tasks["geo__countries"] == []


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _matcher(calls):
    def model(prompt):
        calls.append(prompt)
        left = json.loads(prompt.split("LEFT ROWS\n", 1)[1].split("\n\nRIGHT ROWS\n", 1)[0])
        right = json.loads(prompt.split("\n\nRIGHT ROWS\n", 1)[1])
        decisions = []
        for lref, row in left.items():
            same = {"France": "France", "Deutschland": "Germany"}[row["country"]]
            partner = next((rref for rref, r in right.items() if r["name"] == same), None)
            decisions.append({"left_ref": lref, "right_ref": partner, "reason": "same country" if partner else "none",
                              "decision": "match" if partner else "unmatch"})
        return json.dumps({"decisions": decisions})
    return model


def _two_datasets(tmp_path):
    # Join sources writes each table with `<table>_rownum`, the row id her matcher reads.
    _write(tmp_path / "shop__orders.csv", [
        {"id": "1", "country": "France", "total": "20", "shop__orders_rownum": "shop__orders_1"},
        {"id": "2", "country": "Deutschland", "total": "30", "shop__orders_rownum": "shop__orders_2"}])
    _write(tmp_path / "geo__countries.csv", [
        {"code": "FR", "name": "France", "geo__countries_rownum": "geo__countries_1"},
        {"code": "DE", "name": "Germany", "geo__countries_rownum": "geo__countries_2"}])
    return ["shop__orders.csv", "geo__countries.csv"]


def _join(tmp_path, model, event):
    """`prepare_semantic_joins` with every option Join sources passes."""
    return prepare_semantic_joins(
        "SELECT o.total FROM shop__orders AS o JOIN geo__countries AS c ON CAST(o.country AS TEXT) = CAST(c.name AS TEXT)",
        _two_datasets(tmp_path), str(tmp_path), model, event=event, schema_info={},
        source_backed_columns={"shop__orders": ["id", "country", "total"], "geo__countries": ["code", "name"]},
        match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0],
        group_by_join_value=True, cardinality="many_to_one", unassessed="unresolved", tie_break=True,
        context_tokens=200_000, batch_size=560,
        candidates=lambda a, b, left, right: {row["id"]: [r["id"] for r in right] for row in left})


def test_the_rewritten_query_stays_postgresql(tmp_path):
    """Explain SQL runs the query in PostgreSQL. Seen on MoMa: a query with an exact join
    and STRING_AGG(... ORDER BY ...) came back with GROUP_CONCAT, which PostgreSQL lacks."""
    _write(tmp_path / "f1__results.csv", [{"race": "1", "f1__results_rownum": "f1__results_1"}])
    _write(tmp_path / "f1__races.csv", [{"id": "1", "name": "Monaco", "f1__races_rownum": "f1__races_1"}])
    sql = ("SELECT COUNT(*) AS wins, STRING_AGG(ra.name, ', ' ORDER BY ra.name) AS races "
           "FROM f1__results AS r JOIN f1__races AS ra ON r.race = ra.id")
    prepared = prepare_semantic_joins(
        sql, ["f1__results.csv", "f1__races.csv"], str(tmp_path), None,
        match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0])
    assert "STRING_AGG(ra.name, ', ' ORDER BY ra.name)" in prepared["sql_query"]


def test_a_semantic_join_reports_its_plan_first_and_traces_each_pair(tmp_path):
    calls, events = [], []
    prepared = _join(tmp_path, _matcher(calls), lambda kind, payload: events.append((len(calls), payload)))

    # Join sources reads `semantic_matching` in every event and refuses past its call limit
    # on `planned_requests`, before the first call.
    assert all("semantic_matching" in payload for _, payload in events)
    assert any(n == 0 and payload["semantic_matching"].get("planned_requests") for n, payload in events)
    # It reports each pair from the trace, by the `<table>_rownum` ids it wrote.
    join = (prepared["trace"].get("joins") or [prepared["trace"]])[0]
    assert (join["left_table"], join["right_table"]) == ("shop__orders", "geo__countries")
    audit = join["audit"]
    assert [(p["left"]["id"], p["right"]["id"]) for p in audit["accepted_pairs"]] == [("shop__orders_1", "geo__countries_1"),
                                                                                    ("shop__orders_2", "geo__countries_2")]
    assert all({"disposition", "pair_id"} <= set(d) for d in audit["decisions"])
    assert all({"idA", "idB"} <= set(ids) for ids in audit["pair_ids"].values())
    # The rewritten query and the files Explain SQL runs it on, the mapping among them.
    mapping = [name for name in prepared["csv_files"] if name not in ("shop__orders.csv", "geo__countries.csv")]
    assert mapping and mapping[0].removesuffix(".csv") in prepared["sql_query"]
    with (tmp_path / mapping[0]).open() as f:
        assert {"idA", "idB", semantic_matching.PROBABILITY_COLUMN} <= set(next(csv.reader(f)))


def test_an_error_raised_by_the_event_stops_the_join_before_any_call(tmp_path):
    class Refused(Exception):
        pass

    def event(kind, payload):
        if payload["semantic_matching"].get("planned_requests"):
            raise Refused

    calls = []
    with pytest.raises(Refused):
        _join(tmp_path, _matcher(calls), event)
    assert calls == []


def test_model_from_env_posts_to_the_gateway_cleans_the_answer_and_raises_its_http_errors(monkeypatch):
    sent = []

    def post(url, **kwargs):
        sent.append((url, kwargs))
        response = requests.Response()
        response.status_code = 200 if len(sent) == 1 else 503
        answer = '<think>a plan</think>\n```json\n["an\nanswer"]\n```'
        response._content = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("LLM_API_BASE", "http://gateway/v1/")
    monkeypatch.setenv("LLM_API_KEY", "key")
    call = model_from_env("openai-compatible", "some-model", context_tokens=200_000)

    # The operators parse the answer as it comes: no reasoning block, fence or raw newline.
    assert call("a prompt") == '["an answer"]'
    url, kwargs = sent[0]
    assert url == "http://gateway/v1/chat/completions" and kwargs["headers"]["Authorization"] == "Bearer key"
    assert kwargs["json"]["model"] == "some-model" and kwargs["json"]["messages"][-1]["content"] == "a prompt"
    # The operators turn a 5xx into "retry later" and a 4xx into a refusal from its status code.
    with pytest.raises(requests.HTTPError) as error:
        call("a prompt")
    assert error.value.response.status_code == 503


def test_rows_from_memory_come_with_their_prompt_and_a_rating_per_row():
    question = build_internal_knowledge_question("cities", ["population > 1000000", "name = 'Lyon'"])
    assert question.startswith("Which cities") and "1000000" in question and "Lyon" in question
    # Ask model knowledge adds the join key back: id-like columns are left out of the question.
    assert internal_knowledge_output_columns(["city_id", "name", "population"]) == ["name", "population"]

    answers = iter(['[{"name": "Lyon", "population": 1400000}]',
                    '{"level": "medium", "reason": "estimate", "row_assessments": '
                    '[{"row_index": 1, "level": "high", "reason": "census"}]}'])
    rows, prompt = generate_internal_rows(question, "cities", ["name", "population"], lambda p: next(answers))
    assert [{k: r[k] for k in ("name", "population")} for r in rows] == [{"name": "Lyon", "population": 1400000}]
    rating = assess_internal_rows(question, rows, lambda p: next(answers), generation_prompt=prompt)
    assert rating["level"] in LEVELS and rating["reason"]
    assert [(a["row_index"], a["level"]) for a in rating["row_assessments"]] == [(1, "high")]

    def down(prompt):
        raise requests.ConnectionError("gateway down")

    # A failed rating is no rating, never an exception or a made-up level.
    assert assess_internal_rows(question, rows, down)["row_assessments"] == []
    with pytest.raises(requests.ConnectionError):  # a failed generation is the operator's error
        generate_internal_rows(question, "cities", ["name"], down)


def test_a_generated_column_gets_one_type():
    rows = [{"name": "Lyon", "big": True, "population": "1400000"},
            {"name": "Nice", "big": "no", "population": 340000}]
    normalize_columns(rows, ["big", "population"])
    assert rows == [{"name": "Lyon", "big": True, "population": 1400000},
                    {"name": "Nice", "big": False, "population": 340000}]


@pytest.mark.parametrize("pipeline", ["llm-internal", "llm-web"])
def test_a_rated_row_gets_its_level_probability_and_an_unrated_one_none(pipeline):
    rows = [("0", {"name": "Lyon"}), ("1", {"name": "Paris"})]
    rating = {"row_assessments": [{"row_index": 1, "level": "high"}]}
    leaf = {"table_name": "memory__cities", "pipeline": pipeline,
            "parsed_output": rated_rows("memory__cities", rows, rating)}

    probability = resolve_row_probabilities([leaf])

    assert probability[("memory__cities", "0")]["probability"] == 0.9
    assert probability[("memory__cities", "1")]["probability"] is None
    # The column Explain SQL reads the probability from, in the mapping files and the rows.
    assert row_probability.PROBABILITY_COLUMN == semantic_matching.PROBABILITY_COLUMN == "__probability"
    assert set(LEVELS) == {"low", "medium", "high"}


def test_a_documents_row_comes_back_with_its_passage_and_level():
    from gateway_provenance.llm.passage_rows import extract_passage_rows

    task = {"table_name": "docs__site_facts", "columns": ["name", "area_km2"]}
    bound = {"name": ["Kaziranga National Park"]}
    rows = extract_passage_rows(task, {"337#p2-1": {"text": "Area 1,090 km2"}},
                                lambda prompt: '[{"row_id": "337#p2-1", "values": {"area_km2": 1090}, "level": "high"}]',
                                bound)
    assert rows == [{"row_id": "337#p2-1", "values": {"area_km2": 1090}, "level": "high"}]
