"""build_query_plan is a library call: it returns its plan and writes nothing to stdout."""
import pytest

from gateway_provenance.planning.planner import build_query_plan


def test_planning_a_query_prints_nothing(capsys):
    plan = build_query_plan(
        "SELECT a.name, b.total FROM a JOIN b ON a.id = b.a_id "
        "WHERE a.kind = 'x' AND b.total > 10"
    )
    assert plan.leaf_tasks
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("join, a, b", [
    ("LEFT", ["COALESCE(kind, 'x') = 'x'"], ["total > 10"]),
    ("RIGHT", [], ["id IS NULL", "total > 10"]),
    ("FULL", [], ["total > 10"]),
])
def test_a_table_an_outer_join_pads_keeps_only_predicates_false_on_a_null_row(join, a, b):
    """`WHERE b.id IS NULL` after `a LEFT JOIN b` keeps the rows of a without a partner: run on
    b's rows alone, it keeps none of them. `b.total > 10` is never true on a padded row, so the
    WHERE drops those rows anyway and it can run on b alone."""
    plan = build_query_plan(
        f"SELECT a.name FROM a {join} JOIN b ON a.id = b.a_id "
        "WHERE b.id IS NULL AND b.total > 10 AND COALESCE(a.kind, 'x') = 'x'"
    )
    assert {t.table_name: t.local_predicates for t in plan.leaf_tasks} == {"a": a, "b": b}
