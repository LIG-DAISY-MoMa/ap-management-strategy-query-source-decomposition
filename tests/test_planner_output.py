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


@pytest.mark.parametrize("join, padded", [("LEFT", "b"), ("RIGHT", "a"), ("FULL", "ab")])
def test_a_predicate_on_a_table_an_outer_join_pads_stays_out_of_its_leaf(join, padded):
    """`WHERE b.id IS NULL` after `a LEFT JOIN b` keeps the rows of a without a partner: run on
    b's rows alone, it keeps none of them."""
    plan = build_query_plan(
        f"SELECT a.name FROM a {join} JOIN b ON a.id = b.a_id "
        "WHERE b.id IS NULL AND a.kind = 'x'"
    )
    leaves = {t.table_name: t.local_predicates for t in plan.leaf_tasks}
    assert leaves == {"a": [] if "a" in padded else ["kind = 'x'"],
                      "b": [] if "b" in padded else ["id IS NULL"]}
