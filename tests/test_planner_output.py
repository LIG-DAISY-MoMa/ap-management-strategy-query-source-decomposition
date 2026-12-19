"""build_query_plan is a library call: it returns its plan and writes nothing to stdout."""
from gateway_provenance.planning.planner import build_query_plan


def test_planning_a_query_prints_nothing(capsys):
    plan = build_query_plan(
        "SELECT a.name, b.total FROM a JOIN b ON a.id = b.a_id "
        "WHERE a.kind = 'x' AND b.total > 10"
    )
    assert plan.leaf_tasks
    assert capsys.readouterr().out == ""
