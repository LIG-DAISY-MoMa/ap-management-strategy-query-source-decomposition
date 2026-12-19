"""Run against the installed wheel without extras: the core imports, pulls in none of the
heavy dependencies, and turns a two-dataset question into a query plan (fake LLM)."""
import importlib
import importlib.util

CORE = [
    "planning.planner", "planning.nl_to_sql", "planning.pipeline_recommender",
    "matching.semantic_matching", "matching.semantic_block_matching",
    "matching.semantic_join_pipeline", "matching.semantic_match_prompt",
    "llm.prompt", "llm.templates", "llm.prompt_internal_knowledge",
    "explanation.explanation_pipeline", "explanation.explanation_client",
    "explanation.create_ap_template", "explanation.json_to_csv",
    "explanation.row_probability", "explanation.result_comparison",
    "pipelines.iterative_join_pipeline", "datasets.tpch_schema_info",
]
for name in CORE:
    importlib.import_module("gateway_provenance." + name)
for heavy in ["torch", "faiss", "transformers", "sentence_transformers", "FlagEmbedding", "fastapi"]:
    assert importlib.util.find_spec(heavy) is None, f"{heavy} is installed without an extra"

from gateway_provenance.planning.nl_to_sql import resolve_query
from gateway_provenance.planning.planner import build_query_plan

schema = {
    "a__places": {"columns": ["place_id", "name", "region"]},
    "b__regions": {"columns": ["region_id", "name"]},
    "b__region_events": {"columns": ["event_id", "region_id"]},
}
sql = ("SELECT p.region, COUNT(DISTINCT e.event_id) AS events FROM a__places p "
       "JOIN b__regions r ON p.region = r.name "
       "JOIN b__region_events e ON r.region_id = e.region_id GROUP BY p.region")
resolved = resolve_query("For each region that has a place, how many events took place there?",
                         schema, generate=lambda prompt: sql)
plan = build_query_plan(resolved["sql"])
assert {t.table_name for t in plan.leaf_tasks} == set(schema), plan.leaf_tasks
assert len(plan.joins) == 2, plan.joins
print(f"core OK: {len(CORE)} modules, plan with {len(plan.leaf_tasks)} leaves and {len(plan.joins)} joins")
