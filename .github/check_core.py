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

from gateway_provenance.planning.nl_to_sql import resolve_query  # noqa: E402 (only after the check above)
from gateway_provenance.planning.planner import build_query_plan  # noqa: E402

schema = {
    "f1__circuits": {"columns": ["circuitId", "name", "country"]},
    "wikidata__countries": {"columns": ["country_id", "name"]},
    "wikidata__movie_countries": {"columns": ["movie_id", "country_id"]},
}
sql = ("SELECT c.country, COUNT(DISTINCT mc.movie_id) AS movies FROM f1__circuits c "
       "JOIN wikidata__countries w ON c.country = w.name "
       "JOIN wikidata__movie_countries mc ON w.country_id = mc.country_id GROUP BY c.country")
resolved = resolve_query("For each country that hosts a Formula 1 circuit, how many movies were produced there?",
                         schema, generate=lambda prompt: sql)
plan = build_query_plan(resolved["sql"])
assert {t.table_name for t in plan.leaf_tasks} == set(schema), plan.leaf_tasks
assert len(plan.joins) == 2, plan.joins
print(f"core OK: {len(CORE)} modules, plan with {len(plan.leaf_tasks)} leaves and {len(plan.joins)} joins")
