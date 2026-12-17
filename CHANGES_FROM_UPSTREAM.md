# Changes from Alessandra's repository

This repository is LIG-DAISY-MoMa's clone of
[AleCicciarelli/demo_gateway_provenance](https://github.com/AleCicciarelli/demo_gateway_provenance)
(remote `upstream`), forked at `38779d6` (2026-12-14). MoMa installs it as a library. Every
change we make is listed here, so that each one can be proposed back to her repository.

Rules: changes are generic (no dataset, column or domain named in code or prompts), each one is
opt-in or keeps the old behaviour by default unless noted, and each has a test in
`tests/test_semantic_rewrite.py` (the `tests/` folder is ignored by her `.gitignore`: add files
with `git add -f`).

Status column: **ours** (only in this clone), **proposed** (sent to her), **upstream** (merged there).

| # | Version | Commit | Area | Change | Why | Default | Status |
|---|---|---|---|---|---|---|---|
| P1 | 0.1.0 | 80e7dda | packaging | A library: core (`planning`, `matching`, `llm`, `explanation`, `pipelines`, `datasets`) needs only `sqlglot` and `requests`; `retrieval/` is the `[rag]` extra, the demo gateway the `[api]` extra. CI checks the core wheel without extras and publishes it on each `v*` tag. Her Docker publish workflow removed. | MoMa's services install it without torch or faiss. | demo unchanged | ours |
| N1 | 0.1.1 | fc373a4 | `planning/nl_to_sql.py` | One prompt sentence: tables of different datasets share no keys, join them on columns holding the same kind of value, compared as text. | The query writer joined two datasets on unrelated ids. | always on | ours |
| L1 | 0.2.0 | 9821af3 | `matching/semantic_join_pipeline.py` | The rewriter accepts `LEFT JOIN` and a join side that is an expression over one table (`CAST(x AS TEXT)`, `a \|\| ' ' \|\| b`). A `LEFT JOIN`'s mapping join is a `LEFT JOIN`. | It refused 29 of 45 queries an LLM wrote over two datasets. | always on | ours |
| L2 | 0.2.0 | b32082c | `semantic_join_pipeline.py` | `match_edge(left, right)` says which joins to match; the others stay exact and still give evidence. | Only joins between two datasets need matching. | `None` = old behaviour | ours |
| L3 | 0.2.0 | 7c2fd3e | `semantic_join_pipeline.py` | `group_by_join_value`: the left rows sharing a join value are assessed once, the match goes to each of them. | 40 assessments instead of 857 for driver nationalities. | off | ours |
| L5, L6 | 0.2.0 | a7b251f | `matching/semantic_matching.py`, `semantic_block_matching.py` | `cardinality="many_to_one"` (a left row matched to several rows is a conflict, several left rows may share one); `unassessed="unresolved"` (rows still skipped after the retry are recorded, the run goes on). | `one_to_one` refused "USA" and "United States" naming one country; one skipped value failed a whole run. | old values | ours |
| L4 | 0.2.0 | c9c7c57 | `semantic_block_matching.py`, `semantic_join_pipeline.py` | `candidates(left_table, right_table, left_rows, right_rows)`: each left row's candidates; blocks are built from them. | All-pairs blocks refuse a large side (857 × 53k). | `None` = all pairs | ours |
| L7 | 0.2.0 | cebdb08 | `semantic_join_pipeline.py` | `join_match_definition` reads `semantic_types`/`descriptions` from `schema_info`: two sides of one type are an identity, with a generic question whose rule rejects a broader, narrower, former or other-kind candidate. | "China" went to the cultural region (2 movies) instead of the country (193). | a written relationship description still wins | ours |
| L8 | 0.2.1 | 63b4d48 | `semantic_join_pipeline.py` | Query-context evidence capped at `MAX_EVIDENCE` (20) linked rows per candidate, with a `{truncated, shown}` marker. | One country linked to all its movies made a 1×1 block of 294k tokens. | always on | ours |
| L9 | 0.2.2 | 085bb0f | `semantic_matching.py`, `semantic_block_matching.py`, `semantic_join_pipeline.py` | `prefer_same_value`: when the model matches a left value with several right rows and the cardinality refuses it, keep the one row whose join value equals the left value (case ignored), if exactly one does; the others get disposition `same_value_preferred`. Shared helper `same_value_preferred` in both matchers. | Wikidata has "Netherlands" and "Kingdom of the Netherlands"; the model accepted both, `many_to_one` refused both, and F1's Netherlands lost its movies (3 of 4 runs). | off | removed in 0.2.3 (L10): an exact name is the wrong row for "China" (the historical state, not the country) |
| N2 | 0.2.2 | 085bb0f | `planning/nl_to_sql.py` | One prompt sentence: when a join already expresses the relationship asked about, do not also filter on free-text description columns to restate it. | "Which drivers appear in the movies as actors" gave `description LIKE '%actor%'`, and the matched people are described as racing drivers: 0 rows. | always on | ours |
| L10 | 0.2.3 | (pending) | `semantic_matching.py` (`break_ties`, `TIE_BREAK_PROMPT`), `semantic_block_matching.py`, `semantic_join_pipeline.py` | `tie_break`: when the model matches a left row with several right rows and the cardinality refuses it, one more call shows that row and only those right rows and asks for the single one it names, or null. A choice keeps that pair (the others get disposition `tie_break_dropped`); null or an unreadable answer keeps the old outcome (all refused). Calls recorded in `audit["tie_breaks"]`. Replaces L9. | Netherlands (two Wikidata rows) lost its movies in 3 of 4 runs; picking by name would send "China" to the historical state. | off | ours |
