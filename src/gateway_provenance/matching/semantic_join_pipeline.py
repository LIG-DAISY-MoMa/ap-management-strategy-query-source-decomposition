"""CSV semantic bridges and conservative AST-based SQL rewriting for generated joins.

SQL is read and written as PostgreSQL, the dialect the rewritten query runs in (ProvSQL):
sqlglot's default dialect writes STRING_AGG as GROUP_CONCAT, which PostgreSQL lacks."""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from decimal import Decimal, InvalidOperation
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sqlglot
from sqlglot import exp

from gateway_provenance.matching.semantic_matching import build_mapping
from gateway_provenance.matching.semantic_block_matching import build_contextual_mapping, build_sparse_block_mapping
from gateway_provenance.explanation.row_probability import PROBABILITY_COLUMN

def _side_owner(side):
    """The one table alias every column of a join side is qualified with, or None.

    A side may be an expression over one table: `p.first_name || ' ' || p.last_name`,
    `CAST(t.code AS TEXT)`. The matcher compares rows, not the expression, so the
    expression only has to belong to one table.
    """
    owners = {column.table for column in side.find_all(exp.Column)}
    return owners.pop() if len(owners) == 1 and "" not in owners else None


def _side_owners(equality):
    return (_side_owner(equality.this), _side_owner(equality.expression))


def _side_name(side):
    """How a join side is named in schema metadata: a column's name, or an expression
    without its table qualifiers (`first_name || ' ' || last_name`). Outer brackets and casts
    are dropped: `CAST(t.code AS TEXT)` is `code`."""
    while isinstance(side, (exp.Paren, exp.Cast)):
        side = side.this
    if isinstance(side, exp.Column):
        return side.name
    side = side.copy()
    for column in side.find_all(exp.Column):
        column.set("table", None)
    return side.sql(dialect="postgres")


def _prefer_columns(equalities):
    """A plain `a.x = b.y` wins over expression equalities: a join that has one keeps
    being matched on it, the others staying exact conditions."""
    plain = [e for e in equalities if isinstance(e.this, exp.Column) and isinstance(e.expression, exp.Column)]
    return plain or equalities


def _is_left_join(join):
    return (join.args.get("side") or "").upper() == "LEFT"


def _supported_join(join):
    """INNER JOIN or LEFT [OUTER] JOIN ... ON. A LEFT JOIN keeps the left rows that match
    nothing, so its mapping join is a LEFT JOIN too."""
    shape = ((join.args.get("side") or "").upper(), (join.args.get("kind") or "").upper())
    return (shape in {("", ""), ("", "INNER"), ("LEFT", ""), ("LEFT", "OUTER")}
            and not join.args.get("method") and not join.args.get("using"))


# Pair-level validation is reused for each edge of a multi-table join chain.
def inspect_semantic_join(sql: str):
    statements = sqlglot.parse(sql, read="postgres")
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise ValueError("Semantic matching supports one SELECT with two tables and one inner join.")
    tree = statements[0]
    joins = tree.args.get("joins") or []
    source = tree.args.get("from_")
    if (tree.args.get("with_") or len(list(tree.find_all(exp.Select))) != 1
            or source is None or not isinstance(source.this, exp.Table) or len(joins) != 1):
        raise ValueError("Semantic matching requires two base tables and one inner join; CTEs/subqueries are unsupported.")
    join = joins[0]
    left, right = source.this, join.this
    if (not isinstance(right, exp.Table) or len(list(tree.find_all(exp.Table))) != 2
            or left.name == right.name or left.alias_or_name == right.alias_or_name
            or not _supported_join(join)):
        raise ValueError("Semantic matching currently supports distinct tables joined by INNER or LEFT JOIN ON only.")
    predicates = []
    def flatten(node):
        if isinstance(node, exp.Paren):
            flatten(node.this)
        elif isinstance(node, exp.And):
            flatten(node.this)
            flatten(node.expression)
        else:
            predicates.append(node)
    flatten(join.args.get("on"))
    candidates = _prefer_columns([p for p in predicates if isinstance(p, exp.EQ)
                                  and set(_side_owners(p)) == {left.alias_or_name, right.alias_or_name}])
    if len(candidates) != 1 or any(p is None or p.find(exp.Or) for p in predicates):
        raise ValueError("Semantic matching requires exactly one qualified cross-table equality; OR/composite joins are unsupported.")
    # The rewrite moves the other ON conditions to the right table's join, after the
    # mapping: in a LEFT JOIN, a left row with two matches of which one fails them would
    # gain a row of NULLs.
    if _is_left_join(join) and len(predicates) != 1:
        raise ValueError("A semantic LEFT JOIN supports only the one equality in its ON condition.")
    return tree, left, right, join, candidates[0]


def identifier_fields(headers, table_schema=None):
    """Prefer declared keys; use bounded ID naming conventions for unknown fields."""
    schema = table_schema or {}
    primary = schema.get("primary_key") or []
    if isinstance(primary, str):
        primary = [primary]
    row_id = schema.get("row_id") or []
    if isinstance(row_id, str):
        row_id = [row_id]
    declared = {str(name).lower() for name in [*primary, *row_id, *(schema.get("foreign_keys") or {})]}
    known_columns = {str(name).lower() for name in schema.get("columns") or []}
    result = set()
    for name in headers:
        lower = name.lower()
        internal = lower in {"id", "__rid__", "__probability"} or lower.endswith("_rownum")
        fallback = (lower.endswith(("_id", "_key")) or bool(re.search(r"[a-z0-9](?:Id|ID)$", name)))
        if internal or lower in declared or (lower not in known_columns and fallback):
            result.add(name)
    return result


def descriptive_fields(headers, table_schema=None):
    identifiers = identifier_fields(headers, table_schema)
    return [name for name in headers if name not in identifiers]


MAX_EVIDENCE = 20  # linked rows shown per candidate


def count_link_rows(evidence):
    """The rows holding identifiers only (a link table's) and leading to no other row, as one
    entry with their number: how many there are is all they tell."""
    followed = {entry["linked_from"] for entry in evidence}
    shown, counts = [], {}
    for entry in evidence:
        if entry["attributes"] or entry["ref"] in followed:
            shown.append(entry)
        else:
            key = (entry["linked_from"], entry["relationship"], entry["table"])
            counts[key] = counts.get(key, 0) + 1
    return shown + [{"linked_from": a, "relationship": b, "table": c, "linked_rows": n}
                    for (a, b, c), n in counts.items()]


def _query_matching_context(tree, edges, target_left, target_right, bucket, delimiter,
                            source_backed_columns, llm_tables, schema_info=None):
    """Prepare evidence lookups, never materialize or execute the query's joins.

    Only exact, source-backed single-equality edges can attach evidence. In
    particular, neither the target edge nor generated IDs may supply a link.
    """
    source_columns = source_backed_columns or {}
    endpoints = {target_left.name, target_right.name}
    adjacency, necessary, records, indexes, cache, references = {}, {}, {}, {}, {}, {}
    relationships = []
    context_allowed = None
    for join, equality, left, right, _ in edges:
        if {left.name, right.name} == endpoints:
            continue
        if llm_tables is not None and {left.name, right.name} & set(llm_tables):
            continue
        # Residual conditions need actual SQL evaluation; do not claim a link
        # from just one equality of a more restrictive predicate.
        condition = join.args.get("on")
        while isinstance(condition, exp.Paren):
            condition = condition.this
        if condition != equality:
            continue
        aliases = {left.alias_or_name: left.name, right.alias_or_name: right.name}
        a, b = equality.this, equality.expression
        # Evidence follows stored values only: an expression side has no column to index.
        if not (isinstance(a, exp.Column) and isinstance(b, exp.Column)):
            continue
        ta, tb = aliases[a.table], aliases[b.table]
        if (a.name not in source_columns.get(ta, [])
                or b.name not in source_columns.get(tb, [])):
            continue
        adjacency.setdefault(ta, []).append((a.name, tb, b.name))
        adjacency.setdefault(tb, []).append((b.name, ta, a.name))
        # Only an inner join drops the rows without a partner. An outer join's edge gives
        # evidence but must not cut the candidates.
        if not join.args.get("side") and (join.args.get("kind") or "").upper() in ("", "INNER"):
            necessary.setdefault(ta, []).append((a.name, tb, b.name))
            necessary.setdefault(tb, []).append((b.name, ta, a.name))
        relationships.append(equality.sql(dialect="postgres"))

    def load(table):
        if table not in records:
            with (Path(bucket) / (table + ".csv")).open(newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                headers = reader.fieldnames or []
                if len(headers) != len(set(headers)):
                    raise ValueError(f"Duplicate CSV columns: {table}")
                key = table + "_rownum"
                if key not in headers:
                    raise ValueError(f"Context table {table} requires {key}.")
                rows = list(reader)
                if any(None in row or any(v is None for v in row.values()) for row in rows):
                    raise ValueError(f"Malformed context CSV: {table}")
                if any(not row[key].strip() for row in rows) or len({row[key] for row in rows}) != len(rows):
                    raise ValueError(f"Context row identifiers must be nonempty and unique: {table}")
                records[table] = {row[key]: row for row in rows}
                references.update({(table, row[key]): f"context{len(references) + i}"
                                   for i, row in enumerate(rows)})
        return records[table]

    def evidence_fields(table, row):
        # A declared identifier says nothing of what a linked row is, and a long one fills the prompt.
        types = ((schema_info or {}).get(table) or {}).get("semantic_types") or {}
        return [field for field in descriptive_fields(list(row), (schema_info or {}).get(table))
                if str(types.get(field)).lower() != "identifier"]

    def linked(table, identity):
        key = (table, identity)
        if key in cache:
            return cache[key]
        # Each join is followed away from the candidate's table only. Back into a table already
        # reached, it would lead through a row candidates share (a lookup table) to the rows of
        # every other candidate.
        reached, frontier, outward = {table}, [table], set()
        while frontier:
            here = frontier.pop(0)
            for _, other, _ in adjacency.get(here, []):
                if other not in reached and other not in endpoints:
                    reached.add(other)
                    outward.add((here, other))
                    frontier.append(other)
        pending, visited, evidence = [key], {key}, []
        # One row more than shown tells whether the list is partial.
        while pending and len(evidence) <= MAX_EVIDENCE:
            current, rid = pending.pop()
            row = load(current)[rid]
            for column, other, other_column in adjacency.get(current, []):
                if (current, other) not in outward:
                    continue
                index_key = (other, other_column)
                if index_key not in indexes:
                    index = {}
                    for other_id, other_row in load(other).items():
                        if other_column not in other_row:
                            raise ValueError(f"Missing context column {other}.{other_column}")
                        value = other_row[other_column]
                        if value != "":
                            index.setdefault(value, []).append(other_id)
                    indexes[index_key] = index
                if column not in row:
                    raise ValueError(f"Missing context column {current}.{column}")
                for other_id in indexes[index_key].get(row[column], []):
                    if context_allowed is not None and other in context_allowed and other_id not in context_allowed[other]:
                        continue
                    address = (other, other_id)
                    if address in visited:
                        continue
                    if len(evidence) > MAX_EVIDENCE:
                        break
                    visited.add(address)
                    other_row = load(other)[other_id]
                    evidence.append({"ref": references[address],
                        "linked_from": "candidate" if (current, rid) == key else references[(current, rid)],
                        "relationship": f"{current}.{column} = {other}.{other_column}",
                        "table": other, "attributes": {
                        field: other_row[field] for field in evidence_fields(other, other_row)}})
                    pending.append(address)
        partial = len(evidence) > MAX_EVIDENCE
        evidence = count_link_rows(evidence[:MAX_EVIDENCE])
        if partial:
            # A candidate linked to thousands of rows would exceed the prompt budget on
            # its own; tell the model the list is partial.
            evidence.append({"truncated": True, "shown": MAX_EVIDENCE})
        cache[key] = evidence
        return evidence

    def context(batch):
        candidates = {}
        if isinstance(batch, dict):
            # Direct block mode visits each row once, never creates pair objects.
            addresses = [(ref, table, row["id"])
                         for side, table in (("left", target_left.name), ("right", target_right.name))
                         for ref, row in batch[side].items()]
        else:
            addresses = [(pair.get(side + "_ref", pair["pair_id"] + ":" + side), table, pair[id_key])
                         for pair in batch
                         for side, table, id_key in (("left", target_left.name, "idA"),
                                                    ("right", target_right.name, "idB"))]
        for ref, table, identity in addresses:
            if ref not in candidates:
                evidence = linked(table, identity) if table in adjacency else []
                if evidence:
                    candidates[ref] = evidence
        if not candidates:
            return {}
        target = next(e for _, e, l, r, _ in edges if l.name == target_left.name and r.name == target_right.name)
        # Not the SQL equality: the model then asks for equal texts ("British" is not "United Kingdom").
        return {"target_columns": [f"{_side_owner(side)}.{_side_name(side)}" for side in (target.this, target.expression)],
                "source_relationships": relationships,
                "query_filters": tree.args["where"].sql(dialect="postgres") if tree.args.get("where") else None,
                "candidate_context": candidates}

    def filter_candidates(left_rows, right_rows):
        """Propagate necessary source equalities without constructing joined rows."""
        nonlocal context_allowed
        reachable, pending = set(), [target_left.name, target_right.name]
        while pending:
            table = pending.pop()
            if table in reachable or table not in necessary:
                continue
            reachable.add(table)
            pending.extend(other for _, other, _ in necessary[table])
        allowed = {table: set(load(table)) for table in reachable}
        for table, rows in ((target_left.name, left_rows), (target_right.name, right_rows)):
            if table in allowed:
                allowed[table].intersection_update(row["id"] for row in rows)

        def key(value):
            if value is None or value == "":
                return None
            # Conservative over-inclusion for numeric spellings such as 001/1.
            # This never removes an exact text match; final SQL remains authoritative.
            try:
                number = Decimal(str(value))
                if number.is_finite():
                    return ("numeric", number)
            except InvalidOperation:
                pass
            return ("text", str(value))

        changed = True
        while changed:
            changed = False
            for table in reachable:
                for column, other, other_column in necessary[table]:
                    other_rows = load(other)
                    if any(other_column not in other_rows[rid] for rid in allowed[other]):
                        raise ValueError(f"Missing context column {other}.{other_column}")
                    keys = {key(other_rows[rid][other_column]) for rid in allowed[other]}
                    keys.discard(None)
                    rows = load(table)
                    if any(column not in rows[rid] for rid in allowed[table]):
                        raise ValueError(f"Missing context column {table}.{column}")
                    retained = {rid for rid in allowed[table] if key(rows[rid][column]) in keys}
                    if retained != allowed[table]:
                        allowed[table] = retained
                        changed = True
        selected = [[row for row in rows if table not in allowed or row["id"] in allowed[table]]
                    for table, rows in ((target_left.name, left_rows), (target_right.name, right_rows))]
        context_allowed = allowed
        cache.clear()
        return (*selected, {"left_before": len(left_rows), "left_after": len(selected[0]),
                            "right_before": len(right_rows), "right_after": len(selected[1]),
                            "source_relationships": relationships})

    context.filter_candidates = filter_candidates
    return context


def _group_rows(path, key, by, fields, folder):
    """One row per distinct value of the join columns `by`, keyed by its first row's key.

    A field keeps its value when every row of the group has the same one and is blank
    (unknown) otherwise: a value that occurs once keeps its whole row (a person's birth
    date), a value shared by several rows keeps only what they have in common.
    Returns the new file and the row keys of each group.
    """
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        names = {name.lower(): name for name in reader.fieldnames or []}
        rows = list(reader)
    if any(column.lower() not in names for column in by):
        raise ValueError(f"Join columns {by} are not all in {path.name}")
    by = [names[column.lower()] for column in by]
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[column] for column in by), []).append(row)
    folder.mkdir(exist_ok=True)
    # Its own name: `path` may be a comma copy in this same folder, still read when the
    # grouping is not used.
    target = folder / ("grouped_" + path.name)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key, *fields])
        writer.writeheader()
        for members in groups.values():
            first = members[0]
            writer.writerow({key: first[key], **{
                field: first[field] if all(m[field] == first[field] for m in members) else ""
                for field in fields}})
    return target, {members[0][key]: [m[key] for m in members] for members in groups.values()}


def _members(rows, groups):
    """The rows of each group, by id; each row alone when its side is not grouped (None)."""
    return [{"id": m} for row in rows for m in (groups[row["id"]] if groups else [row["id"]])]


def _kept_groups(rows, groups, passed):
    """The rows whose group has a row among `passed` (the row itself when not grouped)."""
    ids = {row["id"] for row in passed}
    return [row for row in rows if ids.intersection(groups[row["id"]] if groups else [row["id"]])]


# The question of an identity join found from semantic types (see join_match_definition).
# Without the rejection rule, a value that is also the name of something broader or former
# (a name that is also a broader region or a former state) was matched to it, or to both.
IDENTITY_QUESTION = (
    "Determine which {right} record names the same {kind} as each {left} record: {left_side} "
    "against {right_side}. A candidate whose own description presents it as something other "
    "than a {kind} as it is today (something broader or narrower, a former or historical one, "
    "or another kind of thing) is a different thing that shares the name: reject it, and when "
    "several candidates share the name select only the one that is a {kind} today, using the "
    "other facts in the descriptions to tell records apart. The same {kind} may be written in "
    "different forms (official or short name, other spelling): accept that variant."
)


def _side_type(table_info, side):
    """The semantic type every column of a join side has in `semantic_types`, and their
    `descriptions`; None when there is none, several, or the side is an identifier (a key
    says nothing about what it names)."""
    columns = [column.name for column in side.find_all(exp.Column)]
    types = {name.lower(): value for name, value in (table_info.get("semantic_types") or {}).items()}
    notes = {name.lower(): value for name, value in (table_info.get("descriptions") or {}).items()}
    found = {types.get(column.lower()) for column in columns}
    if len(found) != 1 or None in found or identifier_fields(columns, table_info):
        return None, ""
    described = dict.fromkeys(notes[c.lower()].strip().rstrip(".") for c in columns if notes.get(c.lower()))
    return found.pop(), "; ".join(described)


def join_match_definition(left, right, equality, schema_info=None):
    """Describe edge meaning from schema metadata, never from stored source rows.

    Without a relationship description, two sides of one semantic type (`semantic_types`
    in schema_info: "person name" with "person name") are an identity.
    """
    aliases = {table.alias_or_name: table.name for table in (left, right)}
    columns = (equality.this, equality.expression)
    descriptions = []
    kind = "association"
    for source, target in (columns, columns[::-1]):
        table = aliases[_side_owner(source)]
        target_name = aliases[_side_owner(target)] + "." + _side_name(target)
        spec = ((schema_info or {}).get(table, {}).get("relationship_descriptions") or {}).get(_side_name(source))
        if not isinstance(spec, dict) or spec.get("target") != target_name:
            continue
        description = spec.get("description")
        if not isinstance(description, str) or not description.strip():
            continue
        if spec.get("kind") not in ("association", "identity"):
            raise ValueError("Relationship description needs kind association or identity")
        descriptions.append((spec["kind"], description.strip()))
    if len(set(descriptions)) > 1:
        raise ValueError("Conflicting schema relationship descriptions for " + equality.sql(dialect="postgres"))
    if not descriptions and schema_info:
        # Left table's side first.
        sides = sorted(columns, key=lambda side: _side_owner(side) != left.alias_or_name)
        typed = [(aliases[_side_owner(side)], _side_name(side),
                  *_side_type(schema_info.get(aliases[_side_owner(side)]) or {}, side)) for side in sides]
        if typed[0][2] and typed[0][2] == typed[1][2]:
            named = [f"{table}.{name}" + (f" ({note})" if note else "") for table, name, _, note in typed]
            descriptions.append(("identity", IDENTITY_QUESTION.format(
                left=left.name, right=right.name, kind=typed[0][2], left_side=named[0], right_side=named[1])))
    if descriptions:
        kind, question = descriptions[0]
    else:
        sides = " and ".join(f"{aliases[_side_owner(side)]}.{_side_name(side)}" for side in columns)
        question = (
            f"Determine which {right.name} record each {left.name} record refers to through {sides}. "
            "The two are often different texts for related things (another form of a name, an adjective, a "
            "code): judge what they stand for, and never reject a pair because the texts are not the same. "
            "Infer and name the specific factual relationship from the table "
            "and attribute meanings before assessing it. Use year/date/location when relevant."
        )
    return (
        f"Relationship type: {kind}. Left records: {left.name}. Right records: {right.name}. "
        + question + " "
        + ("Assess entity identity only, not other factual relationships. " if kind == "identity" else
           "Assess this specific relationship, not whether the records are the same entity. ")
        + "Use supplied descriptions and relevant remembered knowledge; label model knowledge as unverified. "
        "Missing attributes are unknown, not contradictions. "
        + ("" if kind == "identity" else
           "Assess the association at the level of detail supplied by the records. "
           "Use world knowledge to associate geographic or category attributes; a country-only candidate "
           "does not require a venue name when the event can be associated with that country. ")
        + 
        "Do not compare synthetic IDs. Return uncertain when the relationship cannot be settled."
    )


def _prepare_semantic_pair(sql_query, csv_files, bucket_dir, model_call, *, delimiter=",", event=None,
                           source_backed_columns=None, max_output_tokens=None, source_context=None,
                           matching_context=None, context_tokens=None, schema_info=None, publication_dir=None,
                           group_by_join_value=False, cardinality="many_to_many", unassessed="fail",
                           candidates=None, tie_break=False, batch_size=None, parallel=1):
    """Publish the bridge only after a complete matching run. Never overwrite sources.

    group_by_join_value: the left rows sharing a join value are assessed once (see
    `_group_rows`) and the match is given to each of them. Cheaper when a value repeats
    (a category shared by many rows), but two different things with one value get the same match.
    The right rows are grouped too when their values repeat (half as many values as rows or
    fewer): each matched value then goes to every right row holding it.
    shortcut: with query context, a group's evidence is its first row's.
    """
    tree, left, right, join, replaced = inspect_semantic_join(sql_query)
    bucket = Path(bucket_dir)
    # Both sides must preserve real source identifiers. Coincidental overlap with
    # synthetic LLM IDs is not evidence that an ordinary equality is meaningful.
    aliases = {table.alias_or_name: table.name for table in (left, right)}
    source_columns = source_backed_columns or {}
    join_columns = (replaced.this, replaced.expression)
    comparable_ids = all(
        isinstance(column, exp.Column)
        and column.name.lower() != PROBABILITY_COLUMN
        and column.name in identifier_fields([column.name], (schema_info or {}).get(aliases[column.table]))
        and column.name in source_columns.get(aliases[column.table], [])
        for column in join_columns
    )
    if comparable_ids:
        for column in join_columns:
            filename = aliases[column.table] + ".csv"
            if filename not in csv_files:
                comparable_ids = False
                break
            with (bucket / filename).open(newline="", encoding="utf-8-sig") as handle:
                if column.name not in next(csv.reader(handle, delimiter=delimiter), []):
                    comparable_ids = False
                    break
    if comparable_ids:
        trace = {"status": "skipped", "reason": "Both join columns preserve identifiers from the same source dataset; using the original ID join.",
                 "original_sql": sql_query, "rewritten_sql": sql_query, "calls": [],
                 "left_table": left.name, "right_table": right.name,
                 "join_predicate": replaced.sql(dialect="postgres")}
        if event:
            event("matching_skipped", {"semantic_matching": trace})
        return {"sql_query": sql_query, "csv_files": list(csv_files), "trace": trace, "mapping_columns": []}
    headers = {}
    for table in (left, right):
        filename = table.name + ".csv"
        if filename not in csv_files:
            raise ValueError(f"Missing semantic matching input: {filename}")
        with (bucket / filename).open(newline="", encoding="utf-8-sig") as handle:
            headers[table.name] = next(csv.reader(handle, delimiter=delimiter), [])
        key = table.name + "_rownum"
        if key not in headers[table.name]:
            raise ValueError(f"Semantic matching requires the retained row identifier {key}.")
        if not descriptive_fields(headers[table.name], (schema_info or {}).get(table.name)) and matching_context is None:
            raise ValueError(f"No descriptive matching fields in {filename}; include names or other context in extraction.")
    # Adding idA/idB must not change unqualified-name or projection-alias resolution.
    for column in tree.find_all(exp.Column):
        if not column.table and column.name.lower() in {"ida", "idb"}:
            raise ValueError(f"Qualify column {column.name} before semantic matching; it collides with a mapping column.")
    # SELECT * must not expose the bridge's columns. COUNT(*) stays untouched.
    projections = []
    for item in tree.expressions:
        if isinstance(item, exp.Star):
            if any(item.args.values()):
                raise ValueError("Modified wildcard projections are unsupported in semantic mode.")
            projections.extend(exp.Column(this=exp.Star(), table=exp.to_identifier(t.alias_or_name)) for t in (left, right))
        else:
            projections.append(item)
    tree.set("expressions", projections)
    token = uuid.uuid4().hex[:12]
    mapping_table = left.name + "_" + right.name
    if mapping_table + ".csv" in csv_files:
        raise ValueError(f"Semantic mapping table conflicts with a source CSV: {mapping_table}")
    rownum_column = mapping_table + "_rownum"
    if mapping_table in {left.alias_or_name, right.alias_or_name}:
        raise ValueError(f"Source alias conflicts with semantic mapping table: {mapping_table}")
    run = bucket / ("semantic_audit_" + token)
    trace = {"status": "running", "original_sql": sql_query, "calls": [],
             "left_fields": descriptive_fields(headers[left.name], (schema_info or {}).get(left.name)),
             "right_fields": descriptive_fields(headers[right.name], (schema_info or {}).get(right.name)),
             "replaced_predicate": replaced.sql(dialect="postgres"), "mapping_file": mapping_table + ".csv", "mapping_table": mapping_table,
             "rownum_column": rownum_column, "left_table": left.name, "right_table": right.name}
    def send(kind):
        if event:
            event(kind, {"semantic_matching": json.loads(json.dumps(trace))})
    def report_progress(progress):
        trace.update(progress)
        send("matching_progress")

    request_metadata = {}
    started = {}  # {prompt: its call, running or waiting in the pool}
    pool = ThreadPoolExecutor(parallel) if parallel > 1 else None

    def request_started(metadata):
        request_metadata.clear()
        request_metadata.update(metadata)

    def call(prompt):
        entry = {"prompt": prompt, **request_metadata}
        trace["calls"].append(entry)
        send("matching_prompt")
        response = started.pop(prompt).result() if prompt in started else model_call(prompt)
        entry["response"] = response
        send("matching_response")
        return response
    send("matching_start")
    try:
        # The matcher expects comma CSV; normalize copies when AP uses another delimiter.
        inputs = [bucket / (t.name + ".csv") for t in (left, right)]
        # Context, when supplied for a multi-join query, uses only other
        # source-backed query edges; never resolve the target relationship.
        if delimiter != ",":
            normalized = bucket / ("semantic_inputs_" + token)
            normalized.mkdir()
            for index, path in enumerate(inputs):
                target = normalized / path.name
                with path.open(newline="", encoding="utf-8-sig") as src, target.open("w", newline="", encoding="utf-8") as dst:
                    csv.writer(dst).writerows(csv.reader(src, delimiter=delimiter))
                inputs[index] = target
        groups = right_groups = None
        if group_by_join_value:
            folder = bucket / ("semantic_inputs_" + token)
            sides = {_side_owner(side): side for side in join_columns}
            by = lambda table: [column.name for column in sides[table.alias_or_name].find_all(exp.Column)]
            inputs[0], groups = _group_rows(inputs[0], left.name + "_rownum", by(left),
                                            trace["left_fields"], folder)
            trace["left_groups"] = len(groups)
            grouped, right_groups = _group_rows(inputs[1], right.name + "_rownum", by(right),
                                                trace["right_fields"], folder)
            # A right value two rows or more share on average names a category (a country of
            # birth), not one thing: the values are matched, and a match goes to every row of the
            # value. Rows that are mostly one per value (people by name) keep their own evidence.
            if 2 * len(right_groups) <= sum(map(len, right_groups.values())):
                inputs[1] = grouped
                trace["right_groups"] = len(right_groups)
            else:
                right_groups = None
        definition = join_match_definition(left, right, replaced, schema_info)
        matcher = build_contextual_mapping if matching_context is not None else build_mapping
        context = {}
        if matching_context is not None:
            context = {"matching_context": matching_context, "candidate_filter": matching_context.filter_candidates}
            if groups:
                def keep_groups(a, b, keep=matching_context.filter_candidates):
                    # A group stays when any of its rows passes the query's other joins.
                    rows, other, restriction = keep(_members(a, groups), _members(b, right_groups))
                    return _kept_groups(a, groups, rows), _kept_groups(b, right_groups, other), restriction
                context["candidate_filter"] = keep_groups
        if tie_break:
            context["tie_break"] = True
        if candidates is not None:
            # Candidate blocks exist in the sparse matcher only.
            matcher = build_sparse_block_mapping
            context["candidates"] = lambda a, b: candidates(left.name, right.name, a, b)
            if pool:
                context["upcoming"] = lambda prompts: started.update(
                    {prompt: pool.submit(model_call, prompt) for prompt in prompts})
        audit = matcher(*inputs, left.name + "_rownum", right.name + "_rownum",
                              trace["left_fields"], trace["right_fields"], definition, run, call,
                              cardinality=cardinality, unassessed=unassessed, progress=report_progress,
                              batch_size=batch_size,
                              max_output_tokens=max_output_tokens, context_tokens=context_tokens,
                              request_started=request_started, **context)
        target = Path(publication_dir or bucket) / trace["mapping_file"]
        with (run / "matches.csv").open(newline="", encoding="utf-8") as src, target.open("w", newline="", encoding="utf-8") as dst:
            matches = list(csv.DictReader(src))
            if groups:
                matches = [{**row, "idA": member} for row in matches for member in groups[row["idA"]]]
            if right_groups:
                # shortcut: one match decision becomes a row per pair of member rows, each with the
                # decision's probability, and Explain SQL takes rows as independent: an answer row
                # resting on several of them (DISTINCT, EXISTS) gets a probability above the
                # decision's. The left groups did this already, on fewer rows.
                matches = [{**row, "idB": member} for row in matches for member in right_groups[row["idB"]]]
            mapping_rows = [
                {**row, rownum_column: f"{mapping_table}_{index}"}
                for index, row in enumerate(matches, start=1)
            ]
            writer = csv.DictWriter(dst, fieldnames=["idA", "idB", rownum_column, PROBABILITY_COLUMN], delimiter=delimiter)
            writer.writeheader()
            writer.writerows(mapping_rows)
        # The selected equality is replaced. Other ON conditions, filters, grouping, ordering, and limits remain.
        # SELECT * becomes SELECT r.*, c.* so mapping columns do not leak into the answer.
        # PostgreSQL folds unquoted idA/idB to ida/idb; CSV headers retain case.
        replacement = exp.EQ(this=exp.column(right.name + "_rownum", table=right.alias_or_name),
                             expression=exp.column("idB", table=mapping_table, quoted=True))
        replaced.replace(replacement)
        # A LEFT JOIN stays one: a left row with no match keeps its row, with NULLs.
        bridge = exp.Join(this=exp.Table(this=exp.to_identifier(mapping_table)),
                          on=exp.EQ(this=exp.column(left.name + "_rownum", table=left.alias_or_name),
                                    expression=exp.column("idA", table=mapping_table, quoted=True)),
                          **({"side": "LEFT"} if _is_left_join(join) else {"kind": "INNER"}))
        tree.set("joins", [bridge, join])
        trace.update(status="complete", rewritten_sql=tree.sql(dialect="postgres"), audit=audit,
                     mapping_csv=target.read_text(), mapping_rows=mapping_rows, accepted_count=audit["accepted_count"])
        (run / "rewrite.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        send("matching_done")
        return {"sql_query": trace["rewritten_sql"], "csv_files": [*csv_files, target.name],
                "trace": trace, "mapping_columns": ["idA", "idB", rownum_column]}
    except Exception as exc:
        trace.update(status="failed", error=str(exc))
        send("matching_failed")
        raise
    finally:
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)


def _publish_semantic_mappings(staging, bucket, filenames):
    """Publish complete files without overwriting others; undo this run on error."""
    published = []
    try:
        for filename in filenames:
            source, target = Path(staging) / filename, Path(bucket) / filename
            # Staging is in the bucket's filesystem. A hard link publishes a
            # complete file atomically and fails if a destination already exists.
            os.link(source, target)
            published.append((source, target))
    except Exception:
        for source, target in reversed(published):
            if target.exists() and source.samefile(target):
                target.unlink()
        raise


def prepare_semantic_joins(sql_query, csv_files, bucket_dir, model_call, *, delimiter=",", event=None,
                           source_backed_columns=None, max_output_tokens=None, source_context=None,
                           llm_tables=None, validate_only=False, context_tokens=None, schema_info=None,
                           match_edge=None, group_by_join_value=False, cardinality="many_to_many",
                           unassessed="fail", candidates=None, tie_break=False, batch_size=None, parallel=1):
    """Rewrite supported inner-join chains, preserving joins backed by real IDs.

    match_edge(left_table, right_table), when given, says which joins to match: the others
    keep their exact join (a join inside one dataset, on its own keys) and can still give
    evidence to the matched ones. None matches every join, as before.
    group_by_join_value: assess the left rows sharing a join value once, and the right rows
    too when their values repeat (off: one assessment per row, as before).
    cardinality ("many_to_many", the default, "many_to_one", "one_to_one") and unassessed
    ("fail", the default, or "unresolved"): see `build_mapping`.
    candidates(left_table, right_table, left_rows, right_rows): the right rows each left row
    is compared with (see `build_sparse_block_mapping`); None compares all pairs, as before.
    tie_break: when the model matches a left row with several right rows and the cardinality
    refuses that, one more call asks it to choose the single row it names (or none). Off: all
    refused, as before.
    batch_size: at most this many left x right rows in one call (see `build_mapping`). A
    model can miss matches in a long list of candidates that still fits its context. None: as
    many as the context holds, as before.
    parallel: with `candidates`, at most this many planned calls at once (`model_call` must
    then be safe to call from several threads). Their answers are read in the planned order, so
    the result is the same. 1: one call after the other, as before.
    """
    def wanted(a, b):
        return ((llm_tables is None or a in llm_tables or b in llm_tables)
                and (match_edge is None or match_edge(a, b)))

    statements = sqlglot.parse(sql_query, read="postgres")
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise ValueError("Semantic rewriting requires one SELECT.")
    tree = statements[0]
    joins = tree.args.get("joins") or []
    source = tree.args.get("from_")
    if (tree.args.get("with_") or len(list(tree.find_all(exp.Select))) != 1
            or source is None or not isinstance(source.this, exp.Table)):
        raise ValueError("Semantic rewriting requires base tables; CTEs/subqueries are unsupported.")
    if not joins:
        return {"sql_query": sql_query, "csv_files": list(csv_files), "mapping_columns": [],
                "trace": {"status": "skipped", "reason": "No joins to rewrite.",
                          "original_sql": sql_query, "rewritten_sql": sql_query, "calls": []}}
    tables = [source.this, *(join.this for join in joins)]
    if (not all(isinstance(table, exp.Table) for table in tables)
            or len(list(tree.find_all(exp.Table))) != len(tables)
            or len({table.name for table in tables}) != len(tables)
            or len({table.alias_or_name for table in tables}) != len(tables)):
        raise ValueError("Semantic rewriting requires distinct base tables and aliases.")
    # Keep the existing two-table trace format for compatibility.
    if len(tables) == 2 and wanted(tables[0].name, tables[1].name):
        if validate_only:
            inspect_semantic_join(sql_query)
            return {"validated": True}
        return _prepare_semantic_pair(sql_query, csv_files, bucket_dir, model_call,
            delimiter=delimiter, event=event, source_backed_columns=source_backed_columns,
            max_output_tokens=max_output_tokens, source_context=source_context,
            context_tokens=context_tokens, schema_info=schema_info,
            group_by_join_value=group_by_join_value, cardinality=cardinality, unassessed=unassessed,
            candidates=candidates, tie_break=tie_break, batch_size=batch_size, parallel=parallel)
    if any(not c.table and c.name.lower() in {"ida", "idb"} for c in tree.find_all(exp.Column)):
        raise ValueError("Qualify idA/idB columns before semantic rewriting.")
    aliases = {tables[0].alias_or_name: tables[0]}
    edges = []
    # Validate every edge before making model requests or publishing mappings.
    for join in joins:
        right = join.this
        on = join.args.get("on") or exp.Null()
        equalities = _prefer_columns([node for node in on.find_all(exp.EQ)
                                      if right.alias_or_name in _side_owners(node)
                                      and any(alias in aliases for alias in _side_owners(node))])
        if len(equalities) == 1:
            left = aliases[next(alias for alias in _side_owners(equalities[0]) if alias in aliases)]
            is_wanted = wanted(left.name, right.name)
        else:
            # No single equality: wanted if wanted with any earlier table its ON reads.
            is_wanted = any(wanted(aliases[column.table].name, right.name)
                            for column in on.find_all(exp.Column) if column.table in aliases)
        if not is_wanted:
            # Kept as written (an OR, no ON at all); it only has to read tables already joined.
            if any(column.table and column.table not in {*aliases, right.alias_or_name}
                   for column in on.find_all(exp.Column)):
                raise ValueError("A join predicate references a table that is not yet available.")
            if len(equalities) == 1:
                edges.append((join, equalities[0], left, right, None))  # evidence only
            aliases[right.alias_or_name] = right
            continue
        if len(equalities) != 1:
            raise ValueError("Each semantic join requires one qualified equality to an earlier table.")
        equality = equalities[0]
        left_alias = next(alias for alias in _side_owners(equality) if alias in aliases)
        left = aliases[left_alias]
        if any(column.table and column.table not in {*aliases, right.alias_or_name}
               for column in join.args["on"].find_all(exp.Column)):
            raise ValueError("A join predicate references a table that is not yet available.")
        pair = exp.Select(expressions=[exp.Star()]).from_(left.copy())
        pair.set("joins", [join.copy()])
        inspect_semantic_join(pair.sql(dialect="postgres"))
        # Residual predicates referring to other earlier tables are preserved in
        # the full query, but not passed to the isolated pair matcher.
        pair.args["joins"][0].set("on", equality.copy())
        mapping = left.name + "_" + right.name
        if mapping + ".csv" in csv_files or mapping in {t.alias_or_name for t in tables}:
            raise ValueError(f"Semantic mapping conflicts with source table or alias: {mapping}")
        edges.append((join, equality, left, right, pair))
        aliases[right.alias_or_name] = right
    projections = []
    for item in tree.expressions:
        if isinstance(item, exp.Star):
            if any(item.args.values()):
                raise ValueError("Modified wildcard projections are unsupported in semantic mode.")
            projections.extend(exp.Column(this=exp.Star(), table=exp.to_identifier(t.alias_or_name)) for t in tables)
        else:
            projections.append(item)
    tree.set("expressions", projections)
    if validate_only:
        return {"validated": True}
    traces, rewritten_joins, files, mapping_columns = [], [], list(csv_files), {}
    eligible = [edge for edge in edges if wanted(edge[2].name, edge[3].name)]
    published = False
    active_trace = None

    def aggregate(status="running", current=None):
        items = [*traces, current] if current is not None else traces
        completed = len(traces) + int(current is not None and current["status"] in ("complete", "skipped"))
        snapshot = {"status": status, "original_sql": sql_query, "rewritten_sql": tree.sql(dialect="postgres"),
                "joins": items, "calls": [call for trace in items for call in trace.get("calls", [])],
                "accepted_count": sum(trace.get("accepted_count", 0) for trace in items),
                "mapping_files": list(mapping_columns) if published else [],
                "edge_count": len(eligible), "completed_edges": completed,
                "publication_status": "published" if published else "staged",
                "reason": "All eligible joins preserve source identifiers." if status == "skipped" else ""}
        if current is not None:
            counters = {key: current[key] for key in ("total_requests", "completed_requests", "planned_requests",
                        "left_row_count", "right_row_count") if key in current}
            snapshot.update(counters)
            snapshot.update(progress_scope="edge", current_edge={"index": len(traces) + 1,
                "left_table": current["left_table"], "right_table": current["right_table"],
                "status": current["status"], **counters})
        else:
            snapshot.update(progress_scope="query",
                total_requests=sum(trace.get("total_requests", 0) for trace in items),
                completed_requests=sum(trace.get("completed_requests", 0) for trace in items),
                planned_requests=sum(trace.get("planned_requests", 0) for trace in items))
        return snapshot

    # Capture the original query relationships before any equality is rewritten.
    contexts = {id(join): _query_matching_context(tree, edges, left, right, bucket_dir,
                    delimiter, source_backed_columns, llm_tables, schema_info)
                for join, _, left, right, _ in edges} if len(joins) >= 2 else {}
    with tempfile.TemporaryDirectory(prefix="semantic_staging_", dir=bucket_dir) as staging:
        try:
            edge_map = {id(join): (equality, left, right, pair) for join, equality, left, right, pair in edges}
            for join in joins:
                if id(join) not in edge_map:
                    rewritten_joins.append(join)
                    continue
                equality, left, right, pair = edge_map[id(join)]
                if not wanted(left.name, right.name):
                    rewritten_joins.append(join)
                    continue

                def relay(kind, payload):
                    nonlocal active_trace
                    current = payload["semantic_matching"]
                    active_trace = current
                    snapshot = aggregate("failed" if current["status"] == "failed" else "running", current)
                    if current.get("error"):
                        snapshot["error"] = current["error"]
                    if event:
                        # Completing an edge does not complete the query or publish files.
                        forwarded = "matching_progress" if kind in ("matching_done", "matching_skipped") else kind
                        event(forwarded, {"semantic_matching": snapshot})

                prepared = _prepare_semantic_pair(pair.sql(dialect="postgres"), files, bucket_dir, model_call,
                    delimiter=delimiter, event=relay, source_backed_columns=source_backed_columns,
                    max_output_tokens=max_output_tokens, source_context=source_context,
                    matching_context=contexts.get(id(join)), context_tokens=context_tokens,
                    schema_info=schema_info, publication_dir=staging,
                    group_by_join_value=group_by_join_value, cardinality=cardinality, unassessed=unassessed,
                    candidates=candidates, tie_break=tie_break, batch_size=batch_size, parallel=parallel)
                trace = prepared["trace"]
                traces.append(trace)
                active_trace = None
                files = prepared["csv_files"]
                if trace["status"] == "skipped":
                    rewritten_joins.append(join)
                    continue
                pair_tree = sqlglot.parse_one(prepared["sql_query"], read="postgres")
                bridge, mapped_join = pair_tree.args["joins"]
                equality.replace(mapped_join.args["on"].copy())
                rewritten_joins.extend([bridge, join])
                mapping_columns[trace["mapping_file"]] = prepared["mapping_columns"]
            tree.set("joins", rewritten_joins)
            _publish_semantic_mappings(staging, bucket_dir, mapping_columns)
            published = True
        except Exception as exc:
            if event:
                failed = aggregate("failed", active_trace)
                failed.update(error=str(exc), publication_status="rolled_back")
                event("matching_failed", {"semantic_matching": failed})
            raise
    trace = aggregate("complete" if mapping_columns else "skipped")
    if event:
        event("matching_done" if mapping_columns else "matching_skipped", {"semantic_matching": trace})
    return {"sql_query": tree.sql(dialect="postgres"), "csv_files": files, "trace": trace,
            "mapping_columns": [], "mapping_columns_by_file": mapping_columns}


def validate_semantic_query(sql_query):
    """Validate query shape before extraction without reading data or invoking a model."""
    prepare_semantic_joins(sql_query, [], "", None, validate_only=True)
