"""The semantic join rewriter on the query shapes an LLM query writer gives: LEFT JOIN, and a
join side that is an expression over one table (casts, concatenations, lower)."""
import csv
import json

import pytest
import sqlglot

from gateway_provenance.matching.semantic_join_pipeline import (
    MAX_EVIDENCE, join_match_definition, prepare_semantic_joins, validate_semantic_query)

ACCEPTED = [
    # A LEFT JOIN keeps the left rows that match nothing (a country with no movie).
    "SELECT c.country, COUNT(m.movie_id) FROM circuits AS c LEFT JOIN countries AS co "
    "ON c.country = co.name GROUP BY c.country",
    "SELECT c.country FROM circuits AS c LEFT OUTER JOIN countries AS co ON c.country = co.name",
    # Expression sides, each over one table.
    "SELECT d.forename FROM drivers AS d JOIN people AS p ON (d.forename || ' ' || d.surname) = p.name",
    "SELECT d.forename FROM drivers AS d JOIN people AS p ON CONCAT(d.forename, ' ', d.surname) = p.name",
    "SELECT d.forename FROM drivers AS d JOIN people AS p "
    "ON LOWER(CONCAT_WS(' ', d.forename, d.surname)) = LOWER(p.name)",
    'SELECT c."country" FROM "circuits" AS c INNER JOIN "countries" AS co '
    'ON CAST(c."country" AS TEXT) = CAST(co."name" AS TEXT)',
    # A chain: the first join is an expression in a LEFT JOIN, the next ones are ids.
    "SELECT c.country, COUNT(DISTINCT m.movie_id) FROM circuits AS c "
    "LEFT JOIN countries AS co ON CAST(c.country AS TEXT) = CAST(co.name AS TEXT) "
    "LEFT JOIN movie_countries AS mc ON co.country_id = mc.country_id "
    "LEFT JOIN movies AS m ON mc.movie_id = m.movie_id GROUP BY c.country",
]

REFUSED = [
    "SELECT * FROM circuits AS c RIGHT JOIN countries AS co ON c.country = co.name",
    "SELECT * FROM circuits AS c FULL OUTER JOIN countries AS co ON c.country = co.name",
    "SELECT * FROM circuits AS c JOIN countries AS co ON c.country = co.name OR c.name = co.name",
    # Both sides of the equality mix the two tables: no side belongs to one table.
    "SELECT * FROM circuits AS c JOIN countries AS co ON c.country || co.code = co.name || c.code",
]


@pytest.mark.parametrize("sql", ACCEPTED)
def test_the_query_writers_join_shapes_are_accepted(sql):
    validate_semantic_query(sql)


@pytest.mark.parametrize("sql", REFUSED)
def test_joins_the_rewrite_cannot_keep_are_refused(sql):
    with pytest.raises(ValueError):
        validate_semantic_query(sql)


@pytest.mark.parametrize("on", [
    "c.country = co.name AND LOWER(c.code) = LOWER(co.code)",
    "LOWER(c.code) = LOWER(co.code) AND c.country = co.name",
])
def test_a_plain_column_equality_is_still_the_one_matched(tmp_path, on):
    """As before expression sides were accepted: the other equality stays an exact condition."""
    _write(tmp_path / "circuits.csv", [{"circuits_rownum": "c1", "country": "UK", "code": "gb"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United Kingdom", "code": "GB"}])
    model = lambda prompt: json.dumps({"decisions": [
        {"left_ref": "l0", "right_ref": "r0", "reason": "same country", "decision": "match"}]})

    prepared = prepare_semantic_joins(f"SELECT c.country FROM circuits AS c JOIN countries AS co ON {on}",
                                      ["circuits.csv", "countries.csv"], str(tmp_path), model)

    on_sql = sqlglot.parse_one(prepared["sql_query"]).args["joins"][1].args["on"].sql()
    assert "LOWER(c.code) = LOWER(co.code)" in on_sql and "c.country" not in on_sql


def test_an_expression_side_finds_its_relationship_description():
    tree = sqlglot.parse_one("SELECT * FROM drivers AS d JOIN people AS p ON (d.forename || ' ' || d.surname) = p.name")
    left, right = tree.args["from_"].this, tree.args["joins"][0].this
    info = {"drivers": {"relationship_descriptions": {"forename || ' ' || surname": {
        "target": "people.name", "kind": "identity", "description": "The same person."}}}}
    definition = join_match_definition(left, right, tree.args["joins"][0].args["on"], info)
    assert definition.startswith("Relationship type: identity.")
    assert "The same person." in definition


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fake_model(prompt):
    """Matches a driver to the person whose name is the driver's full name."""
    left = json.loads(prompt.split("LEFT ROWS\n", 1)[1].split("\n\nRIGHT ROWS\n", 1)[0])
    right = json.loads(prompt.split("\n\nRIGHT ROWS\n", 1)[1])
    decisions = []
    for lref, row in left.items():
        name = f"{row['forename']} {row['surname']}"
        partner = next((rref for rref, r in right.items() if r["name"] == name), None)
        decisions.append({"left_ref": lref, "right_ref": partner, "reason": "same name" if partner else "no one",
                          "decision": "match" if partner else "unmatch"})
    return json.dumps({"decisions": decisions})


def test_a_left_join_on_an_expression_is_rewritten_through_the_mapping(tmp_path):
    _write(tmp_path / "drivers.csv", [
        {"drivers_rownum": "d1", "forename": "Lewis", "surname": "Hamilton"},
        {"drivers_rownum": "d2", "forename": "Ben", "surname": "Pon"}])
    _write(tmp_path / "people.csv", [
        {"people_rownum": "p1", "name": "Lewis Hamilton"},
        {"people_rownum": "p2", "name": "Mark Webber"}])
    sql = ("SELECT d.forename, p.name FROM drivers AS d LEFT JOIN people AS p "
           "ON (d.forename || ' ' || d.surname) = p.name")

    prepared = prepare_semantic_joins(sql, ["drivers.csv", "people.csv"], str(tmp_path), _fake_model)

    joins = sqlglot.parse_one(prepared["sql_query"]).args["joins"]
    # Both joins stay LEFT: Ben Pon keeps his row, with no person.
    assert [j.args.get("side") for j in joins] == ["LEFT", "LEFT"]
    assert joins[0].this.name == "drivers_people"
    assert joins[0].args["on"].sql().replace('"', "") == "d.drivers_rownum = drivers_people.idA"
    assert joins[1].args["on"].sql().replace('"', "") == "p.people_rownum = drivers_people.idB"
    with (tmp_path / "drivers_people.csv").open(encoding="utf-8") as f:
        mapping = list(csv.DictReader(f))
    assert [(r["idA"], r["idB"]) for r in mapping] == [("d1", "p1")]


def test_only_the_joins_the_caller_asks_for_are_matched(tmp_path):
    """A join inside one dataset (on its own keys) stays exact; the join between the two
    datasets goes through a mapping."""
    _write(tmp_path / "f1__circuits.csv", [{"f1__circuits_rownum": "c1", "country": "UK"}])
    _write(tmp_path / "wiki__countries.csv", [{"wiki__countries_rownum": "k1", "name": "United Kingdom", "country_id": "Q145"}])
    _write(tmp_path / "wiki__movie_countries.csv", [{"wiki__movie_countries_rownum": "m1", "movie_id": "Q1", "country_id": "Q145"}])
    calls = []

    def model(prompt):
        calls.append(prompt)
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same country", "decision": "match"}]})

    sql = ("SELECT c.country, COUNT(mc.movie_id) FROM f1__circuits AS c "
           "LEFT JOIN wiki__countries AS co ON c.country = co.name "
           "LEFT JOIN wiki__movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")
    prepared = prepare_semantic_joins(
        sql, ["f1__circuits.csv", "wiki__countries.csv", "wiki__movie_countries.csv"], str(tmp_path), model,
        match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0])

    joins = sqlglot.parse_one(prepared["sql_query"]).args["joins"]
    assert [j.this.name for j in joins] == ["f1__circuits_wiki__countries", "wiki__countries", "wiki__movie_countries"]
    assert joins[2].args["on"].sql() == "co.country_id = mc.country_id"
    assert len(calls) == 1


def test_rows_sharing_a_join_value_are_assessed_once_and_all_get_the_match(tmp_path):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "name": "Watkins Glen", "country": "USA"},
        {"circuits_rownum": "c2", "name": "Indianapolis", "country": "USA"},
        {"circuits_rownum": "c3", "name": "Silverstone", "country": "UK"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "name": "United States"},
        {"countries_rownum": "k2", "name": "United Kingdom"}])
    spelled = {"USA": "United States", "UK": "United Kingdom"}
    seen = []

    def model(prompt):
        left = json.loads(prompt.split("LEFT ROWS\n", 1)[1].split("\n\nRIGHT ROWS\n", 1)[0])
        right = json.loads(prompt.split("\n\nRIGHT ROWS\n", 1)[1])
        seen.extend(left.values())
        return json.dumps({"decisions": [
            {"left_ref": lref, "right_ref": next(r for r, row in right.items() if row["name"] == spelled[l["country"]]),
             "reason": "same country", "decision": "match"} for lref, l in left.items()]})

    prepare_semantic_joins("SELECT c.name FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                           ["circuits.csv", "countries.csv"], str(tmp_path), model, group_by_join_value=True)

    # "USA" once, with only what its circuits share; "UK" keeps its whole row.
    assert sorted(seen, key=lambda r: r["country"]) == [
        {"name": "Silverstone", "country": "UK"}, {"name": "", "country": "USA"}]
    with (tmp_path / "circuits_countries.csv").open(encoding="utf-8") as f:
        assert sorted((r["idA"], r["idB"]) for r in csv.DictReader(f)) == [("c1", "k1"), ("c2", "k1"), ("c3", "k2")]


def _rows_of(prompt):
    left = json.loads(prompt.split("LEFT ROWS\n", 1)[1].split("\n\nRIGHT ROWS\n", 1)[0])
    right = json.loads(prompt.split("\n\nRIGHT ROWS\n", 1)[1])
    return left, right


def _places(tmp_path):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "USA"},
        {"circuits_rownum": "c2", "country": "US"},
        {"circuits_rownum": "c3", "country": "Georgia"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "name": "United States"},
        {"countries_rownum": "k2", "name": "Georgia (country)"},
        {"countries_rownum": "k3", "name": "Georgia (US state)"}])


def test_many_to_one_refuses_a_value_naming_several_rows_but_lets_values_share_a_row(tmp_path):
    _places(tmp_path)
    partners = {"USA": ["United States"], "US": ["United States"], "Georgia": ["Georgia (country)", "Georgia (US state)"]}

    def model(prompt):
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [
            {"left_ref": lref, "right_ref": rref, "reason": "same place", "decision": "match"}
            for lref, l in left.items() for rref, r in right.items() if r["name"] in partners[l["country"]]]})

    prepared = prepare_semantic_joins("SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                                      ["circuits.csv", "countries.csv"], str(tmp_path), model, cardinality="many_to_one")

    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == [("c1", "k1"), ("c2", "k1")]
    refused = [d for d in prepared["trace"]["audit"]["decisions"] if d["disposition"] == "cardinality_conflict"]
    assert len(refused) == 2


def _skips_the_second_row(prompt):
    left, right = _rows_of(prompt)
    first = next(iter(left))
    return json.dumps({"decisions": [{"left_ref": first, "right_ref": next(iter(right)), "reason": "same", "decision": "match"}]})


def test_a_row_still_skipped_after_the_retry_fails_the_run_by_default(tmp_path):
    _places(tmp_path)
    with pytest.raises(ValueError, match="after one retry"):
        prepare_semantic_joins("SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                               ["circuits.csv", "countries.csv"], str(tmp_path), _skips_the_second_row)


def test_a_row_still_skipped_after_the_retry_can_be_unresolved(tmp_path):
    _places(tmp_path)
    prepared = prepare_semantic_joins("SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                                      ["circuits.csv", "countries.csv"], str(tmp_path), _skips_the_second_row,
                                      unassessed="unresolved")

    assert [r["idA"] for r in prepared["trace"]["mapping_rows"]] == ["c1"]
    statuses = {a["left_ref"]: a["status"] for request in prepared["trace"]["audit"]["requests"]
                for a in request.get("assessments") or []}
    assert statuses == {"l0": "selected", "l1": "unresolved", "l2": "unresolved"}


def test_the_unresolved_policy_also_holds_in_a_chain_of_joins(tmp_path):
    """Three tables: the matched join goes through the sparse block matcher."""
    _write(tmp_path / "f1__circuits.csv", [
        {"f1__circuits_rownum": "c1", "country": "USA"}, {"f1__circuits_rownum": "c2", "country": "UK"}])
    _write(tmp_path / "wiki__countries.csv", [{"wiki__countries_rownum": "k1", "name": "United States", "country_id": "Q30"}])
    _write(tmp_path / "wiki__movie_countries.csv", [{"wiki__movie_countries_rownum": "m1", "movie_id": "Q1", "country_id": "Q30"}])
    sql = ("SELECT c.country, COUNT(mc.movie_id) FROM f1__circuits AS c "
           "LEFT JOIN wiki__countries AS co ON c.country = co.name "
           "LEFT JOIN wiki__movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")

    prepared = prepare_semantic_joins(
        sql, ["f1__circuits.csv", "wiki__countries.csv", "wiki__movie_countries.csv"], str(tmp_path),
        _skips_the_second_row, match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0],
        unassessed="unresolved", cardinality="many_to_one")

    edge = prepared["trace"]["joins"][0]
    assert [r["idA"] for r in edge["mapping_rows"]] == ["c1"]
    assert edge["audit"]["requests"][-1]["assessments"][-1]["status"] == "unresolved"


def test_each_left_row_is_compared_with_its_own_candidates_only(tmp_path):
    _write(tmp_path / "drivers.csv", [
        {"drivers_rownum": "d1", "forename": "Andy", "surname": "Linden"},
        {"drivers_rownum": "d2", "forename": "Ben", "surname": "Pon"},
        {"drivers_rownum": "d3", "forename": "Lewis", "surname": "Hamilton"}])
    _write(tmp_path / "people.csv", [
        {"people_rownum": "p1", "name": "Andy Linden", "description": "racecar driver"},
        {"people_rownum": "p2", "name": "Andy Linden", "description": "actor"},
        {"people_rownum": "p3", "name": "Mark Webber", "description": "actor"},
        {"people_rownum": "p4", "name": "Lewis Hamilton", "description": "racing driver"}])
    nearest = {"d1": ["p1", "p2"], "d3": ["p4"]}
    asked = []

    def candidates(left_table, right_table, left_rows, right_rows):
        asked.append((left_table, right_table))
        return {row["id"]: nearest.get(row["id"], []) for row in left_rows}

    seen = []

    def model(prompt):
        left, right = _rows_of(prompt)
        seen.append((sorted(l["surname"] for l in left.values()), sorted(r["description"] for r in right.values())))
        return json.dumps({"decisions": [
            {"left_ref": lref, "right_ref": rref, "reason": "same driver", "decision": "match"}
            for lref, l in left.items() for rref, r in right.items()
            if r["name"] == f"{l['forename']} {l['surname']}" and "driver" in r["description"]]})

    prepared = prepare_semantic_joins(
        "SELECT d.surname FROM drivers AS d JOIN people AS p ON (d.forename || ' ' || d.surname) = p.name",
        ["drivers.csv", "people.csv"], str(tmp_path), model, candidates=candidates)

    assert asked == [("drivers", "people")]
    # One call: Linden and Hamilton with their candidates; Pon has none and is not asked about.
    assert seen == [(["Hamilton", "Linden"], ["actor", "racecar driver", "racing driver"])]
    assert prepared["trace"]["audit"]["no_candidate"] == ["d2"]
    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == [("d1", "p1"), ("d3", "p4")]


TYPED = {
    "circuits": {"semantic_types": {"country": "country name", "name": "circuit name", "circuitId": "country name"},
                 "descriptions": {"country": "The country of the circuit."}},
    "countries": {"semantic_types": {"name": "country name", "country_id": "country name"},
                  "descriptions": {"name": "The name of the country."}},
    "drivers": {"semantic_types": {"forename": "person name", "surname": "person name", "nationality": "nationality"}},
    "people": {"semantic_types": {"name": "person name"}},
}


def _definition(sql, info=TYPED):
    tree = sqlglot.parse_one(sql)
    join = tree.args["joins"][0]
    return join_match_definition(tree.args["from_"].this, join.this, join.args["on"], info)


@pytest.mark.parametrize("on", ["c.country = co.name", "co.name = c.country", "CAST(c.country AS TEXT) = co.name"])
def test_two_sides_of_one_semantic_type_are_an_identity(on):
    definition = _definition(f"SELECT 1 FROM circuits AS c JOIN countries AS co ON {on}")
    assert definition.startswith("Relationship type: identity.")
    # The left table's side first, each with its description.
    assert "circuits.country (The country of the circuit) against countries.name (The name of the country)" in definition


def test_a_concatenation_of_columns_of_one_type_has_that_type():
    definition = _definition("SELECT 1 FROM drivers AS d JOIN people AS p ON (d.forename || ' ' || d.surname) = p.name")
    assert definition.startswith("Relationship type: identity.")
    assert "drivers.forename || ' ' || surname against people.name" in definition


@pytest.mark.parametrize("on", [
    "c.name = co.name",                                 # circuit name against country name
    "(d.forename || ' ' || d.nationality) = p.name",    # columns of two types
    "c.circuitId = co.country_id",                      # identifiers: a key names nothing
    "c.lat = co.name",                                  # no type
])
def test_anything_else_stays_an_association(on):
    table = "drivers AS d JOIN people AS p" if "d." in on else "circuits AS c JOIN countries AS co"
    assert _definition(f"SELECT 1 FROM {table} ON {on}").startswith("Relationship type: association.")


def test_a_written_relationship_description_wins_over_types():
    info = {**TYPED, "circuits": {**TYPED["circuits"], "relationship_descriptions": {"country": {
        "target": "countries.name", "kind": "association", "description": "Where the circuit is."}}}}
    definition = _definition("SELECT 1 FROM circuits AS c JOIN countries AS co ON c.country = co.name", info)
    assert definition.startswith("Relationship type: association.") and "Where the circuit is." in definition


def test_a_candidate_linked_to_many_rows_gets_a_capped_evidence_list(tmp_path):
    """A country linked to every one of its movies must not blow the prompt budget alone."""
    _write(tmp_path / "f1__circuits.csv", [{"f1__circuits_rownum": "c1", "country": "USA"}])
    _write(tmp_path / "wiki__countries.csv", [{"wiki__countries_rownum": "k1", "name": "United States", "country_id": "Q30"}])
    _write(tmp_path / "wiki__movie_countries.csv", [
        {"wiki__movie_countries_rownum": f"m{i}", "movie_id": f"Q{i}", "country_id": "Q30"} for i in range(100)])
    sql = ("SELECT c.country, COUNT(mc.movie_id) FROM f1__circuits AS c "
           "JOIN wiki__countries AS co ON c.country = co.name "
           "JOIN wiki__movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [{"left_ref": l, "right_ref": r, "reason": "same", "decision": "match"}
                                         for l in left for r in right]})

    prepare_semantic_joins(
        sql, ["f1__circuits.csv", "wiki__countries.csv", "wiki__movie_countries.csv"], str(tmp_path), model,
        match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0],
        source_backed_columns={"wiki__countries": ["country_id"], "wiki__movie_countries": ["country_id"]})

    assert "truncated" in prompts[0]
    assert prompts[0].count('"linked_from":') == MAX_EVIDENCE


def _two_dutch_rows(tmp_path):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "Netherlands"}, {"circuits_rownum": "c2", "country": "USA"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "name": "Kingdom of the Netherlands"},
        {"countries_rownum": "k2", "name": "Netherlands"},
        {"countries_rownum": "k3", "name": "United States"}])


def _accepts_every_plausible_row(tie_choice):
    """Matches Netherlands with both Dutch rows; the tie-break answers with the row named
    `tie_choice` (None: cannot tell)."""
    partners = {"Netherlands": {"Kingdom of the Netherlands", "Netherlands"}, "USA": {"United States"}}

    def model(prompt):
        if "A left row names at most one right row" in prompt:
            right = json.loads(prompt.split("RIGHT ROWS\n", 1)[1].split("\n\nAnswer with JSON", 1)[0])
            choice = next((ref for ref, row in right.items() if row["name"] == tie_choice), None)
            return json.dumps({"choice": choice, "reason": "the country itself"})
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [
            {"left_ref": l, "right_ref": r, "reason": "same country", "decision": "match"}
            for l, lrow in left.items() for r, rrow in right.items() if rrow["name"] in partners[lrow["country"]]]})
    return model


@pytest.mark.parametrize("tie_break, choice, expected, dispositions", [
    # Not the row with the same name: the model chooses (here the kingdom, to show it).
    (True, "Kingdom of the Netherlands", [("c1", "k1"), ("c2", "k3")], ["match", "match", "tie_break_dropped"]),
    (True, None, [("c2", "k3")], ["cardinality_conflict", "cardinality_conflict", "match"]),
    (False, "Netherlands", [("c2", "k3")], ["cardinality_conflict", "cardinality_conflict", "match"]),
])
def test_a_value_matched_to_several_rows_is_settled_by_one_more_question(tmp_path, tie_break, choice, expected, dispositions):
    _two_dutch_rows(tmp_path)
    prepared = prepare_semantic_joins("SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                                      ["circuits.csv", "countries.csv"], str(tmp_path), _accepts_every_plausible_row(choice),
                                      cardinality="many_to_one", tie_break=tie_break)

    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == expected
    assert sorted(d["disposition"] for d in prepared["trace"]["audit"]["decisions"]) == dispositions
    assert len(prepared["trace"]["audit"].get("tie_breaks", [])) == (1 if tie_break else 0)



# L14: a join the caller does not want matched (an exact one) is not validated as a semantic edge.

def test_a_non_semantic_join_with_an_or_is_kept_verbatim(tmp_path):
    """Only edges the caller wants are rewritten; an exact join with an OR stays as written."""
    _write(tmp_path / "ds1__drivers.csv", [{"ds1__drivers_rownum": "d1", "forename": "Lewis"}])
    _write(tmp_path / "ds2__people.csv", [{"ds2__people_rownum": "p1", "name": "Lewis", "person_id": "P1"}])
    _write(tmp_path / "ds2__movie_cast.csv", [{"ds2__movie_cast_rownum": "mc1", "person_id": "P1", "movie_id": "M1"}])
    _write(tmp_path / "ds2__directors.csv", [{"ds2__directors_rownum": "md1", "person_id": "P1", "movie_id": "M1"}])
    _write(tmp_path / "ds2__movies.csv", [{"ds2__movies_rownum": "m1", "movie_id": "M1", "title": "Rush"}])

    def model(prompt):
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same name", "decision": "match"}]})

    sql = ("SELECT d.forename FROM ds1__drivers AS d "
           "JOIN ds2__people AS p ON d.forename = p.name "
           "JOIN ds2__movie_cast AS mc ON mc.person_id = p.person_id "
           "JOIN ds2__directors AS md ON md.person_id = p.person_id "
           "JOIN ds2__movies AS m ON m.movie_id = mc.movie_id OR m.movie_id = md.movie_id")
    prepared = prepare_semantic_joins(
        sql,
        ["ds1__drivers.csv", "ds2__people.csv", "ds2__movie_cast.csv", "ds2__directors.csv", "ds2__movies.csv"],
        str(tmp_path), model, match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0])

    joins = sqlglot.parse_one(prepared["sql_query"]).args["joins"]
    assert any(j.this.name == "ds1__drivers_ds2__people" for j in joins)
    or_join = next(j for j in joins if j.this.alias_or_name == "m")
    assert "OR" in or_join.args["on"].sql()


def test_a_wanted_join_with_an_or_is_still_refused():
    """A semantic edge must have exactly one equality; an OR on a wanted edge is still refused."""
    with pytest.raises(ValueError, match="Each semantic join requires one qualified equality to an earlier table."):
        prepare_semantic_joins(
            "SELECT d.forename FROM ds1__drivers AS d "
            "JOIN ds2__people AS p ON d.forename = p.name OR d.surname = p.name "
            "JOIN ds2__movies AS m ON m.director_id = p.person_id",
            [], "", None, validate_only=True,
            match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0])



def test_a_non_semantic_join_without_on_is_kept_and_not_a_crash():
    """An exact join with no ON (CROSS JOIN) is not a semantic edge: kept, no AttributeError."""
    assert prepare_semantic_joins(
        "SELECT d.forename FROM ds1__drivers AS d "
        "JOIN ds2__people AS p ON d.forename = p.name "
        "CROSS JOIN ds2__genres AS g",
        [], "", None, validate_only=True,
        match_edge=lambda a, b: a.split("__")[0] != b.split("__")[0]) == {"validated": True}

# L11, L12: rows from model memory for any domain, without the demo gateway.

from gateway_provenance.explanation.row_probability import resolve_row_probabilities
from gateway_provenance.llm.internal_knowledge import assess_internal_rows, generate_internal_rows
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
    assert "REMINDER" in prompts[1]
    rating = assess_internal_rows("How long is each circuit?", rows, model, generation_prompt=prompt)
    assert [a["level"] for a in rating["row_assessments"]] == ["high", "low"]

    leaf = {"table_name": "lengths", "pipeline": "llm-internal", "parsed_output": [
        {"row_id": f"lengths_{r['id']}", "values": r,
         "confidence_annotations": [{"type": "llm_row_confidence", **a}]}
        for r, a in zip(rows, rating["row_assessments"])]}
    assert [s["probability"] for s in resolve_row_probabilities([leaf]).values()] == [0.9, 0.3]


def test_an_unreadable_answer_gives_no_rows_and_no_rating():
    rows, _ = generate_internal_rows("q", "movies", ["title"], lambda prompt: "no idea")
    assert rows == []
    rating = assess_internal_rows("q", [{"id": 1, "title": "Jaws"}], lambda prompt: "{}")
    assert rating["level"] == "unknown" and rating["row_assessments"] == []


# L15: a LEFT JOIN edge gives evidence but does not cut candidates

def test_a_left_joined_table_does_not_cut_the_candidates(tmp_path):
    """A target edge plus two LEFT JOINs from the right table: a right row present in
    only one of the two left-joined tables must still be a candidate."""
    _write(tmp_path / "drivers.csv", [{"drivers_rownum": "d1", "forename": "Lewis"}])
    _write(tmp_path / "people.csv", [{"people_rownum": "p1", "name": "Lewis", "person_id": "P1"}])
    _write(tmp_path / "movie_cast.csv", [{"movie_cast_rownum": "mc1", "person_id": "P1", "movie_id": "M1"}])
    _write(tmp_path / "directors.csv", [{"directors_rownum": "md1", "person_id": "P2", "movie_id": "M2"}])

    def model(prompt):
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same name", "decision": "match"}]})

    sql = ("SELECT d.forename FROM drivers AS d "
           "JOIN people AS p ON d.forename = p.name "
           "LEFT JOIN movie_cast AS c ON c.person_id = p.person_id "
           "LEFT JOIN directors AS dr ON dr.person_id = p.person_id")
    prepared = prepare_semantic_joins(
        sql,
        ["drivers.csv", "people.csv", "movie_cast.csv", "directors.csv"],
        str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"drivers", "people"},
        source_backed_columns={"people": ["person_id"], "movie_cast": ["person_id"], "directors": ["person_id"]})

    restriction = prepared["trace"]["joins"][0]["audit"]["candidate_restriction"]
    assert restriction["left_after"] == 1
    assert restriction["right_after"] == 1
    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["joins"][0]["mapping_rows"]) == [("d1", "p1")]


def test_an_inner_joined_table_still_cuts_the_candidates(tmp_path):
    """Same shape with plain JOINs: the right row present in only one table is removed."""
    _write(tmp_path / "drivers.csv", [{"drivers_rownum": "d1", "forename": "Lewis"}])
    _write(tmp_path / "people.csv", [{"people_rownum": "p1", "name": "Lewis", "person_id": "P1"}])
    _write(tmp_path / "movie_cast.csv", [{"movie_cast_rownum": "mc1", "person_id": "P1", "movie_id": "M1"}])
    _write(tmp_path / "directors.csv", [{"directors_rownum": "md1", "person_id": "P2", "movie_id": "M2"}])

    def model(prompt):
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same name", "decision": "match"}]})

    sql = ("SELECT d.forename FROM drivers AS d "
           "JOIN people AS p ON d.forename = p.name "
           "JOIN movie_cast AS c ON c.person_id = p.person_id "
           "JOIN directors AS dr ON dr.person_id = p.person_id")
    prepared = prepare_semantic_joins(
        sql,
        ["drivers.csv", "people.csv", "movie_cast.csv", "directors.csv"],
        str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"drivers", "people"},
        source_backed_columns={"people": ["person_id"], "movie_cast": ["person_id"], "directors": ["person_id"]})

    restriction = prepared["trace"]["joins"][0]["audit"]["candidate_restriction"]
    assert restriction["left_after"] == 1
    assert restriction["right_after"] == 0
    assert prepared["trace"]["joins"][0]["mapping_rows"] == []
