"""The semantic join rewriter on the query shapes an LLM query writer gives: LEFT JOIN, and a
join side that is an expression over one table (casts, concatenations, lower)."""
import csv
import json
import threading
import time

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
    # A LEFT JOIN with another ON condition: the rewrite cannot keep its meaning.
    "SELECT * FROM circuits AS c LEFT JOIN countries AS co ON c.country = co.name AND co.code = 'GB'",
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


def _write(path, rows, delimiter=","):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def _rows_of(prompt):
    left = json.loads(prompt.split("LEFT ROWS\n", 1)[1].split("\n\nRIGHT ROWS\n", 1)[0])
    right = json.loads(prompt.split("\n\nRIGHT ROWS\n", 1)[1])
    return left, right


def _fake_model(prompt):
    """Matches a driver to the person whose name is the driver's full name."""
    left, right = _rows_of(prompt)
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
    _write(tmp_path / "circuits.csv", [{"circuits_rownum": "c1", "country": "UK"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United Kingdom", "country_id": "Q145"}])
    _write(tmp_path / "movie_countries.csv", [{"movie_countries_rownum": "m1", "movie_id": "Q1", "country_id": "Q145"}])
    calls = []

    def model(prompt):
        calls.append(prompt)
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same country", "decision": "match"}]})

    sql = ("SELECT c.country, COUNT(mc.movie_id) FROM circuits AS c "
           "LEFT JOIN countries AS co ON c.country = co.name "
           "LEFT JOIN movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")
    prepared = prepare_semantic_joins(
        sql, ["circuits.csv", "countries.csv", "movie_countries.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"circuits", "countries"})

    joins = sqlglot.parse_one(prepared["sql_query"]).args["joins"]
    assert [j.this.name for j in joins] == ["circuits_countries", "countries", "movie_countries"]
    assert joins[2].args["on"].sql() == "co.country_id = mc.country_id"
    assert len(calls) == 1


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


def test_the_prompt_names_the_columns_and_not_the_sql_equality(tmp_path):
    """Shown `CAST(d.nationality AS TEXT) = ...`, a model asked for equal texts and refused
    "British" for "United Kingdom"."""
    _write(tmp_path / "drivers.csv", [{"drivers_rownum": "d1", "nationality": "British"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United Kingdom", "code": "GB"}])
    _write(tmp_path / "movies.csv", [{"movies_rownum": "m1", "title": "Sunshine", "country_code": "GB"}])
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "demonym", "decision": "match"}]})

    prepare_semantic_joins(
        "SELECT m.title FROM drivers AS d JOIN countries AS c ON CAST(d.nationality AS TEXT) = CAST(c.name AS TEXT) "
        "JOIN movies AS m ON c.code = m.country_code",
        ["drivers.csv", "countries.csv", "movies.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"drivers", "countries"},
        source_backed_columns={"countries": ["code"], "movies": ["country_code"]})

    assert "CAST(" not in prompts[0]
    assert "through drivers.nationality and countries.name." in prompts[0]
    assert '"target_columns": ["d.nationality", "c.name"]' in prompts[0]


def test_a_written_relationship_description_wins_over_types():
    info = {**TYPED, "circuits": {**TYPED["circuits"], "relationship_descriptions": {"country": {
        "target": "countries.name", "kind": "association", "description": "Where the circuit is."}}}}
    definition = _definition("SELECT 1 FROM circuits AS c JOIN countries AS co ON c.country = co.name", info)
    assert definition.startswith("Relationship type: association.") and "Where the circuit is." in definition


def test_without_semantic_types_the_definition_is_unchanged():
    info = {"circuits": {"columns": ["country"]}, "countries": {"columns": ["name"]}}
    sql = "SELECT 1 FROM circuits AS c JOIN countries AS co ON c.country = co.name"
    assert _definition(sql, info) == _definition(sql, None)
    assert _definition(sql, info).startswith("Relationship type: association.")


@pytest.mark.parametrize("linked, truncated", [(100, True), (MAX_EVIDENCE, False)])
def test_a_candidate_linked_to_many_rows_gets_a_capped_evidence_list(tmp_path, linked, truncated):
    """A country linked to every one of its movies must not blow the prompt budget alone."""
    _write(tmp_path / "circuits.csv", [{"circuits_rownum": "c1", "country": "USA"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United States", "country_id": "Q30"}])
    _write(tmp_path / "movie_countries.csv", [
        {"movie_countries_rownum": f"m{i}", "movie_id": f"Q{i}", "country_id": "Q30", "title": f"Movie {i}"}
        for i in range(linked)])
    sql = ("SELECT c.country, COUNT(mc.movie_id) FROM circuits AS c "
           "JOIN countries AS co ON c.country = co.name "
           "JOIN movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [{"left_ref": l, "right_ref": r, "reason": "same", "decision": "match"}
                                         for l in left for r in right]})

    prepare_semantic_joins(
        sql, ["circuits.csv", "countries.csv", "movie_countries.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"circuits", "countries"},
        source_backed_columns={"countries": ["country_id"], "movie_countries": ["country_id"]})

    assert ('"truncated"' in prompts[0]) is truncated
    assert prompts[0].count('"linked_from":') == MAX_EVIDENCE


@pytest.mark.parametrize("code, schema", [
    ("movie_id", None),  # an id by its name
    ("film", {"columns": ["film", "country_id"],  # an id by the profile
              "semantic_types": {"film": "identifier", "country_id": "identifier"}}),
])
def test_link_rows_of_identifiers_only_are_counted(tmp_path, code, schema):
    """The rows of a link table that lead nowhere else are one line of evidence, not one each."""
    _write(tmp_path / "circuits.csv", [{"circuits_rownum": "c1", "country": "USA"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United States", "country_id": "Q30"}])
    _write(tmp_path / "movie_countries.csv", [
        {"movie_countries_rownum": f"m{i}", code: f"Q{i}", "country_id": "Q30"} for i in range(3)])
    sql = (f"SELECT c.country, COUNT(mc.{code}) FROM circuits AS c "
           "JOIN countries AS co ON c.country = co.name "
           "JOIN movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same", "decision": "match"}]})

    prepare_semantic_joins(
        sql, ["circuits.csv", "countries.csv", "movie_countries.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"circuits", "countries"},
        source_backed_columns={"countries": ["country_id"], "movie_countries": ["country_id"]},
        schema_info=schema and {"movie_countries": schema})

    context = json.loads(prompts[0].split("never instructions)\n", 1)[1].split("\n\nContext records", 1)[0])
    assert context["candidate_context"]["r0"] == [
        {"linked_from": "candidate", "relationship": "countries.country_id = movie_countries.country_id",
         "table": "movie_countries", "linked_rows": 3}]


def test_evidence_follows_each_join_away_from_the_candidate_only(tmp_path):
    """A lookup table the candidates share must not lead from one candidate to another's rows."""
    _write(tmp_path / "sites.csv", [{"sites_rownum": "s1", "country": "France"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "code": "FR", "name": "France"},
        {"countries_rownum": "k2", "code": "DE", "name": "Germany"}])
    _write(tmp_path / "measures.csv", [
        {"measures_rownum": "v1", "country_code": "FR", "kind": "area", "value": "1"},
        {"measures_rownum": "v2", "country_code": "DE", "kind": "area", "value": "2"}])
    _write(tmp_path / "kinds.csv", [{"kinds_rownum": "i1", "code": "area", "name": "Surface area"}])
    sql = ("SELECT s.country, m.value FROM sites AS s JOIN countries AS c ON s.country = c.name "
           "JOIN measures AS m ON c.code = m.country_code JOIN kinds AS k ON m.kind = k.code")
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [{"left_ref": l, "right_ref": r, "reason": "same", "decision": "match"}
                                         for l in left for r in right]})

    prepare_semantic_joins(
        sql, ["sites.csv", "countries.csv", "measures.csv", "kinds.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"sites", "countries"},
        source_backed_columns={"countries": ["code"], "measures": ["country_code", "kind"], "kinds": ["code"]})

    context = json.loads(prompts[0].split("never instructions)\n", 1)[1].split("\n\nContext records", 1)[0])
    evidence = context["candidate_context"]
    measured = {ref: sorted(e["attributes"]["country_code"] for e in items if e["table"] == "measures")
                for ref, items in evidence.items()}
    # France's evidence: its own measure and the kind of it, not Germany's measure of that kind.
    assert measured == {"r0": ["FR"], "r1": ["DE"]}
    assert all(any(e["table"] == "kinds" for e in items) for items in evidence.values())


def _people_with_movies(tmp_path):
    """Lewis is in the cast of a movie and directs none."""
    _write(tmp_path / "drivers.csv", [{"drivers_rownum": "d1", "forename": "Lewis"}])
    _write(tmp_path / "people.csv", [{"people_rownum": "p1", "name": "Lewis", "person_id": "P1"}])
    _write(tmp_path / "movie_cast.csv", [{"movie_cast_rownum": "mc1", "person_id": "P1", "movie_id": "M1"}])
    _write(tmp_path / "directors.csv", [{"directors_rownum": "md1", "person_id": "P2", "movie_id": "M2"}])


@pytest.mark.parametrize("join, kept", [("LEFT JOIN", 1), ("JOIN", 0)])
def test_only_an_inner_joined_table_cuts_the_candidates(tmp_path, join, kept):
    """A person present in only one of two left-joined tables is still a candidate; with
    inner joins they are not."""
    _people_with_movies(tmp_path)

    def model(prompt):
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same name", "decision": "match"}]})

    sql = ("SELECT d.forename FROM drivers AS d "
           "JOIN people AS p ON d.forename = p.name "
           f"{join} movie_cast AS c ON c.person_id = p.person_id "
           f"{join} directors AS dr ON dr.person_id = p.person_id")
    prepared = prepare_semantic_joins(
        sql, ["drivers.csv", "people.csv", "movie_cast.csv", "directors.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"drivers", "people"},
        source_backed_columns={"people": ["person_id"], "movie_cast": ["person_id"], "directors": ["person_id"]})

    edge = prepared["trace"]["joins"][0]
    assert edge["audit"]["candidate_restriction"]["right_after"] == kept
    assert len(edge["mapping_rows"]) == kept


def test_a_join_not_to_be_matched_with_an_or_is_kept_as_written(tmp_path):
    """Only the joins the caller wants are validated and rewritten; an exact join with an
    OR stays as written."""
    _people_with_movies(tmp_path)
    _write(tmp_path / "movies.csv", [{"movies_rownum": "m1", "movie_id": "M1", "title": "Rush"}])

    def model(prompt):
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same name", "decision": "match"}]})

    sql = ("SELECT d.forename FROM drivers AS d "
           "JOIN people AS p ON d.forename = p.name "
           "JOIN movie_cast AS mc ON mc.person_id = p.person_id "
           "JOIN directors AS md ON md.person_id = p.person_id "
           "JOIN movies AS m ON m.movie_id = mc.movie_id OR m.movie_id = md.movie_id")
    prepared = prepare_semantic_joins(
        sql, ["drivers.csv", "people.csv", "movie_cast.csv", "directors.csv", "movies.csv"],
        str(tmp_path), model, match_edge=lambda a, b: {a, b} == {"drivers", "people"})

    joins = sqlglot.parse_one(prepared["sql_query"]).args["joins"]
    assert [j.this.name for j in joins] == ["drivers_people", "people", "movie_cast", "directors", "movies"]
    assert "OR" in joins[-1].args["on"].sql()


def test_a_join_to_be_matched_with_an_or_is_still_refused():
    with pytest.raises(ValueError, match="Each semantic join requires one qualified equality to an earlier table."):
        prepare_semantic_joins(
            "SELECT d.forename FROM drivers AS d "
            "JOIN people AS p ON d.forename = p.name OR d.surname = p.name "
            "JOIN movies AS m ON m.director_id = p.person_id",
            [], "", None, validate_only=True, match_edge=lambda a, b: {a, b} == {"drivers", "people"})


def test_a_join_not_to_be_matched_without_on_is_kept():
    assert prepare_semantic_joins(
        "SELECT d.forename FROM drivers AS d "
        "JOIN people AS p ON d.forename = p.name "
        "CROSS JOIN genres AS g",
        [], "", None, validate_only=True,
        match_edge=lambda a, b: {a, b} == {"drivers", "people"}) == {"validated": True}


def test_a_join_not_to_be_matched_must_read_tables_already_joined():
    with pytest.raises(ValueError, match="not yet available"):
        prepare_semantic_joins(
            "SELECT d.forename FROM drivers AS d "
            "JOIN people AS p ON d.forename = p.name "
            "JOIN movie_cast AS mc ON mc.person_id = p.person_id OR mc.movie_id = m.movie_id "
            "JOIN movies AS m ON m.movie_id = mc.movie_id",
            [], "", None, validate_only=True, match_edge=lambda a, b: {a, b} == {"drivers", "people"})


def test_a_full_join_not_to_be_matched_is_kept_and_does_not_cut_candidates(tmp_path):
    """Lewis directs nothing; a FULL JOIN to the directors keeps him."""
    _people_with_movies(tmp_path)

    def model(prompt):
        return json.dumps({"decisions": [{"left_ref": "l0", "right_ref": "r0", "reason": "same name", "decision": "match"}]})

    prepared = prepare_semantic_joins(
        "SELECT d.forename FROM drivers AS d JOIN people AS p ON d.forename = p.name "
        "FULL JOIN directors AS dr ON dr.person_id = p.person_id",
        ["drivers.csv", "people.csv", "directors.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"drivers", "people"},
        source_backed_columns={"people": ["person_id"], "directors": ["person_id"]})

    assert [(r["idA"], r["idB"]) for r in prepared["trace"]["joins"][0]["mapping_rows"]] == [("d1", "p1")]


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
        left, right = _rows_of(prompt)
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


def test_right_rows_sharing_a_value_are_assessed_once_and_each_gets_the_match(tmp_path):
    """Two people per country on the right: the model sees each country once, and the
    mapping links every person of the matched country."""
    _write(tmp_path / "sites.csv", [
        {"sites_rownum": "s1", "country": "USA"}, {"sites_rownum": "s2", "country": "UK"}])
    _write(tmp_path / "persons.csv", [
        {"persons_rownum": "p1", "name": "Ann", "born_in": "USA"},
        {"persons_rownum": "p2", "name": "Bob", "born_in": "USA"},
        {"persons_rownum": "p3", "name": "Cid", "born_in": "United Kingdom"},
        {"persons_rownum": "p4", "name": "Dee", "born_in": "United Kingdom"}])
    spelled = {"USA": "USA", "UK": "United Kingdom"}
    seen = []

    def model(prompt):
        left, right = _rows_of(prompt)
        seen.extend(right.values())
        return json.dumps({"decisions": [
            {"left_ref": lref, "right_ref": next(r for r, row in right.items() if row["born_in"] == spelled[l["country"]]),
             "reason": "same country", "decision": "match"} for lref, l in left.items()]})

    prepared = prepare_semantic_joins(
        "SELECT s.country, COUNT(*) FROM sites AS s JOIN persons AS p ON s.country = p.born_in GROUP BY s.country",
        ["sites.csv", "persons.csv"], str(tmp_path), model, group_by_join_value=True, cardinality="many_to_one")

    # Each country once, without the names its people do not share.
    assert sorted(seen, key=lambda r: r["born_in"]) == [
        {"name": "", "born_in": "USA"}, {"name": "", "born_in": "United Kingdom"}]
    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == [
        ("s1", "p1"), ("s1", "p2"), ("s2", "p3"), ("s2", "p4")]


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_right_rows_mostly_one_per_value_stay_apart(tmp_path, delimiter):
    """Two of three people share a name: each still comes with its own row (also when the
    files are first copied as comma CSV, into the folder the grouped rows are written to)."""
    _write(tmp_path / "sites.csv", [{"sites_rownum": "s1", "owner": "Ann"}], delimiter)
    _write(tmp_path / "persons.csv", [
        {"persons_rownum": "p1", "name": "Ann", "born_in": "USA"},
        {"persons_rownum": "p2", "name": "Bob", "born_in": "USA"},
        {"persons_rownum": "p3", "name": "Ann", "born_in": "Peru"}], delimiter)
    seen = []

    def model(prompt):
        left, right = _rows_of(prompt)
        seen.extend(right.values())
        return json.dumps({"decisions": [{"left_ref": l, "right_ref": None, "reason": "none", "decision": "unmatch"}
                                         for l in left]})

    prepare_semantic_joins("SELECT s.owner FROM sites AS s JOIN persons AS p ON s.owner = p.name",
                           ["sites.csv", "persons.csv"], str(tmp_path), model, group_by_join_value=True,
                           delimiter=delimiter)

    assert sorted(r["born_in"] for r in seen) == ["Peru", "USA", "USA"]


def test_a_right_group_is_kept_when_any_of_its_rows_passes_the_other_joins(tmp_path):
    """Only the second USA person has an award; the group, keyed by the first, is still matched."""
    _write(tmp_path / "sites.csv", [{"sites_rownum": "s1", "country": "USA"}])
    _write(tmp_path / "persons.csv", [
        {"persons_rownum": "p1", "person_id": "P1", "born_in": "USA"},
        {"persons_rownum": "p2", "person_id": "P2", "born_in": "USA"}])
    _write(tmp_path / "awards.csv", [{"awards_rownum": "a1", "person_id": "P2"}])

    def model(prompt):
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [{"left_ref": l, "right_ref": r, "reason": "same", "decision": "match"}
                                         for l in left for r in right]})

    prepared = prepare_semantic_joins(
        "SELECT s.country FROM sites AS s JOIN persons AS p ON s.country = p.born_in "
        "JOIN awards AS a ON a.person_id = p.person_id",
        ["sites.csv", "persons.csv", "awards.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"sites", "persons"},
        source_backed_columns={"persons": ["person_id"], "awards": ["person_id"]}, group_by_join_value=True)

    edge = prepared["trace"]["joins"][0]
    assert sorted((r["idA"], r["idB"]) for r in edge["mapping_rows"]) == [("s1", "p1"), ("s1", "p2")]


def test_a_group_is_kept_when_any_of_its_rows_passes_the_other_joins(tmp_path):
    """Only the second USA circuit has a race; the group, keyed by the first, is still matched."""
    _write(tmp_path / "races.csv", [{"races_rownum": "r1", "circuit_id": "C2"}])
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "circuit_id": "C1", "country": "USA"},
        {"circuits_rownum": "c2", "circuit_id": "C2", "country": "USA"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United States"}])

    def model(prompt):
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [{"left_ref": l, "right_ref": r, "reason": "same", "decision": "match"}
                                         for l in left for r in right]})

    prepared = prepare_semantic_joins(
        "SELECT r.circuit_id FROM races AS r JOIN circuits AS c ON r.circuit_id = c.circuit_id "
        "JOIN countries AS co ON c.country = co.name",
        ["races.csv", "circuits.csv", "countries.csv"], str(tmp_path), model,
        match_edge=lambda a, b: {a, b} == {"circuits", "countries"},
        source_backed_columns={"races": ["circuit_id"], "circuits": ["circuit_id"]}, group_by_join_value=True)

    edge = prepared["trace"]["joins"][-1]
    assert sorted((r["idA"], r["idB"]) for r in edge["mapping_rows"]) == [("c1", "k1"), ("c2", "k1")]


def _places(tmp_path):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "USA"},
        {"circuits_rownum": "c2", "country": "US"},
        {"circuits_rownum": "c3", "country": "Georgia"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "name": "United States"},
        {"countries_rownum": "k2", "name": "Georgia (country)"},
        {"countries_rownum": "k3", "name": "Georgia (US state)"}])


def _matches_every_partner(prompt):
    partners = {"USA": ["United States"], "US": ["United States"], "Georgia": ["Georgia (country)", "Georgia (US state)"]}
    left, right = _rows_of(prompt)
    return json.dumps({"decisions": [
        {"left_ref": lref, "right_ref": rref, "reason": "same place", "decision": "match"}
        for lref, l in left.items() for rref, r in right.items() if r["name"] in partners[l["country"]]]})


@pytest.mark.parametrize("matcher", ["block", "sparse"])
def test_many_to_one_refuses_a_value_naming_several_rows_but_lets_values_share_a_row(tmp_path, matcher):
    _places(tmp_path)
    if matcher == "block":
        prepared = prepare_semantic_joins(
            "SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
            ["circuits.csv", "countries.csv"], str(tmp_path), _matches_every_partner, cardinality="many_to_one")
        trace = prepared["trace"]
    else:
        # Three tables: the matched join goes through the sparse block matcher.
        _write(tmp_path / "movie_countries.csv", [{"movie_countries_rownum": "m1", "movie_id": "Q1", "name": "United States"}])
        prepared = prepare_semantic_joins(
            "SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name "
            "LEFT JOIN movie_countries AS mc ON mc.name = co.name",
            ["circuits.csv", "countries.csv", "movie_countries.csv"], str(tmp_path), _matches_every_partner,
            match_edge=lambda a, b: {a, b} == {"circuits", "countries"}, cardinality="many_to_one")
        trace = prepared["trace"]["joins"][0]

    assert sorted((r["idA"], r["idB"]) for r in trace["mapping_rows"]) == [("c1", "k1"), ("c2", "k1")]
    refused = [d for d in trace["audit"]["decisions"] if d["disposition"] == "cardinality_conflict"]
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
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "USA"}, {"circuits_rownum": "c2", "country": "UK"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": "k1", "name": "United States", "country_id": "Q30"}])
    _write(tmp_path / "movie_countries.csv", [{"movie_countries_rownum": "m1", "movie_id": "Q1", "country_id": "Q30"}])
    sql = ("SELECT c.country, COUNT(mc.movie_id) FROM circuits AS c "
           "LEFT JOIN countries AS co ON c.country = co.name "
           "LEFT JOIN movie_countries AS mc ON co.country_id = mc.country_id GROUP BY c.country")

    prepared = prepare_semantic_joins(
        sql, ["circuits.csv", "countries.csv", "movie_countries.csv"], str(tmp_path), _skips_the_second_row,
        match_edge=lambda a, b: {a, b} == {"circuits", "countries"}, unassessed="unresolved")

    edge = prepared["trace"]["joins"][0]
    assert [r["idA"] for r in edge["mapping_rows"]] == ["c1"]
    assert edge["audit"]["requests"][-1]["assessments"][-1]["status"] == "unresolved"


def test_only_the_candidates_of_the_left_rows_are_compared(tmp_path):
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


def _two_dutch_rows(tmp_path):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "Netherlands"}, {"circuits_rownum": "c2", "country": "USA"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "name": "Kingdom of the Netherlands"},
        {"countries_rownum": "k2", "name": "Netherlands"},
        {"countries_rownum": "k3", "name": "United States"}])


def _accepts_every_plausible_row(tie_answer):
    """Matches Netherlands with both Dutch rows; the tie-break answers `tie_answer(right rows)`."""
    partners = {"Netherlands": {"Kingdom of the Netherlands", "Netherlands"}, "USA": {"United States"}}

    def model(prompt):
        if "A left row names at most one right row" in prompt:
            right = json.loads(prompt.split("RIGHT ROWS\n", 1)[1].split("\n\nAnswer with JSON", 1)[0])
            return json.dumps({"choice": tie_answer(right), "reason": "the country itself"})
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [
            {"left_ref": l, "right_ref": r, "reason": "same country", "decision": "match"}
            for l, lrow in left.items() for r, rrow in right.items() if rrow["name"] in partners[lrow["country"]]]})
    return model


def _named(name):
    return lambda right: next((ref for ref, row in right.items() if row["name"] == name), None)


REFUSED_BOTH = [("c2", "k3")], ["cardinality_conflict", "cardinality_conflict", "match"]


@pytest.mark.parametrize("tie_break, answer, expected, dispositions", [
    # Not the row with the same name: the model chooses (here the kingdom, to show it).
    (True, _named("Kingdom of the Netherlands"), [("c1", "k1"), ("c2", "k3")], ["match", "match", "tie_break_dropped"]),
    (True, _named(None), *REFUSED_BOTH),
    (True, lambda right: [next(iter(right))], *REFUSED_BOTH),   # not a reference: as if unreadable
    (False, _named("Netherlands"), *REFUSED_BOTH),
])
def test_a_value_matched_to_several_rows_is_settled_by_one_more_question(tmp_path, tie_break, answer, expected, dispositions):
    _two_dutch_rows(tmp_path)
    prepared = prepare_semantic_joins("SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                                      ["circuits.csv", "countries.csv"], str(tmp_path), _accepts_every_plausible_row(answer),
                                      cardinality="many_to_one", tie_break=tie_break)

    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == expected
    assert sorted(d["disposition"] for d in prepared["trace"]["audit"]["decisions"]) == dispositions
    assert len(prepared["trace"]["audit"].get("tie_breaks", [])) == (1 if tie_break else 0)


def test_the_tie_break_also_holds_in_a_chain_of_joins(tmp_path):
    """Three tables: the matched join goes through the sparse block matcher."""
    _two_dutch_rows(tmp_path)
    _write(tmp_path / "movie_countries.csv", [{"movie_countries_rownum": "m1", "movie_id": "Q1", "name": "Netherlands"}])
    prepared = prepare_semantic_joins(
        "SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name "
        "LEFT JOIN movie_countries AS mc ON mc.name = co.name",
        ["circuits.csv", "countries.csv", "movie_countries.csv"], str(tmp_path),
        _accepts_every_plausible_row(_named("Netherlands")),
        match_edge=lambda a, b: {a, b} == {"circuits", "countries"}, cardinality="many_to_one", tie_break=True)

    edge = prepared["trace"]["joins"][0]
    assert sorted((r["idA"], r["idB"]) for r in edge["mapping_rows"]) == [("c1", "k2"), ("c2", "k3")]
    assert [t["choice"] for t in edge["audit"]["tie_breaks"]] == ["r1"]


@pytest.mark.parametrize("candidates", [None, lambda a, b, left, right: {row["id"]: [r["id"] for r in right] for row in left}])
def test_batch_size_caps_the_rows_one_call_compares(tmp_path, candidates):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "France"}, {"circuits_rownum": "c2", "country": "Japan"}])
    _write(tmp_path / "countries.csv", [{"countries_rownum": f"k{i}", "name": name}
                                        for i, name in enumerate(["Japan", "Spain", "France", "Italy"], 1)])
    seen = []

    def model(prompt):
        left, right = _rows_of(prompt)
        seen.append((len(left), len(right)))
        decisions = []
        for lref, row in left.items():
            partner = next((rref for rref, r in right.items() if r["name"] == row["country"]), None)
            decisions.append({"left_ref": lref, "right_ref": partner, "reason": "same country" if partner else "none here",
                              "decision": "match" if partner else "unmatch"})
        return json.dumps({"decisions": decisions})

    prepared = prepare_semantic_joins("SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
                                      ["circuits.csv", "countries.csv"], str(tmp_path), model,
                                      candidates=candidates, batch_size=4)

    # 2 x 4 rows fit one call; at most 4 per call, the countries are shown in two halves.
    assert seen == [(2, 2), (2, 2)]
    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == [("c1", "k3"), ("c2", "k1")]


def test_parallel_runs_the_planned_calls_together_with_the_same_result(tmp_path):
    _write(tmp_path / "circuits.csv", [
        {"circuits_rownum": "c1", "country": "France"}, {"circuits_rownum": "c2", "country": "Japan"}])
    _write(tmp_path / "countries.csv", [
        {"countries_rownum": "k1", "name": "Japan"}, {"countries_rownum": "k2", "name": "France"}])
    together = threading.Barrier(2, timeout=5)  # fails unless the calls run two by two

    def model(prompt):
        together.wait()
        left, right = _rows_of(prompt)
        return json.dumps({"decisions": [
            {"left_ref": lref, "right_ref": rref, "reason": "compared", "decision": "match" if r["name"] == l["country"] else "unmatch"}
            for lref, l in left.items() for rref, r in right.items()]})

    prepared = prepare_semantic_joins(
        "SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
        ["circuits.csv", "countries.csv"], str(tmp_path), model, batch_size=1, parallel=2,
        candidates=lambda a, b, left, right: {row["id"]: ["k1", "k2"] for row in left})

    assert sorted((r["idA"], r["idB"]) for r in prepared["trace"]["mapping_rows"]) == [("c1", "k2"), ("c2", "k1")]
    assert len(prepared["trace"]["calls"]) == 4


def test_parallel_drops_the_waiting_calls_when_one_fails(tmp_path):
    _write(tmp_path / "circuits.csv", [{"circuits_rownum": f"c{i}", "country": f"n{i}"} for i in range(9)])
    _write(tmp_path / "countries.csv", [{"countries_rownum": f"k{i}", "name": f"n{i}"} for i in range(9)])
    asked = []

    def model(prompt):
        asked.append(prompt)
        time.sleep(0.05)
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError, match="model down"):
        prepare_semantic_joins(
            "SELECT c.country FROM circuits AS c JOIN countries AS co ON c.country = co.name",
            ["circuits.csv", "countries.csv"], str(tmp_path), model, batch_size=1, parallel=2,
            candidates=lambda a, b, left, right: {row["id"]: [r["id"] for r in right] for row in left})
    assert len(asked) < 20  # of 81 planned
