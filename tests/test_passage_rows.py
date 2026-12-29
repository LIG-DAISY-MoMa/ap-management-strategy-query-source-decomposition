"""Rows read from passages of documents (L23-L26), without the gateway."""
import json

import pytest

from gateway_provenance.llm.parsing import parse_leaf_rows
from gateway_provenance.llm.passage_rows import build_passage_leaf_prompt, extract_passage_rows
from gateway_provenance.llm.prompt import build_iterative_join_leaf_prompt, compact_json, leaf_constraints
from scripts.data.prepare_document_chunks import passages, prepare

TASK = {"table_name": "docs__site_facts", "select_columns": ["name", "area_km2"],
        "local_predicates": ["area_km2 > 1000"]}
BOUND = {"name": ["Kaziranga National Park"]}
PASSAGES = {"337#p2-1": {"document": "337.pdf", "page": 2, "text": "Kaziranga ... Area 1,090 km2"},
            "337#p2-2": {"document": "337.pdf", "page": 2, "text": "covers an area of 378 km2"}}


def model(*answers):
    """A fake model_call giving `answers` in turn; `.prompts` keeps what it was asked."""
    replies = iter(answers)

    def call(prompt):
        call.prompts.append(prompt)
        return next(replies)
    call.prompts = []
    return call


def test_her_parser_keeps_the_valid_items_and_checks_copies_only_with_expected_rows():
    text = '[{"row_id": "r1", "values": {"a": 1}}, {"row_id": "r1", "values": {"a": 2}}, {"values": {}}]'
    ok, error, items = parse_leaf_rows(text)
    assert not ok and "duplicates" in error and items == [{"row_id": "r1", "values": {"a": 1}}]
    ok, error, items = parse_leaf_rows('[{"row_id": "r1", "values": {"A": 9}}]', {"r1": {"a": 1}}, ["a"])
    assert not ok and items == []
    assert parse_leaf_rows("no array") == (False, "No JSON array found in model output", None)


def test_her_iterative_prompt_reads_its_constraints_from_leaf_constraints():
    constraints = leaf_constraints(TASK, BOUND, ["r9"], [{"x": 1}])
    assert constraints == {"local_predicates": ["area_km2 > 1000"], "inherited_bindings": BOUND,
                           "source_row_ids": ["r9"], "source_rows": [{"x": 1}]}
    prompt = build_iterative_join_leaf_prompt(TASK, {}, BOUND, ["r9"], [{"x": 1}])
    assert "CONSTRAINTS:\n" + compact_json(constraints) + "\n" in prompt


def test_one_row_per_value_the_first_valid_item_with_its_level():
    call = model('[{"row_id": "337#p2-1", "values": {"area_km2": 1090}, "level": "High"},'
                 ' {"row_id": "337#p2-2", "values": {"area_km2": 378}, "level": "low"}]')
    rows = extract_passage_rows(TASK, PASSAGES, call, BOUND)
    assert rows == [{"row_id": "337#p2-1", "values": {"area_km2": 1090}, "level": "high"}]
    assert len(call.prompts) == 1 and compact_json(PASSAGES) in call.prompts[0]
    assert '"inherited_bindings":{"name":["Kaziranga National Park"]}' in call.prompts[0]



def test_an_item_with_no_value_read_is_no_row_and_the_next_item_is_taken():
    # 2026-12-29: Ichkeul came back as {"name": "Ichkeul National Park", "area": null}.
    blank = '{"row_id": "337#p2-1", "values": {"name": "Kaziranga National Park", "area_km2": null}, "level": "low"}'
    call = model(f"[{blank}]")
    assert extract_passage_rows(TASK, PASSAGES, call, BOUND) == [] and len(call.prompts) == 1
    call = model(f'[{blank}, {{"row_id": "337#p2-2", "values": {{"area_km2": 378}}, "level": "low"}}]')
    assert extract_passage_rows(TASK, PASSAGES, call, BOUND) == [
        {"row_id": "337#p2-2", "values": {"area_km2": 378}, "level": "low"}]
    for values in ({}, {"name": "Kaziranga National Park"}, {"note": "not stated"}):  # area missing
        answer = json.dumps([{"row_id": "337#p2-1", "values": values, "level": "low"}])
        assert extract_passage_rows(TASK, PASSAGES, model(answer), BOUND) == []
    names_only = {"table_name": "docs__sites", "select_columns": ["name"]}  # nothing but the bound column
    call = model('[{"row_id": "337#p2-1", "values": {"name": "Kaziranga National Park"}, "level": "high"}]')
    assert extract_passage_rows(names_only, PASSAGES, call, BOUND)[0]["values"] == {"name": "Kaziranga National Park"}

def test_a_passage_not_given_is_asked_again_and_no_passage_is_no_row():
    call = model('[{"row_id": "999#p1-1", "values": {"area_km2": 5}, "level": "high"}]',
                 '[{"row_id": "337#p2-2", "values": {"area_km2": 378}, "level": "sure"}]')
    assert extract_passage_rows(TASK, PASSAGES, call, BOUND) == [
        {"row_id": "337#p2-2", "values": {"area_km2": 378}, "level": None}]
    assert len(call.prompts) == 2 and "Previous output failed validation" in call.prompts[1]
    call = model('[{"row_id": ["337#p2-1"], "values": {}, "level": "high"}]', "[]")
    assert extract_passage_rows(TASK, PASSAGES, call, BOUND) == [] and len(call.prompts) == 2
    call = model("[]")
    assert extract_passage_rows(TASK, PASSAGES, call, BOUND) == [] and len(call.prompts) == 1
    with pytest.raises(ValueError):
        extract_passage_rows(TASK, PASSAGES, model("no", "still no"), BOUND)


def test_the_prompt_says_to_read_the_asked_row_from_the_passages_only():
    prompt = build_passage_leaf_prompt(TASK, PASSAGES, BOUND)
    assert 'REQUIRED_COLUMNS:\n["name","area_km2"]' in prompt and "never from your own knowledge" in prompt
    assert "Copy values exactly" not in prompt  # her rule for rows that exist
    assert "DESCRIPTION" not in prompt  # none given, none shown


def test_the_prompt_shows_what_the_table_and_each_column_hold_when_given():
    # 2026-12-29: a column `area` alone was read as a region ("County Antrim, Northern Ireland").
    task = {**TASK, "description": "One row per site, with its area",
            "column_descriptions": {"area_km2": "the site's total area in km²"}}
    prompt = build_passage_leaf_prompt(task, PASSAGES, BOUND)
    assert "TABLE_DESCRIPTION:\nOne row per site, with its area\n" in prompt
    assert '{"area_km2":"the site\'s total area in km²"}' in prompt
    assert prompt.index("COLUMN_DESCRIPTIONS") < prompt.index("REQUIRED_COLUMNS")


def test_passages_cut_words_with_an_overlap_and_keep_line_breaks():
    text = "\n".join(f"w{i}" for i in range(250))
    cut = passages(text, words=200, overlap=40)
    assert [p.split() for p in cut] == [[f"w{i}" for i in range(200)], [f"w{i}" for i in range(160, 250)]]
    assert "w0\nw1" in cut[0]
    assert passages("one two") == ["one two"] and passages("  ") == []
    with pytest.raises(ValueError):
        passages("a", words=5, overlap=5)


def _pdf(pages):
    """A minimal PDF, one line of text per page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] "
               f"/Count {len(pages)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    return out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def test_pdf_pages_become_passages_in_her_document_contract(tmp_path):
    pytest.importorskip("pypdf")
    (tmp_path / "337.pdf").write_bytes(_pdf(["Kaziranga Area 1090 km2", "Established 1905"]))
    out = tmp_path / "documents.jsonl"
    assert prepare(tmp_path, "unesco-pages", out) == 2
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[1] == {"page_content": "Established 1905", "metadata": {
        "doc_type": "passage", "table": "unesco-pages", "rid": "337#p2-1", "document": "337.pdf", "page": 2}}
