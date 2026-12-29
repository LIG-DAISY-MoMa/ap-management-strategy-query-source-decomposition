"""One row read from passages of text (pages of documents, search results), with the model's level.

Her leaf prompts copy values from rows that exist (``prompt._OUTPUT_RULES``); documents have no
rows, so here the model reads the values from the passages given. The prompt is built from her
helpers (``leaf_projection_instruction``, ``leaf_constraints``, ``compact_json``), the answer is
parsed by her leaf parser (``parsing.parse_leaf_rows``) and asked again by ``_ask`` with her
``RETRY_SUFFIX``. ``internal_knowledge.rated_rows`` turns the levels into the annotations
``explanation.row_probability.resolve_row_probabilities`` reads.
"""
import json
from typing import Any, Callable, Dict, List, Optional

from gateway_provenance.llm.internal_knowledge import LEVELS, _ask, extract_json_array_text
from gateway_provenance.llm.parsing import parse_leaf_rows
from gateway_provenance.llm.prompt import (compact_json, leaf_constraints, leaf_projection_instruction,
                                           required_leaf_columns)
from gateway_provenance.llm.templates import RETRY_SUFFIX

PASSAGE_OUTPUT_RULES = """OUTPUT RULES:
- Return only a valid JSON array; no explanations, markdown, comments, or SQL.
- Each item must have exactly "row_id", "values" and "level":
  {"row_id":"<passage key>","values":{"<column>":<value>},"level":"high|medium|low"}
- "row_id" is the key in PASSAGES of the passage that states the values.
- "values" holds the REQUIRED_COLUMNS that passage states, read from it, never from your own knowledge.
- "level" is high when the passage states the values outright, medium when you had to interpret it, low when it only suggests them.
- Return [] when no passage states the values.
- Do not invent passages, rows, or values.
"""


def build_passage_leaf_prompt(task: Dict[str, Any], passages: Dict[str, Any],
                              inherited_bindings: Optional[Dict[str, Any]] = None) -> str:
    """The prompt for the row of `task`'s table that `inherited_bindings` names, read from
    `passages` (passage key -> passage). The task's optional ``description`` (what one row is)
    and ``column_descriptions`` ({column: what it holds}) are shown when given: a column name
    alone can mean two things ("area": a size or a region), and a passage gives both."""
    described = ""
    if task.get("description"):
        described += f"TABLE_DESCRIPTION:\n{task['description']}\n\n"
    if task.get("column_descriptions"):
        described += ("COLUMN_DESCRIPTIONS (a value is what its column's description says, never another "
                      f"fact a passage gives under the same word):\n{compact_json(task['column_descriptions'])}\n\n")
    return f"""You are a JSON extraction engine reading passages of documents.

TARGET_TABLE:
{task["table_name"]}

{described}{leaf_projection_instruction(task)}

CONSTRAINTS:
{compact_json(leaf_constraints(task, inherited_bindings))}

SELECTION RULES:
- Give one item: the row the inherited_bindings name, if a passage states its values.
- A passage may list several rows (a table of many sites, say): give the values of the row the inherited_bindings name, never those of another row.
- local_predicates are the query's conditions on this table, applied later: give the row's values whether or not they satisfy them.
- Use only the passages, not what you know otherwise.

{PASSAGE_OUTPUT_RULES}
PASSAGES:
{compact_json(passages)}"""


def extract_passage_rows(task: Dict[str, Any], passages: Dict[str, Any], model_call: Callable[[str], str],
                         inherited_bindings: Optional[Dict[str, Any]] = None, *, tries: int = 2,
                         ) -> List[Dict[str, Any]]:
    """The row `inherited_bindings` names, read from `passages`: ``[]`` when no passage states it,
    else one ``{"row_id": <passage key>, "values", "level"}``, the first valid item (two
    passages stating the same fact must not make two rows). An item in which every asked
    column, the bound ones aside, is null or missing states nothing: it is no row, as ``[]``.
    ValueError when no answer, after `tries`, is a JSON array with a valid item from a passage
    given."""
    prompt = build_passage_leaf_prompt(task, passages, inherited_bindings)
    read = [c for c in required_leaf_columns(task) if c not in (inherited_bindings or {})]
    return _ask(model_call, prompt, lambda text: _first_row(text, passages, read), RETRY_SUFFIX, tries)


def _first_row(text: str, passages: Dict[str, Any], read: List[str]) -> List[Dict[str, Any]]:
    array_text, error = extract_json_array_text(text)
    if array_text is None:
        raise ValueError(f"Invalid JSON: {error}")
    items = json.loads(array_text)
    if not items:
        return []  # no passage states it: an answer, not an error
    # Her parser takes exactly row_id and values: the level is set aside first.
    levels: Dict[Any, Any] = {}
    for item in items:
        if isinstance(item, dict):
            level = item.pop("level", None)
            if isinstance(item.get("row_id"), str):  # her parser refuses the others
                levels.setdefault(item["row_id"], level)
    _, error, valid = parse_leaf_rows(json.dumps(items), None, None)
    blank = False
    for item in valid or []:
        if item["row_id"] in passages:
            if read and all(item["values"].get(c) is None for c in read):
                blank = True  # a passage named, nothing read off it
                continue
            level = str(levels.get(item["row_id"]) or "").strip().lower()
            return [{**item, "level": level if level in LEVELS else None}]
    if blank:
        return []
    raise ValueError(error or "No item names a passage given in PASSAGES")
