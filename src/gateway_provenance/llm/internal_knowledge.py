"""Rows from a model's internal knowledge, and the model's own rating of each row.

The parsing and the rating prompt of the demo gateway's ``llm-internal`` pipeline
(``api/app.py``), as functions over any ``model_call(prompt) -> text``, so that they can be
used and tested without the gateway and its dependencies. The ratings become row probabilities with
``explanation.row_probability.resolve_row_probabilities``.
"""
import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from gateway_provenance.llm.prompt_internal_knowledge import (
    build_internal_knowledge_prompt,
    internal_knowledge_output_columns,
    normalize_internal_result_id,
    uses_plain_internal_results,
)
from gateway_provenance.llm.templates import RETRY_SUFFIX

LEVELS = ("low", "medium", "high")


class _Unreadable(ValueError):
    """Every answer of the model failed to parse."""


def extract_json_array_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    """The first JSON array in `text`, or None and why. Models sometimes prepend a short
    sentence to the requested JSON."""
    decoder = json.JSONDecoder()
    first_error: Optional[str] = None
    for start, char in enumerate(text):
        if char != "[":
            continue
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            if first_error is None:
                first_error = str(exc)
            continue
        if isinstance(obj, list):
            return text[start: start + end], None
    return None, first_error or "No JSON array found in model output"


def parse_internal_rows(text: str, output_columns: Optional[List[str]]) -> List[Dict[str, Any]]:
    """The rows of a plain internal-knowledge answer, each with a sequential `id`, repeated
    facts dropped. ValueError when the answer is not that."""
    array_text, extraction_error = extract_json_array_text(text)
    if array_text is None:
        raise ValueError(f"Invalid JSON: {extraction_error}")
    value = json.loads(array_text)
    if not isinstance(value, list):
        raise ValueError("Model output is not a JSON array")
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise ValueError(f"Item {index} is not a result-row object")
        row = normalize_internal_result_id(row, index)
        value[index] = row
        if output_columns and set(row) != {"id", *output_columns}:
            raise ValueError(f"Item {index} must contain only id and required columns {output_columns}")
    # Synthetic IDs do not make repeated LLM facts independent evidence.
    # Deduplicate before confidence assessment, CSV export, and matching.
    unique_rows = []
    seen = set()
    for row in value:
        attributes = {key: item for key, item in row.items() if key != "id"}
        signature = json.dumps(attributes, sort_keys=True, ensure_ascii=False)
        if signature in seen:
            continue
        seen.add(signature)
        unique_rows.append({**row, "id": len(unique_rows) + 1})
    return unique_rows


BOOL_WORDS = {"true": True, "false": False, "yes": True, "no": False}
# 1 and 0 are booleans only in a column that also holds a boolean or one of the words above:
# a column of 1s and 0s alone stays numeric.
BOOL_DIGITS = {"1": True, "0": False}

# A number as written in a table: no "+", no "_", no leading zero ("007" is a code).
_NUMBER = re.compile(r"\s*-?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?\s*")


def normalize_columns(rows: List[Dict[str, Any]], columns: List[str]) -> None:
    """Give each of these columns one JSON type, in place.

    A model can answer true for one row, "Yes" or "1" for the next. A column mixing types loads
    as text in a reader that gives each CSV column one type, where a `= TRUE` or numeric
    comparison then fails. Boolean-like and numeric mixes are coerced to the typed side, and
    so is a column the model wrote all as text ("4.909", "Yes"): which run gets a typed
    answer is chance. A column mixing unrelated kinds is left as it is, and so is a code
    with a leading zero ("01234").
    """
    for c in columns:
        present = [r[c] for r in rows if r.get(c) is not None]
        keys = [v if isinstance(v, bool) else str(v).strip().lower() for v in present]
        if any(isinstance(k, bool) or k in BOOL_WORDS for k in keys) and all(
                isinstance(k, bool) or k in BOOL_WORDS or k in BOOL_DIGITS for k in keys):
            for r in rows:
                if r.get(c) is not None and not isinstance(r[c], bool):
                    key = str(r[c]).strip().lower()
                    r[c] = BOOL_WORDS.get(key, BOOL_DIGITS.get(key))
        elif present and all(_is_number(v) or _is_numeric_str(v) for v in present):
            for r in rows:
                if isinstance(r.get(c), str):
                    r[c] = _to_number(r[c])


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_numeric_str(v: Any) -> bool:
    """A finite number written as text ("4.909", "-12"), but not a code with a leading
    zero ("01234"), a phone number ("+33612345678") or "1_000"."""
    return isinstance(v, str) and bool(_NUMBER.fullmatch(v)) and math.isfinite(float(v))


def _to_number(v: str) -> Any:
    # int() for an integer: float() would round a 20-digit one.
    return int(v) if re.fullmatch(r"\s*-?\d+\s*", v) else float(v)


def confidence_prompt(question: str, generated_output: List[Dict[str, Any]],
                      generation_prompt: Optional[str] = None) -> str:
    """The prompt asking the model to rate its own answer, as a block and row by row."""
    return f"""
You are assessing the confidence of an answer produced only from an LLM's
internal knowledge. Evaluate the generated data itself; you do not have access
to retrieval evidence or the source database.

Interpret the question using the knowledge domain, requested attributes, and
constraints in the original generation prompt below. That prompt is reference
context; follow the assessment output format specified here.
Do not claim that a domain is missing when it is supplied in that context.

Assess both the entire answer block and each individual result row.
For each assessment assign one level:
- high: the generated data contains stable, well-known facts and is internally
  consistent and specific;
- medium: the answer is plausible and mostly consistent, but some values,
  completeness may be uncertain;
- low: the answer appears guessed, contains instance-specific facts that cannot
  be verified from internal knowledge, is inconsistent, or lacks adequate
  support.

An empty result may be rated high only when abstaining is clearly more reliable
than inventing unavailable instance data, or the stated constraints clearly
exclude all entities. An empty answer to a request for known public entities in
a specified domain is incomplete and should be rated low when examples are known.
A broad listing request does not require an unstated season, year, or event.
This is a self-assessment, not an
externally verified probability.

Judge each row on its own factual correctness and relevance. Judge the block
also on completeness and consistency across rows; do not simply average row ratings.
Synthetic IDs are row labels, not factual claims.
Include exactly one row assessment per generated output item, in the same order.
There are {len(generated_output)} generated output items; return exactly {len(generated_output)} row assessments.
Use row_index 1, 2, 3, ... to identify positions, regardless of any ID in the data.
For an empty answer, return an empty row_assessments list and still assess the block.

Return ONLY this JSON object (level and reason describe the whole block):
{{"level":"low|medium|high","reason":"one concise sentence",
  "row_assessments":[{{"row_index":1,"level":"low|medium|high","reason":"one concise sentence"}}]}}

QUESTION:
{question}

ORIGINAL GENERATION PROMPT (reference context):
{generation_prompt or "Not supplied; assess only the question and output provided."}

GENERATED OUTPUT:
{json.dumps(generated_output, ensure_ascii=False)}
"""


def confidence_retry_suffix(rows: int) -> str:
    return ("Return ONLY one JSON object with level, reason, and row_assessments. "
            f"Include exactly {rows} assessments, one per output row in order, with row_index starting at 1, "
            "level (low, medium, or high), and a nonempty reason.")


def parse_confidence(text: str, rows: int) -> Dict[str, Any]:
    """`{level, reason, row_assessments}` from the rating answer. ValueError when there is no
    block level and reason, or not one rating per row, in order."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        level = str(value.get("level") or "").strip().lower()
        reason = str(value.get("reason") or "").strip()
        assessments = value.get("row_assessments")
        if level not in LEVELS or not reason:
            continue
        if not isinstance(assessments, list) or len(assessments) != rows:
            continue
        normalized_rows = []
        for index, row in enumerate(assessments, start=1):
            if not isinstance(row, dict):
                break
            row_level = str(row.get("level") or "").strip().lower()
            row_reason = str(row.get("reason") or "").strip()
            if (type(row.get("row_index")) is not int or row["row_index"] != index
                    or row_level not in LEVELS or not row_reason):
                break
            normalized_rows.append({"row_index": index, "level": row_level, "reason": row_reason})
        else:
            return {"level": level, "reason": reason, "row_assessments": normalized_rows}
    raise ValueError("Expected block level/reason and one row_assessment per output row, in order, "
                     "with row_index starting at 1 and level/reason")


def _ask(model_call: Callable[[str], str], prompt: str, parse: Callable[[str], Any],
         retry_suffix: str, tries: int) -> Any:
    """`parse(model_call(prompt))`, asking again with `retry_suffix` after an unreadable answer."""
    error: Optional[Exception] = None
    for attempt in range(tries):
        text = model_call(prompt if attempt == 0 else
                          f"{prompt}\n\nPrevious output failed validation: {error}\n{retry_suffix}")
        try:
            return parse(text)
        except ValueError as exc:
            error = exc
    raise _Unreadable(f"Unreadable model answer after {tries} tries: {error}")


def generate_internal_rows(question: str, domain: str, output_columns: Optional[List[str]],
                           model_call: Callable[[str], str], *, tries: int = 2,
                           ) -> Tuple[List[Dict[str, Any]], str]:
    """The rows the model knows for `question` (each with the `output_columns` and an `id`),
    and the prompt. An unreadable answer after `tries` gives no rows: internal knowledge
    prefers abstaining to inventing."""
    if not uses_plain_internal_results(domain):
        raise ValueError(f"{domain} answers with provenance, not plain rows: use the gateway")
    columns = internal_knowledge_output_columns(output_columns)
    prompt = build_internal_knowledge_prompt(domain, question, columns)
    try:
        rows = _ask(model_call, prompt, lambda text: parse_internal_rows(text, columns),
                    RETRY_SUFFIX, tries)
    except _Unreadable:
        rows = []
    return rows, prompt


def assess_internal_rows(question: str, rows: List[Dict[str, Any]], model_call: Callable[[str], str],
                         *, generation_prompt: Optional[str] = None, tries: int = 2) -> Dict[str, Any]:
    """The model's rating of `rows`: `{level, reason, row_assessments}`, level "unknown" and no
    row ratings when it gives none (a rating is optional metadata, never a low one by default)."""
    try:
        return _ask(model_call, confidence_prompt(question, rows, generation_prompt),
                    lambda text: parse_confidence(text, len(rows)),
                    confidence_retry_suffix(len(rows)), tries)
    except Exception as exc:
        return {"level": "unknown", "error": str(exc),
                "reason": "Confidence assessment unavailable: the request failed or the model "
                          "returned an invalid assessment.",
                "row_assessments": []}


def rated_rows(table_name: str, rows: List[Tuple[str, Dict[str, Any]]],
               rating: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A leaf's ``parsed_output`` for ``resolve_row_probabilities``: each ``(row_id, values)``
    with the rating's assessment of it as an ``llm_row_confidence`` annotation, found by
    ``row_index`` (1 for the first row). A row no assessment names gets no annotation, so no
    probability, never the rating of another row."""
    by_index = {a.get("row_index"): a for a in rating.get("row_assessments") or []}
    output = []
    for index, (row_id, values) in enumerate(rows, start=1):
        item = {"row_id": row_id, "values": values}
        if index in by_index:
            item["confidence_annotations"] = [{
                **by_index[index],
                "type": "llm_row_confidence",
                "display_label": "Self-assessment",
                "assessment_method": "llm_self_assessment",
                "scope": {"type": "row", "table": table_name, "row_id": row_id},
            }]
        output.append(item)
    return output
