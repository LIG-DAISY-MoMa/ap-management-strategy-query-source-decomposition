"""Parsing a leaf answer: the JSON array of ``{"row_id", "values"}`` items her leaf prompts ask for.

Her gateway's ``_parse_leaf_json_array_partial`` (``api/app.py``), moved here unchanged so that it can
be used without the gateway, which builds its app and dataset configs at import. The gateway
imports it back under its old name.
"""
import json
from typing import Any, Dict, List, Optional, Tuple

from gateway_provenance.llm.internal_knowledge import extract_json_array_text


def parse_leaf_rows(
    text: str,
    expected_rows_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    required_columns: Optional[List[str]] = None,
) -> Tuple[bool, Optional[str], Optional[List[Dict[str, Any]]]]:
    """
    Validate a leaf JSON array, but keep row items that are individually valid.

    The boolean/error pair is still strict: any malformed or mismatched item
    makes the whole leaf invalid. The parsed output is partial so downstream
    scoring can count rows that the model did copy correctly.
    """
    json_text, extract_error = extract_json_array_text(text)
    if json_text is None:
        return False, extract_error, None

    obj = json.loads(json_text)

    if not isinstance(obj, list):
        return False, "Root JSON is not an array", None

    valid_items: List[Dict[str, Any]] = []
    accepted_row_ids = set()
    errors: List[str] = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            errors.append(f"Item {i} is not an object")
            continue

        if set(item.keys()) != {"row_id", "values"}:
            errors.append(f"Item {i} must have exactly row_id and values")
            continue

        row_id = item["row_id"]
        values = item["values"]

        if not isinstance(row_id, str):
            errors.append(f"Item {i}.row_id must be a string")
            continue

        if row_id in accepted_row_ids:
            errors.append(f"Item {i}.row_id duplicates an earlier valid output row")
            continue

        if expected_rows_by_id is not None and row_id not in expected_rows_by_id:
            errors.append(f"Item {i}.row_id is not present in CONTEXT_DATA")
            continue

        if not isinstance(values, dict):
            errors.append(f"Item {i}.values must be an object")
            continue

        if expected_rows_by_id is not None:
            expected_row = expected_rows_by_id[row_id]
            source_keys = {column.lower(): column for column in expected_row}
            normalized_values = {column.lower(): value for column, value in values.items()}
            if len(source_keys) != len(expected_row) or len(normalized_values) != len(values):
                errors.append(f"Item {i}.values has ambiguous column names after lowercasing")
                continue
            requested = (
                {column.lower() for column in required_columns}
                if required_columns is not None else set(source_keys)
            )
            missing = requested - source_keys.keys()
            if missing:
                errors.append(f"Item {i} requires columns missing from CONTEXT_DATA: {sorted(missing)}")
                continue
            if not requested.issubset(normalized_values) or any(
                column not in source_keys or value != expected_row[source_keys[column]]
                for column, value in normalized_values.items()
            ):
                errors.append(
                    f"Item {i}.values must include required columns and match source values "
                    f"of CONTEXT_DATA row '{row_id}'"
                )
                continue
            # Keep source spelling and source values for downstream CSV/SQL use.
            values = {
                column: value for column, value in expected_row.items()
                if column.lower() in normalized_values
            }
            item = {"row_id": row_id, "values": values}

        value_rid = values.get("__rid__")
        if value_rid is not None and value_rid != row_id:
            errors.append(f"Item {i}.values.__rid__ does not match row_id")
            continue

        accepted_row_ids.add(row_id)
        valid_items.append(item)

    if errors:
        shown_errors = errors[:10]
        error_text = "; ".join(shown_errors)
        if len(errors) > len(shown_errors):
            error_text += f"; ... and {len(errors) - len(shown_errors)} more"
        return False, error_text, valid_items

    return True, None, valid_items
