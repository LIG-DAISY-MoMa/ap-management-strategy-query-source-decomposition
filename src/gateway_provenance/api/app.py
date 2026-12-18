#!/usr/bin/env python3
from __future__ import annotations
from dataclasses import asdict, dataclass
import html
import json
import os
import re
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import csv
import shutil
from pathlib import Path
from gateway_provenance.explanation.result_comparison import compare_answers
from collections import defaultdict
from numbers import Real
from gateway_provenance.retrieval.rag_batching import context_window, count_tokens, plan_batches, retrieval_limits
import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from gateway_provenance.retrieval.embedding_strategies import EmbeddingStrategies
from gateway_provenance.explanation.explanation_client import ExplanationClient
import sqlglot
from sqlglot import exp

from gateway_provenance.explanation.explanation_pipeline import run_planner_first_explanation_pipeline, render_explanation_markdown
from gateway_provenance.explanation.json_to_csv import clean_bucket, planner_result_to_csv_files
from gateway_provenance.matching.semantic_join_pipeline import validate_semantic_query, prepare_semantic_joins
from gateway_provenance.matching.semantic_matching import resolve_matching_limits
from gateway_provenance.explanation.row_probability import resolve_row_probabilities, valid_probability, protect_probability_projection
from gateway_provenance.retrieval.faiss_index_manager import FaissIndexManager
from gateway_provenance.pipelines.iterative_join_pipeline import run_iterative_join_pipeline
from gateway_provenance.llm.prompt import build_iterative_join_leaf_prompt, build_leaf_prompt, required_leaf_columns
from gateway_provenance.llm.internal_knowledge import (
    confidence_prompt,
    confidence_retry_suffix,
    extract_json_array_text,
    parse_confidence,
    parse_internal_rows,
)
from gateway_provenance.llm.prompt_internal_knowledge import (
    build_internal_knowledge_prompt,
    build_internal_knowledge_question,
    internal_knowledge_output_columns,
    normalize_internal_result_id,
    uses_plain_internal_results,
)
from gateway_provenance.datasets.tpch_schema_info import SCHEMA_INFO as TPCH_SCHEMA_INFO
from gateway_provenance.planning.planner import build_query_plan
from gateway_provenance.planning.pipeline_recommender import recommend_leaf_pipelines
from gateway_provenance.planning.nl_to_sql import resolve_query
import uuid

from gateway_provenance.api.models import (
    ChatMessage, ChatCompletionRequest, ProvenanceExplainRequest,
    UiPlanRequest, UiLeafPipelineOptions, UiRunRequest,
)
from gateway_provenance.llm.templates import PROMPT_TEMPLATE, EXPLAIN_PROMPT_TEMPLATE, RETRY_SUFFIX
from gateway_provenance.paths import PROJECT_ROOT

app = FastAPI()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# =========================
# Config
# =========================
LOG_PATH = os.getenv("GATEWAY_LOG_PATH", str(PROJECT_ROOT / "artifacts/logs/provsql_gateway_logs.jsonl"))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "200"))
LLM_MAX_TOKENS = max(1, int(os.getenv("LLM_MAX_TOKENS", "8192")))
LLM_API_BASE = os.getenv("LLM_API_BASE", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_MODEL = os.getenv("LLM_API_MODEL", "")
LLM_API_MODEL_ALIASES = [
    item.strip()
    for item in os.getenv("LLM_API_MODEL_ALIASES", "").split(",")
    if item.strip()
]
LLM_SSL_VERIFY = _env_bool("LLM_SSL_VERIFY", True)
LLM_CIRCUIT_BREAKER_SECONDS = float(os.getenv("LLM_CIRCUIT_BREAKER_SECONDS", "300"))
VERBOSE_MODEL_LOGS = _env_bool("VERBOSE_MODEL_LOGS", False)
PLANNER_LLM_PROVIDER = os.getenv("PLANNER_LLM_PROVIDER", "ollama").strip().lower()
PLANNER_LLM_FALLBACK_ENABLED = _env_bool("PLANNER_LLM_FALLBACK_ENABLED", True)
PLANNER_LLM_FALLBACK_MODEL = os.getenv("PLANNER_LLM_FALLBACK_MODEL", "llama3:8b")
PLANNER_LLM_MODEL = os.getenv(
    "PLANNER_LLM_MODEL",
    LLM_API_MODEL if PLANNER_LLM_PROVIDER in {"openai", "openai-compatible"} and LLM_API_MODEL else "llama3:8b",
)
DEFAULT_DATASET = os.getenv("DEFAULT_DATASET", os.getenv("DATASET", "tpch")).strip().lower()
CSV_DIR = os.getenv("CSV_DIR", str(PROJECT_ROOT / "datasets/tpch"))
MAX_CONTEXT_ROWS = int(os.getenv("MAX_CONTEXT_ROWS", "37"))
MAX_TABLES = int(os.getenv("MAX_TABLES", "5"))
INCLUDE_CORRELATED_CONTEXT_ROWS = _env_bool("INCLUDE_CORRELATED_CONTEXT_ROWS", True)
MAX_CORRELATED_CONTEXT_ROWS = int(os.getenv("MAX_CORRELATED_CONTEXT_ROWS", "24"))
GATEWAY_RESPONSE_FORMAT = os.getenv("GATEWAY_RESPONSE_FORMAT", "json").strip().lower()
GATEWAY_MARKDOWN_INCLUDE_RAW = os.getenv("GATEWAY_MARKDOWN_INCLUDE_RAW", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
GATEWAY_MARKDOWN_MAX_ROWS = int(os.getenv("GATEWAY_MARKDOWN_MAX_ROWS", "50"))
GATEWAY_MARKDOWN_MAX_CELL_CHARS = int(os.getenv("GATEWAY_MARKDOWN_MAX_CELL_CHARS", "120"))

OLLAMA_MODEL_BASE = os.getenv("OLLAMA_MODEL_BASE", "llama3:8b")
OLLAMA_MODEL_FT_NL = os.getenv("OLLAMA_MODEL_FT_NL", "llama3-8b-dpo2-sft1-nl:latest")
OLLAMA_MODEL_FT_SQL = os.getenv("OLLAMA_MODEL_FT_SQL", "llama3-8b-dpo1-sft2-sql:latest")

FAISS_INDEX_FOLDER = os.getenv("FAISS_INDEX_FOLDER", str(PROJECT_ROOT / "artifacts/indexes/tpch"))
EMB_MODEL = os.getenv("EMB_MODEL", "sentence-transformers/all-mpnet-base-v2")
EMB_STRATEGY = os.getenv("EMB_STRATEGY", "auto")
EMB_DEVICE = os.getenv("EMB_DEVICE", "auto")
INDEX_TABLES = os.getenv("INDEX_TABLES", "")
INDEX_SET = set(t.strip() for t in INDEX_TABLES.split(",") if t.strip())
BATCH_SIZE = int(os.getenv("INDEX_BATCH_SIZE", "500"))

RELF1_CSV_DIR = os.getenv("RELF1_CSV_DIR", str(PROJECT_ROOT / "datasets/relf1"))
RELF1_FAISS_INDEX_FOLDER = os.getenv("RELF1_FAISS_INDEX_FOLDER", str(PROJECT_ROOT / "artifacts/indexes/relf1_rows_bge_m3_semantic_join"))
RELF1_EMB_MODEL = os.getenv("RELF1_EMB_MODEL", "BAAI/bge-m3")
RELF1_EMB_STRATEGY = os.getenv("RELF1_EMB_STRATEGY", "bge-m3")
RELF1_INDEX_TABLES = os.getenv("RELF1_INDEX_TABLES", "")
RELF1_INDEX_SET = set(t.strip() for t in RELF1_INDEX_TABLES.split(",") if t.strip())
RELF1_SCHEMA_PROFILE = os.getenv("RELF1_SCHEMA_PROFILE", str(PROJECT_ROOT / "datasets/relf1/schema_profile_relf1.json"))

RELARXIV_CSV_DIR = os.getenv("RELARXIV_CSV_DIR", str(PROJECT_ROOT / "datasets/relarxiv"))
RELARXIV_FAISS_INDEX_FOLDER = os.getenv("RELARXIV_FAISS_INDEX_FOLDER", str(PROJECT_ROOT / "artifacts/indexes/relarxiv_bge_m3_is"))
RELARXIV_SCHEMA_PROFILE = os.getenv("RELARXIV_SCHEMA_PROFILE", f"{RELARXIV_CSV_DIR}/schema_profile_relarxiv.json")


EXPLAIN_MODEL = os.getenv("OLLAMA_MODEL_EXPLAIN", "deepseek-r1:70b")
EXPLAIN_MAX_TRIES = int(os.getenv("EXPLAIN_MAX_TRIES", "2"))

RETRIEVER_K = int(os.getenv("RETRIEVER_K", "12"))
MAX_ITERATIVE_RETRIEVALS = int(os.getenv("MAX_ITERATIVE_RETRIEVALS", "2"))
RETRIEVER_CANDIDATE_K = int(os.getenv(
    "RETRIEVER_CANDIDATE_K",
    str(RETRIEVER_K * max(MAX_ITERATIVE_RETRIEVALS, 1)),
))

# Progressive leaf retrieval: candidate budget is the initial top-k.
RETRIEVER_MIN_SIMILARITY = float(os.getenv("RETRIEVER_MIN_SIMILARITY", "0.3"))
if not 0.0 <= RETRIEVER_MIN_SIMILARITY <= 1.0:
    raise ValueError("RETRIEVER_MIN_SIMILARITY must be finite and in [0, 1]")
if RETRIEVER_CANDIDATE_K <= 0:
    raise ValueError("RETRIEVER_CANDIDATE_K must be positive")

# For ap-explanation service:
EXPLANATION_URL = os.getenv("EXPLANATION_URL", "http://explanation_app:5000")
EXPLANATION_ENDPOINT = os.getenv("EXPLANATION_ENDPOINT", "/api/v1/aps/explanation")
EXPLANATION_BUCKET_DIR = Path(os.getenv("EXPLANATION_BUCKET_DIR", "/shared_bucket"))
EXPLANATION_REQUEST_TIMEOUT = float(os.getenv("EXPLANATION_REQUEST_TIMEOUT", "300"))

EXPLANATION_CSV_DELIMITER = os.getenv("EXPLANATION_CSV_DELIMITER", ",")
EXPLANATION_KEEP_ROWNUM = _env_bool("EXPLANATION_KEEP_ROWNUM", True)
EXPLANATION_RESET_FORMULA_STATE = _env_bool("EXPLANATION_RESET_FORMULA_STATE", False)
EXPLANATION_POSTGRES_HOST = os.getenv("EXPLANATION_POSTGRES_HOST", "postgres-provsql")
EXPLANATION_POSTGRES_PORT = int(os.getenv("EXPLANATION_POSTGRES_PORT", "5432"))
EXPLANATION_POSTGRES_DB = os.getenv("EXPLANATION_POSTGRES_DB", "mathe")
EXPLANATION_POSTGRES_USER = os.getenv("EXPLANATION_POSTGRES_USER", "provdemo")
EXPLANATION_POSTGRES_PASSWORD = os.getenv("EXPLANATION_POSTGRES_PASSWORD", "provdemo")

# una pipeline explanation alla volta per evitare che due pipeline concorrenti scrivano i csv nella stessa cartella del bucket
_EXPLANATION_PIPELINE_LOCK = threading.Lock()
_LLM_CIRCUIT_LOCK = threading.Lock()
_LLM_CIRCUIT_OPEN_UNTIL = 0.0
_LLM_CIRCUIT_LAST_ERROR = ""
RAG_PIPELINE_ID = "rag"
LLM_INTERNAL_PIPELINE_ID = "llm-internal"
SQL_TABLE_PIPELINE_ID = "sql-table"
# Legacy constants remain internal compatibility shims for older API clients.
PLANNER_ONLY_MODEL_ID = RAG_PIPELINE_ID
PLANNER_ONLY_PUSHDOWN_MODEL_ID = "rag-pushdown"
PLANNER_ONLY_EXPLANATION_MODEL_ID = "rag-explanation"
ITERATIVE_PIPELINE_MODEL_ID = "rag-iterative"
PLANNER_ONLY_ALIASES = {
    "planner only": RAG_PIPELINE_ID,
    "planner-only": RAG_PIPELINE_ID,
    "planner-first": RAG_PIPELINE_ID,
    "planner_first": RAG_PIPELINE_ID,
    "planner only pushdown": PLANNER_ONLY_PUSHDOWN_MODEL_ID,
    "planner-only-pushdown": PLANNER_ONLY_PUSHDOWN_MODEL_ID,
    "planner-first-pushdown": PLANNER_ONLY_PUSHDOWN_MODEL_ID,
    "planner_first_pushdown": PLANNER_ONLY_PUSHDOWN_MODEL_ID,
    "planner only-explanation": PLANNER_ONLY_EXPLANATION_MODEL_ID,
    "planner-only-explanation": PLANNER_ONLY_EXPLANATION_MODEL_ID,
    "planner-first-explanation": PLANNER_ONLY_EXPLANATION_MODEL_ID,
    "planner_first_explanation": PLANNER_ONLY_EXPLANATION_MODEL_ID,
    "iterative join aware": ITERATIVE_PIPELINE_MODEL_ID,
    "iterative-join-aware": ITERATIVE_PIPELINE_MODEL_ID,
    "internal-knowledge": LLM_INTERNAL_PIPELINE_ID,
    "internal knowledge": LLM_INTERNAL_PIPELINE_ID,
    "llm internal": LLM_INTERNAL_PIPELINE_ID,
    "sql table": SQL_TABLE_PIPELINE_ID,
}


def _canonical_pipeline_id(pipeline: Optional[str]) -> str:
    pipeline_id = (pipeline or PLANNER_ONLY_MODEL_ID).strip().lower()
    return PLANNER_ONLY_ALIASES.get(pipeline_id, pipeline_id)


def _canonical_model_id(model: str) -> str:
    model_id = (model or "").strip()
    return PLANNER_ONLY_ALIASES.get(model_id.lower(), model_id)


# Mapping "UI model id" -> "Ollama model name".
MODEL_ROUTING: Dict[str, str] = {
    "base-llama3-8b": os.getenv("OLLAMA_MODEL_BASE", "llama3:8b"),
    "best-ft-llama3-8b-nl": os.getenv("OLLAMA_MODEL_FT_NL", "llama3-8b-dpo2-sft1-nl:latest"),
    "best-ft-llama3-8b-sql": os.getenv("OLLAMA_MODEL_FT_SQL", "llama3-8b-dpo1-sft2-sql:latest"),
    PLANNER_ONLY_MODEL_ID: PLANNER_LLM_MODEL
    if PLANNER_LLM_PROVIDER in {"openai", "openai-compatible"}
    else os.getenv("OLLAMA_MODEL_PLANNER_FIRST", PLANNER_LLM_MODEL),
    PLANNER_ONLY_PUSHDOWN_MODEL_ID: PLANNER_LLM_MODEL
    if PLANNER_LLM_PROVIDER in {"openai", "openai-compatible"}
    else os.getenv("OLLAMA_MODEL_PLANNER_FIRST_PUSHDOWN", PLANNER_LLM_MODEL),
    PLANNER_ONLY_EXPLANATION_MODEL_ID: PLANNER_LLM_MODEL
    if PLANNER_LLM_PROVIDER in {"openai", "openai-compatible"}
    else os.getenv("OLLAMA_MODEL_PLANNER_FIRST_EXPLANATION", PLANNER_LLM_MODEL),
    LLM_INTERNAL_PIPELINE_ID: os.getenv("OLLAMA_MODEL_INTERNAL_KNOWLEDGE", "llama3:8b"),
    SQL_TABLE_PIPELINE_ID: os.getenv("OLLAMA_MODEL_BASE", "llama3:8b"),
    ITERATIVE_PIPELINE_MODEL_ID: os.getenv("OLLAMA_MODEL_ITERATIVE_PIPELINE", PLANNER_LLM_MODEL),
}
for alias, canonical in PLANNER_ONLY_ALIASES.items():
    MODEL_ROUTING.setdefault(alias, MODEL_ROUTING[canonical])

# Exposing only the UI model ids in the /v1/models endpoint.
EXPOSED_MODEL_IDS = [
    "base-llama3-8b",
    "best-ft-llama3-8b-nl",
    "best-ft-llama3-8b-sql",
    RAG_PIPELINE_ID,
    LLM_INTERNAL_PIPELINE_ID,
    SQL_TABLE_PIPELINE_ID,
]
EXPOSED_MODELS = [{"id": mid, "object": "model"} for mid in EXPOSED_MODEL_IDS]


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    csv_dir: str
    faiss_index_folder: str
    emb_model: str
    emb_strategy: str
    index_set: set[str]
    schema_info: Dict[str, Any]


@dataclass
class DatasetRuntime:
    csv_cache: Dict[str, List[Dict[str, Any]]]
    csv_loaded: bool
    csv_rid_index: Dict[str, Dict[str, int]]
    global_rid_index: Dict[str, Tuple[str, int]]
    embeddings: Optional[EmbeddingStrategies]
    faiss_manager: Optional[FaissIndexManager]

def _schema_info_from_profile(profile_path: str, csv_dir: Optional[str] = None) -> Dict[str, Any]:
    path = Path(profile_path)
    if not path.exists():
        return {}

    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[dataset] Could not read schema profile {profile_path}: {exc}", flush=True)
        return {}

    tables = profile.get("tables") or {}
    foreign_key_candidates = profile.get("foreign_key_candidates") or []
    schema_info: Dict[str, Any] = {}

    for table, info in tables.items():
        if not info.get("columns") and csv_dir:
            source = next((p for p in Path(csv_dir).glob("*.csv") if p.stem.lower() == table), None)
            if source is not None:
                with source.open(encoding="utf-8", newline="") as stream:
                    info["columns"] = {col: {} for col in next(csv.reader(stream))}
        columns = [
            col
            for col, col_info in (info.get("columns") or {}).items()
            if not col.endswith("_rownum") and not bool(col_info.get("is_provenance"))
        ]
        column_types = {
            str(col): str(col_info.get("type") or "").strip().lower()
            for col, col_info in (info.get("columns") or {}).items()
            if not str(col).endswith("_rownum")
            and isinstance(col_info, dict)
            and not bool(col_info.get("is_provenance"))
        }
        row_id = next(
            (col for col in (info.get("columns") or {}) if col.endswith("_rownum")),
            f"{table}_rownum",
        )
        primary_key: Any = None
        pk_candidates = info.get("primary_key_candidates") or []
        if pk_candidates:
            pk_cols = [
                col
                for col in (pk_candidates[0].get("columns") or [])
                if not str(col).endswith("_rownum")
            ]
            if len(pk_cols) == 1:
                primary_key = pk_cols[0]
            elif pk_cols:
                primary_key = pk_cols

        schema_info[table] = {
            "columns": columns,
            "column_types": column_types,
            "primary_key": primary_key,
            "row_id": row_id,
            "foreign_keys": {},
            "relationship_descriptions": info.get("relationship_descriptions") or {},
        }

    for fk in foreign_key_candidates:
        from_table = fk.get("from_table")
        if from_table not in schema_info:
            continue
        from_cols = fk.get("from_columns") or []
        to_table = fk.get("to_table")
        to_cols = fk.get("to_columns") or []
        for from_col, to_col in zip(from_cols, to_cols):
            schema_info[from_table]["foreign_keys"][from_col] = f"{to_table}.{to_col}"

    return schema_info


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "mathe": DatasetConfig(
        name="mathe",
        csv_dir=os.getenv("MATHE_CSV_DIR", str(PROJECT_ROOT / "datasets/mathe/csv")),
        faiss_index_folder=os.getenv("MATHE_FAISS_INDEX_FOLDER", str(PROJECT_ROOT / "artifacts/indexes/mathe_rows_bge_m3")),
        emb_model="BAAI/bge-m3",
        emb_strategy="bge-m3",
        index_set=set(),
        schema_info=_schema_info_from_profile(
            os.getenv("MATHE_SCHEMA_PROFILE", f"{os.getenv('MATHE_CSV_DIR', str(PROJECT_ROOT / 'datasets/mathe/csv'))}/schema_profile_mathe.json")
        ),
    ),
    "tpch": DatasetConfig(
        name="tpch",
        csv_dir=CSV_DIR,
        faiss_index_folder=FAISS_INDEX_FOLDER,
        emb_model=EMB_MODEL,
        emb_strategy=EMB_STRATEGY,
        index_set=INDEX_SET,
        schema_info=TPCH_SCHEMA_INFO,
    ),
    "relf1": DatasetConfig(
        name="relf1",
        csv_dir=RELF1_CSV_DIR,
        faiss_index_folder=RELF1_FAISS_INDEX_FOLDER,
        emb_model=RELF1_EMB_MODEL,
        emb_strategy=RELF1_EMB_STRATEGY,
        index_set=RELF1_INDEX_SET,
        schema_info=_schema_info_from_profile(RELF1_SCHEMA_PROFILE),
    ),
    "rel_arxiv": DatasetConfig(
        name="rel_arxiv",
        csv_dir=RELARXIV_CSV_DIR,
        faiss_index_folder=RELARXIV_FAISS_INDEX_FOLDER,
        emb_model="BAAI/bge-m3",
        emb_strategy="bge-m3",
        index_set=set(),
        schema_info=_schema_info_from_profile(RELARXIV_SCHEMA_PROFILE, RELARXIV_CSV_DIR),
    ),
}
DATASET_ALIASES = {
    "relarxiv": "rel_arxiv",
    "rel-arxiv": "rel_arxiv",
    "rel-f1": "relf1",
    "rel_f1": "relf1",
    "f1": "relf1",
    "formula1": "relf1",
    "tpc-h": "tpch",
    "tpc_h": "tpch",
}

_DATASET_RUNTIMES: Dict[str, DatasetRuntime] = {}
_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def _identifier_needs_quotes(identifier: str) -> bool:
    return not bool(_IDENTIFIER_RE.match(identifier)) or identifier.upper() in {
        "ALL",
        "ANALYSE",
        "ANALYZE",
        "AND",
        "ANY",
        "ARRAY",
        "AS",
        "ASC",
        "ASYMMETRIC",
        "BOTH",
        "CASE",
        "CAST",
        "CHECK",
        "COLLATE",
        "COLUMN",
        "CONSTRAINT",
        "CREATE",
        "CURRENT_CATALOG",
        "CURRENT_DATE",
        "CURRENT_ROLE",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
        "CURRENT_USER",
        "DEFAULT",
        "DEFERRABLE",
        "DESC",
        "DISTINCT",
        "DO",
        "ELSE",
        "END",
        "EXCEPT",
        "FALSE",
        "FETCH",
        "FOR",
        "FOREIGN",
        "FROM",
        "GRANT",
        "GROUP",
        "HAVING",
        "IN",
        "INITIALLY",
        "INTERSECT",
        "INTO",
        "LATERAL",
        "LEADING",
        "LIMIT",
        "LOCALTIME",
        "LOCALTIMESTAMP",
        "NOT",
        "NULL",
        "OFFSET",
        "ON",
        "ONLY",
        "OR",
        "ORDER",
        "PLACING",
        "PRIMARY",
        "REFERENCES",
        "RETURNING",
        "SELECT",
        "SESSION_USER",
        "SOME",
        "SYMMETRIC",
        "TABLE",
        "THEN",
        "TO",
        "TRAILING",
        "TRUE",
        "UNION",
        "UNIQUE",
        "USER",
        "USING",
        "VARIADIC",
        "WHEN",
        "WHERE",
        "WINDOW",
        "WITH",
    }


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _normalize_dataset(dataset: Optional[str]) -> str:
    name = (dataset or DEFAULT_DATASET or "tpch").strip().lower()
    name = DATASET_ALIASES.get(name, name)
    if name not in DATASET_CONFIGS:
        known = ", ".join(sorted(DATASET_CONFIGS))
        raise ValueError(f"Unknown dataset '{dataset}'. Use one of: {known}")
    return name


def _dataset_config(dataset: Optional[str] = None) -> DatasetConfig:
    return DATASET_CONFIGS[_normalize_dataset(dataset)]


def _dataset_columns_requiring_quotes(dataset: Optional[str] = None) -> set[str]:
    config = _dataset_config(dataset)
    columns: set[str] = set()
    for table_info in config.schema_info.values():
        if not isinstance(table_info, dict):
            continue
        for column in table_info.get("columns") or []:
            column_name = str(column)
            if _identifier_needs_quotes(column_name):
                columns.add(column_name)
        row_id = table_info.get("row_id")
        if row_id and _identifier_needs_quotes(str(row_id)):
            columns.add(str(row_id))
    return columns


def _dataset_numeric_columns(dataset: Optional[str] = None) -> set[str]:
    config = _dataset_config(dataset)
    numeric_types = {"decimal", "double", "float", "integer", "number", "numeric", "real"}
    columns: set[str] = set()
    for table_info in config.schema_info.values():
        if not isinstance(table_info, dict):
            continue
        for column_name, column_type in (table_info.get("column_types") or {}).items():
            if str(column_type or "").strip().lower() in numeric_types:
                columns.add(str(column_name))
        columns_info = table_info.get("columns") or {}
        if isinstance(columns_info, dict):
            for column_name, column_info in columns_info.items():
                if not isinstance(column_info, dict):
                    continue
                if str(column_info.get("type") or "").strip().lower() in numeric_types:
                    columns.add(str(column_name))
    return columns


def _quote_sql_columns_for_dataset(sql_query: str, dataset: Optional[str] = None) -> str:
    columns_to_quote = _dataset_columns_requiring_quotes(dataset)
    if not columns_to_quote:
        return sql_query

    out: List[str] = []
    index = 0
    length = len(sql_query)

    while index < length:
        char = sql_query[index]

        if char == "'":
            start = index
            index += 1
            while index < length:
                if sql_query[index] == "'":
                    index += 1
                    if index < length and sql_query[index] == "'":
                        index += 1
                        continue
                    break
                index += 1
            out.append(sql_query[start:index])
            continue

        if char == '"':
            start = index
            index += 1
            while index < length:
                if sql_query[index] == '"':
                    index += 1
                    if index < length and sql_query[index] == '"':
                        index += 1
                        continue
                    break
                index += 1
            out.append(sql_query[start:index])
            continue

        if char == "-" and index + 1 < length and sql_query[index + 1] == "-":
            end = sql_query.find("\n", index + 2)
            if end == -1:
                out.append(sql_query[index:])
                break
            out.append(sql_query[index:end])
            index = end
            continue

        if char == "/" and index + 1 < length and sql_query[index + 1] == "*":
            end = sql_query.find("*/", index + 2)
            if end == -1:
                out.append(sql_query[index:])
                break
            out.append(sql_query[index : end + 2])
            index = end + 2
            continue

        if char == "$":
            match = re.match(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$", sql_query[index:])
            if match:
                tag = match.group(0)
                end = sql_query.find(tag, index + len(tag))
                if end != -1:
                    out.append(sql_query[index : end + len(tag)])
                    index = end + len(tag)
                    continue

        if char.isalpha() or char == "_":
            start = index
            index += 1
            while index < length and (
                sql_query[index].isalnum() or sql_query[index] in {"_", "$"}
            ):
                index += 1
            identifier = sql_query[start:index]
            if identifier in columns_to_quote:
                out.append(_quote_identifier(identifier))
            else:
                out.append(identifier)
            continue

        out.append(char)
        index += 1

    return "".join(out)


_SQL_IDENTIFIER_TOKEN = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:""|[^"])+")'
_SQL_COLUMN_REF = rf'(?:{_SQL_IDENTIFIER_TOKEN}\s*\.\s*)?{_SQL_IDENTIFIER_TOKEN}'
_SQL_NUMERIC_LITERAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_SQL_COMPARISON_OP = r"=|<>|!=|<=|>=|<|>"
_CSV_TEXT_LEFT_COMPARISON_RE = re.compile(
    rf"(?<![A-Za-z0-9_$.:])(?P<col>{_SQL_COLUMN_REF})(?P<space1>\s*)(?P<op>{_SQL_COMPARISON_OP})(?P<space2>\s*)"
    rf"(?P<num>{_SQL_NUMERIC_LITERAL})(?![A-Za-z0-9_$.])"
)
_CSV_TEXT_RIGHT_COMPARISON_RE = re.compile(
    rf"(?<![A-Za-z0-9_$.])(?P<num>{_SQL_NUMERIC_LITERAL})(?P<space1>\s*)"
    rf"(?P<op>{_SQL_COMPARISON_OP})(?P<space2>\s*)(?P<col>{_SQL_COLUMN_REF})"
)
_CSV_TEXT_IN_RE = re.compile(
    rf"(?<![A-Za-z0-9_$.:])(?P<col>{_SQL_COLUMN_REF})(?P<space>\s+)(?P<not>NOT\s+)?IN\s*\((?P<items>[^()]+)\)",
    flags=re.IGNORECASE,
)
_CSV_TEXT_NUMERIC_LIST_ITEM_RE = re.compile(
    rf"(?<![A-Za-z0-9_$.']){_SQL_NUMERIC_LITERAL}(?![A-Za-z0-9_$.'])"
)


def _sql_column_name(column_ref: str) -> str:
    token = column_ref.split(".")[-1].strip()
    if token.startswith('"') and token.endswith('"'):
        return token[1:-1].replace('""', '"')
    return token


def _sql_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _cast_sql_column_numeric(column_ref: str) -> str:
    if "::" in column_ref:
        return column_ref
    return f"{column_ref}::numeric"


def _rewrite_csv_text_numeric_comparisons_in_code(sql_code: str, dataset: Optional[str]) -> str:
    numeric_columns = _dataset_numeric_columns(dataset)

    def replace_left(match: re.Match[str]) -> str:
        col = match.group("col")
        num = match.group("num")
        if _sql_column_name(col) in numeric_columns:
            lhs = _cast_sql_column_numeric(col)
            rhs = num
        else:
            lhs = col
            rhs = _sql_string_literal(num)
        return f"{lhs}{match.group('space1')}{match.group('op')}{match.group('space2')}{rhs}"

    def replace_right(match: re.Match[str]) -> str:
        col = match.group("col")
        num = match.group("num")
        if _sql_column_name(col) in numeric_columns:
            lhs = num
            rhs = _cast_sql_column_numeric(col)
        else:
            lhs = _sql_string_literal(num)
            rhs = col
        return f"{lhs}{match.group('space1')}{match.group('op')}{match.group('space2')}{rhs}"

    def replace_in(match: re.Match[str]) -> str:
        col = match.group("col")
        items = match.group("items")
        if _sql_column_name(col) in numeric_columns:
            rewritten_items = items
            rewritten_col = _cast_sql_column_numeric(col)
        else:
            rewritten_items = _CSV_TEXT_NUMERIC_LIST_ITEM_RE.sub(
                lambda item_match: _sql_string_literal(item_match.group(0)),
                items,
            )
            rewritten_col = col
        not_sql = match.group("not") or ""
        return f"{rewritten_col}{match.group('space')}{not_sql}IN ({rewritten_items})"

    sql_code = _CSV_TEXT_LEFT_COMPARISON_RE.sub(replace_left, sql_code)
    sql_code = _CSV_TEXT_RIGHT_COMPARISON_RE.sub(replace_right, sql_code)
    return _CSV_TEXT_IN_RE.sub(replace_in, sql_code)


def _rewrite_csv_text_numeric_comparisons(sql_query: str, dataset: Optional[str] = None) -> str:
    out: List[str] = []
    index = 0
    length = len(sql_query)

    while index < length:
        start = index
        while index < length:
            char = sql_query[index]
            if char == "'":
                break
            if char == "-" and index + 1 < length and sql_query[index + 1] == "-":
                break
            if char == "/" and index + 1 < length and sql_query[index + 1] == "*":
                break
            if char == "$":
                match = re.match(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$", sql_query[index:])
                if match:
                    break
            index += 1

        if index > start:
            out.append(_rewrite_csv_text_numeric_comparisons_in_code(sql_query[start:index], dataset))
            continue

        char = sql_query[index]
        if char == "'":
            index += 1
            while index < length:
                if sql_query[index] == "'":
                    index += 1
                    if index < length and sql_query[index] == "'":
                        index += 1
                        continue
                    break
                index += 1
            out.append(sql_query[start:index])
            continue

        if char == "-" and index + 1 < length and sql_query[index + 1] == "-":
            end = sql_query.find("\n", index + 2)
            if end == -1:
                out.append(sql_query[index:])
                break
            out.append(sql_query[index:end])
            index = end
            continue

        if char == "/" and index + 1 < length and sql_query[index + 1] == "*":
            end = sql_query.find("*/", index + 2)
            if end == -1:
                out.append(sql_query[index:])
                break
            out.append(sql_query[index : end + 2])
            index = end + 2
            continue

        match = re.match(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$", sql_query[index:])
        if match:
            tag = match.group(0)
            end = sql_query.find(tag, index + len(tag))
            if end == -1:
                out.append(sql_query[index:])
                break
            out.append(sql_query[index : end + len(tag)])
            index = end + len(tag)
            continue

        out.append(char)
        index += 1

    return "".join(out)


def _service_sql_for_dataset(sql_query: str, dataset: Optional[str] = None) -> str:
    quoted_sql = _quote_sql_columns_for_dataset(sql_query, dataset)
    return _rewrite_csv_text_numeric_comparisons(quoted_sql, dataset)


def _dataset_runtime(dataset: Optional[str] = None) -> DatasetRuntime:
    name = _normalize_dataset(dataset)
    runtime = _DATASET_RUNTIMES.get(name)
    if runtime is None:
        runtime = DatasetRuntime(
            csv_cache={},
            csv_loaded=False,
            csv_rid_index={},
            global_rid_index={},
            embeddings=None,
            faiss_manager=None,
        )
        _DATASET_RUNTIMES[name] = runtime
    return runtime


#Fixed prompt, user insert QUESTION and CONTEXT_DATA is retrieved 

# EXPLANATION TEMPLATE
# Retry prompt (only if the first output was not a valid JSON array)

# =========================
# OpenAI-compatible request schema
# =========================


# =========================
# Debug state
# =========================
_LAST_DEBUG: Dict[str, Any] = {}
_LAST_EXPLAIN_DEBUG: Dict[str, Any] = {}
# =========================
# Helpers
# =========================

def _get_embeddings(dataset: Optional[str] = None) -> EmbeddingStrategies:
    config = _dataset_config(dataset)
    runtime = _dataset_runtime(config.name)
    if runtime.embeddings is None:
        runtime.embeddings = EmbeddingStrategies(
            model_name=config.emb_model,
            strategy=config.emb_strategy,
            device=EMB_DEVICE,
            batch_size=BATCH_SIZE,
        )
    return runtime.embeddings

def _now() -> int:
    return int(time.time())

def _log_event(event: Dict[str, Any]) -> None:
    event["ts"] = _now()
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

def _set_last_debug(**kwargs) -> None:
    global _LAST_DEBUG
    _LAST_DEBUG = {
        **kwargs,
        "updated_at": _now(),
    }

def _set_last_explain_debug(**kwargs) -> None:
    global _LAST_EXPLAIN_DEBUG
    _LAST_EXPLAIN_DEBUG = {
        **kwargs,
        "updated_at": _now(),
    }
def _extract_user_question(messages: List[ChatMessage]) -> str:
    user_msgs = [m.content for m in messages if m.role == "user"]
    return (user_msgs[-1] if user_msgs else "").strip()

def _ollama_generate(model: str, prompt: str, temperature: float, max_output_tokens: Optional[int] = None) -> str:
    url = f"{OLLAMA_HOST}/api/generate"
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": max_output_tokens if max_output_tokens is not None else LLM_MAX_TOKENS,
        },
    }
    try:
        r = requests.post(url, json=payload, timeout=LLM_TIMEOUT)
        if not r.ok:
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text}")
        data = r.json()
        if data.get("done_reason") == "length":
            raise OutputTokenLimitError("Model output reached the token limit")
        return data.get("response", "")
    except GenerationLimitError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed calling Ollama model '{model}' at {url}: {e}")

def _model_error_details(error: Exception) -> Dict[str, Any]:
    reason = str(error)
    if LLM_API_KEY:
        reason = reason.replace(LLM_API_KEY, "[REDACTED]")
    return {"error_type": type(error).__name__, "reason": reason[:2000]}


class GenerationLimitError(RuntimeError):
    """A response was stopped before it could become a valid result."""


class OutputTokenLimitError(GenerationLimitError):
    """Provider explicitly reported output-token exhaustion; callers may split input."""

    output_token_limit = True


def _has_repeating_tail(text: str) -> bool:
    # Require four exact cycles of substantial text. Inspect a bounded suffix;
    # shared keys and ordinary duplicate rows alone should not trip this guard.
    tail = text[-8192:]
    for width in range(128, min(2048, len(tail) // 4) + 1):
        block = tail[-width:]
        if tail.endswith(block * 4):
            return True
    return False


def _openai_compatible_generate(
    model: str, prompt: str, temperature: float,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    max_output_tokens: Optional[int] = None,
) -> str:
    if not LLM_API_BASE:
        raise RuntimeError("LLM_API_BASE is required when PLANNER_LLM_PROVIDER=openai")

    url = f"{LLM_API_BASE}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    model_candidates = [model, *LLM_API_MODEL_ALIASES]
    if "/" in model:
        model_candidates.append(model.rsplit("/", 1)[-1])
    model_candidates = list(dict.fromkeys(model_candidates))

    last_error = ""
    for model_candidate in model_candidates:
        payload: Dict[str, Any] = {
            "model": model_candidate,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": status_event is not None,
            "max_tokens": max_output_tokens if max_output_tokens is not None else LLM_MAX_TOKENS,
        }
        # This proxy deployment only accepts its default temperature (1).
        if model_candidate.rsplit("/", 1)[-1] == "aws_gpt-5.6-sol":
            payload.pop("temperature", None)
        started_at = time.monotonic()
        try:
            r = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=LLM_TIMEOUT,
                verify=LLM_SSL_VERIFY,
                stream=status_event is not None,
            )
        except requests.RequestException as exc:
            _log_event({
                "type": "llm_api_request_failed", "model": model_candidate,
                **_model_error_details(exc),
                "connect_timeout_seconds": LLM_TIMEOUT,
                "read_timeout_seconds": LLM_TIMEOUT,
                "duration_seconds": round(time.monotonic() - started_at, 4),
            })
            raise
        if not r.ok:
            last_error = f"LLM API error {r.status_code} for model '{model_candidate}': {r.text}"
            _log_event({
                "type": "llm_api_request_failed", "model": model_candidate,
                "http_status": r.status_code,
                **_model_error_details(RuntimeError(last_error)),
                "duration_seconds": round(time.monotonic() - started_at, 4),
            })
            continue
        if status_event is not None:
            stream_id = uuid.uuid4().hex
            metadata = {"stream_id": stream_id, "model": model_candidate,
                        "model_provider": "openai", "request_status": "streaming"}
            status_event("model_stream_start", {
                **metadata, "message": f"Receiving live output from {model_candidate}.",
            })
            content_parts = []
            completed = False
            answer_tail = ""
            chars_since_check = 0

            def packets():
                data_lines = []
                for line in r.iter_lines(chunk_size=1):
                    if isinstance(line, bytes):
                        line = line.decode("utf-8")
                    if not line:
                        if data_lines:
                            yield "\n".join(data_lines)
                            data_lines = []
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                if data_lines:
                    yield "\n".join(data_lines)

            try:
                for packet in packets():
                    if packet == "[DONE]":
                        completed = True
                        break
                    data = json.loads(packet)
                    if data.get("error"):
                        raise RuntimeError(f"LLM stream error: {data['error']}")
                    choices = data.get("choices") or []
                    if not choices:
                        continue  # Usage-only chunks carry no text.
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    for channel, text in (("reasoning", reasoning), ("answer", delta.get("content"))):
                        if not isinstance(text, str) or not text:
                            continue
                        if channel == "answer":
                            content_parts.append(text)
                            answer_tail = (answer_tail + text)[-8192:]
                            chars_since_check += len(text)
                            if chars_since_check >= 256:
                                chars_since_check = 0
                                if _has_repeating_tail(answer_tail):
                                    raise GenerationLimitError("Sustained repetition detected in model output")
                        status_event("model_stream_delta", {
                            **metadata, "channel": channel, "text": text,
                        })
                    if choice.get("finish_reason") == "length":
                        raise OutputTokenLimitError("Model output reached the token limit")
                    if choice.get("finish_reason") is not None:
                        completed = True
                        break
                if not completed:
                    raise RuntimeError("LLM stream ended before completion")
            except Exception as exc:
                status_event("model_stream_end", {
                    **metadata, "request_status": "failed",
                    "message": f"Stream from {model_candidate} stopped: {_model_error_details(exc)['reason']}. Partial output is not a result.",
                })
                raise
            finally:
                r.close()
            status_event("model_stream_end", {
                **metadata, "request_status": "response_received",
                "message": f"Stream from {model_candidate} complete.",
            })
            return "".join(content_parts)
        data = r.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM API returned no choices: {data}")
        if choices[0].get("finish_reason") == "length":
            raise OutputTokenLimitError("Model output reached the token limit")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None:
            content = choices[0].get("text")
        return content or ""

    raise RuntimeError(
        f"Failed calling LLM model '{model}' at {url}. Tried {model_candidates}. Last error: {last_error}"
    )


def _llm_circuit_status() -> Tuple[bool, str, int]:
    with _LLM_CIRCUIT_LOCK:
        remaining = max(int(_LLM_CIRCUIT_OPEN_UNTIL - time.monotonic()), 0)
        return remaining > 0, _LLM_CIRCUIT_LAST_ERROR, remaining


def _open_llm_circuit(error: Exception) -> None:
    global _LLM_CIRCUIT_OPEN_UNTIL, _LLM_CIRCUIT_LAST_ERROR
    with _LLM_CIRCUIT_LOCK:
        _LLM_CIRCUIT_OPEN_UNTIL = time.monotonic() + LLM_CIRCUIT_BREAKER_SECONDS
        _LLM_CIRCUIT_LAST_ERROR = str(error)


def _close_llm_circuit() -> None:
    global _LLM_CIRCUIT_OPEN_UNTIL, _LLM_CIRCUIT_LAST_ERROR
    with _LLM_CIRCUIT_LOCK:
        _LLM_CIRCUIT_OPEN_UNTIL = 0.0
        _LLM_CIRCUIT_LAST_ERROR = ""

def _generate_model(
    provider: str,
    model: str,
    prompt: str,
    temperature: float,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    max_output_tokens: Optional[int] = None,
) -> str:
    provider = provider.strip().lower()
    if provider in {"openai", "openai-compatible"}:
        circuit_open, circuit_error, circuit_remaining = _llm_circuit_status()
        try:
            if circuit_open:
                raise RuntimeError(
                    f"LLM endpoint circuit is open for {circuit_remaining}s after: {circuit_error}"
                )
            request_started_at = time.monotonic()
            output = _openai_compatible_generate(
                model, prompt, temperature, status_event=status_event,
                **({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}),
            )
            _close_llm_circuit()
            if status_event:
                status_event("model_response_received", {
                    "message": f"Response received from {model}.",
                    "model": model,
                    "model_provider": provider,
                    "request_status": "response_received",
                    "duration_seconds": round(time.monotonic() - request_started_at, 4),
                })
            return output
        except GenerationLimitError:
            # Bad generation is retryable, not an endpoint outage.
            raise
        except Exception as primary_error:
            if not circuit_open:
                _open_llm_circuit(primary_error)
            failure_details = {
                "requested_model": model, "requested_provider": provider,
                **_model_error_details(primary_error),
                "primary_attempted": not circuit_open,
                "circuit_remaining_seconds": _llm_circuit_status()[2],
                "fallback_enabled": PLANNER_LLM_FALLBACK_ENABLED,
            }
            _log_event({"type": "llm_primary_unavailable", **failure_details})
            if not PLANNER_LLM_FALLBACK_ENABLED:
                raise
            _log_event({
                "type": "model_fallback_start", **failure_details,
                "model": PLANNER_LLM_FALLBACK_MODEL, "model_provider": "ollama",
            })
            if status_event:
                status_event("model_fallback_start", {
                    "message": (
                        f"{model} unavailable: {failure_details['reason']}. "
                        f"Falling back to Ollama {PLANNER_LLM_FALLBACK_MODEL}."
                    ),
                    **failure_details,
                    "model": PLANNER_LLM_FALLBACK_MODEL,
                    "model_provider": "ollama",
                    "request_status": "fallback_started",
                })
            try:
                fallback_started_at = time.monotonic()
                if (max_output_tokens is not None
                        and count_tokens(prompt) + max_output_tokens + 256 > context_window("ollama")):
                    raise RuntimeError("Fallback model has a smaller context window; rerun with the Ollama provider "
                                       "to rebuild batches for its window")
                output = _ollama_generate(PLANNER_LLM_FALLBACK_MODEL, prompt, temperature,
                    **({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}))
            except Exception as fallback_error:
                _log_event({
                    "type": "model_fallback_failed", "model": PLANNER_LLM_FALLBACK_MODEL,
                    "model_provider": "ollama", **_model_error_details(fallback_error),
                })
                raise RuntimeError(
                    f"Primary LLM failed ({primary_error}); Ollama fallback "
                    f"'{PLANNER_LLM_FALLBACK_MODEL}' also failed ({fallback_error})"
                ) from fallback_error
            if status_event:
                status_event("model_response_received", {
                    "message": f"Response received from Ollama {PLANNER_LLM_FALLBACK_MODEL}.",
                    "model": PLANNER_LLM_FALLBACK_MODEL,
                    "model_provider": "ollama",
                    "request_status": "response_received",
                    "duration_seconds": round(time.monotonic() - fallback_started_at, 4),
                })
            return output
    if provider == "ollama":
        request_started_at = time.monotonic()
        output = _ollama_generate(model, prompt, temperature,
            **({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}))
        if status_event:
            status_event("model_response_received", {
                "message": f"Response received from Ollama {model}.",
                "model": model,
                "model_provider": provider,
                "request_status": "response_received",
                "duration_seconds": round(time.monotonic() - request_started_at, 4),
            })
        return output
    raise RuntimeError(f"Unsupported model provider: {provider}")

def _is_valid_json_array(text: str) -> Tuple[bool, Optional[str]]:
    """
    Return True if text is a valid JSON array, False otherwise. If False, also return an error message.
    """
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return True, None
        return False, "Root JSON is not an array"
    except Exception as e:
        return False, str(e)

_extract_json_array_text = extract_json_array_text

def _call_model_with_retry(
    ollama_model: str,
    base_prompt: str,
    temperature: float,
    provider: str = "ollama",
    max_tries: int = 2,
    validator: Optional[Callable[[str], Tuple[bool, Optional[str]]]] = None,
    scorer: Optional[Callable[[str], int]] = None,
    retry_suffix: str = RETRY_SUFFIX,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    prompt_sink: Optional[List[str]] = None,
    max_output_tokens: Optional[int] = None,
    context_tokens: Optional[int] = None,
    split_on_output_limit: bool = False,
) -> str:
    """
    Call to the model with the given prompt. If the output is not a valid JSON array, retry up to max_tries times by appending the RETRY_SUFFIX to the prompt.
    """
    prompt = base_prompt
    if VERBOSE_MODEL_LOGS:
        print("\n========== PROMPT START ==========\n", flush=True)
        print(prompt, flush=True)
        print("\n========== PROMPT END ==========\n", flush=True)
    else:
        print(f"[MODEL] prompt_chars={len(prompt)} model={ollama_model}", flush=True)
    last = ""
    best = ""
    best_score = -1
    validate = validator or _is_valid_json_array
    for attempt in range(1, max_tries + 1):
        if context_tokens is not None and (
                count_tokens(prompt) + (max_output_tokens or LLM_MAX_TOKENS) + 256 > context_tokens):
            raise ValueError("RAG prompt including retry text exceeds the configured context window")

        if prompt_sink is not None:
            prompt_sink.append(prompt)
        attempt_started_at = time.monotonic()
        if status_event:
            status_event("generation_prompt", {
                "message": f"Generation prompt ready for attempt {attempt}.",
                "prompt": prompt,
                "attempt": attempt,
                "model": ollama_model,
                "model_provider": provider,
            })
            status_event("model_request_start", {
                "message": f"Attempting {ollama_model}; no response received yet.",
                "model": ollama_model,
                "model_provider": provider,
                "request_status": "attempting",
                "attempt": attempt,
            })
        response_metadata: Dict[str, Any] = {}

        def track_model_status(event_type: str, payload: Dict[str, Any]) -> None:
            if event_type == "model_response_received":
                response_metadata.update({
                    "actual_model": payload.get("model"),
                    "actual_model_provider": payload.get("model_provider"),
                })
            if status_event:
                status_event(event_type, payload)

        try:
            out = _generate_model(
                provider,
                ollama_model,
                prompt,
                temperature,
                status_event=track_model_status,
                **({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}),
            )
        except OutputTokenLimitError:
            if split_on_output_limit:
                raise
            # Preserve the existing bounded retry behavior for other pipelines.
            if attempt == max_tries:
                raise
            prompt = base_prompt + "\n\nPrevious output hit the token limit. Return concise JSON only."
            continue
        except GenerationLimitError as exc:
            _log_event({
                "type": "generation_stopped", "model": ollama_model,
                "attempt": attempt, **_model_error_details(exc),
                "duration_seconds": round(time.monotonic() - attempt_started_at, 4),
            })
            if attempt == max_tries:
                raise GenerationLimitError(
                    f"{ollama_model} failed after {attempt} attempts: {exc}. "
                    "No partial answer was accepted. Try another model or narrow the question."
                ) from exc
            prompt = (base_prompt + "\n\nPrevious generation was stopped: " + str(exc)
                      + ". Return each entity once, then close the JSON array and stop.")
            continue
        last = out
        ok, err = validate(out)
        score = scorer(out) if scorer is not None else (1 if ok else 0)
        if score > best_score:
            best = out
            best_score = score
        attempt_event = {
            "type": "attempt",
            **response_metadata,
            "model_provider": provider,
            "ollama_model": ollama_model,
            "attempt": attempt,
            "ok_json_array": ok,
            "error": err,
            "score": score,
            "prompt_chars": len(prompt),
            "output_chars": len(out),
            "duration_seconds": round(time.monotonic() - attempt_started_at, 4),
        }
        if VERBOSE_MODEL_LOGS:
            attempt_event["prompt"] = prompt
            attempt_event["output"] = out
        _log_event(attempt_event)
        if ok:
            return out
        prompt = (
            base_prompt
            + "\n\n"
            + f"Previous output failed validation: {err}\n"
            + retry_suffix
        )

    # If every attempt fails, keep the attempt with the most individually valid rows instead of returning a shorter retry.
    return best or last

def _validate_leaf_json_array(
    text: str,
    expected_rows_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    required_columns: Optional[List[str]] = None,
) -> Tuple[bool, Optional[str]]:
    valid, error, _ = _parse_leaf_json_array_partial(
        text, expected_rows_by_id, required_columns
    )
    return valid, error


def _parse_leaf_json_array_partial(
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
    json_text, extract_error = _extract_json_array_text(text)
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

def _detect_csv_delimiter(path: Path) -> str:
    sample = path.read_text(encoding="utf-8", errors="ignore")[:4096]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",|").delimiter
    except csv.Error:
        header = sample.splitlines()[0] if sample else ""
        return "," if header.count(",") > header.count("|") else "|"


def _load_csvs_once(dataset: Optional[str] = None) -> None:
    config = _dataset_config(dataset)
    runtime = _dataset_runtime(config.name)
    if runtime.csv_loaded:
        return

    base = Path(config.csv_dir)
    if not base.exists():
        _log_event({
            "type": "retrieval_error",
            "dataset": config.name,
            "error": f"CSV_DIR not found: {config.csv_dir}",
        })
        runtime.csv_loaded = True
        return

    for p in sorted(base.glob("*.csv")):
        table = p.stem.lower() if config.name == "rel_arxiv" else p.stem
        id_col = f"{table}_rownum"
        rows: List[Dict[str, Any]] = []
        rid_to_idx: Dict[str, int] = {}
        delimiter = _detect_csv_delimiter(p)
        with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            if reader.fieldnames is None or (id_col not in reader.fieldnames and config.name != "rel_arxiv"):
                raise RuntimeError(f"Missing required id column '{id_col}' in {p}")
            for i, r in enumerate(reader):
                r2 = dict(r)
                if None in r2:
                    # extra data not present in the header
                    r2.pop(None, None)
                rid = str(r2.get(id_col, "")).strip()
                if not rid and config.name == "rel_arxiv":
                    primary_key = config.schema_info[table]["primary_key"]
                    rid = f"{table}:{primary_key}={r2[primary_key]}" if primary_key else f"{table}:index={i}"

                if not rid:
                    continue
                r2["__rid__"] = rid
                # len(rows) is robust if any rows is not saved (rid not present), 
                rid_to_idx[rid] = len(rows)
                rows.append(r2)
        runtime.csv_cache[table] = rows
        runtime.csv_rid_index[table] = rid_to_idx

    runtime.csv_loaded = True
    _log_event({
        "type": "retrieval_loaded",
        "dataset": config.name,
        "tables": list(runtime.csv_cache.keys()),
        "csv_dir": config.csv_dir,
    })


def _build_global_rid_index(dataset: Optional[str] = None) -> None:
    _load_csvs_once(dataset)
    runtime = _dataset_runtime(dataset)
    if runtime.global_rid_index:
        return

    for table, rid_map in runtime.csv_rid_index.items():
        for rid, idx in rid_map.items():
            runtime.global_rid_index[rid] = (table, idx)

def _resolve_row_by_rid(rid: str, dataset: Optional[str] = None) -> Optional[Dict[str, Any]]:
    _build_global_rid_index(dataset)
    runtime = _dataset_runtime(dataset)
    hit = runtime.global_rid_index.get(rid)
    if not hit:
        return None

    table, idx = hit
    row = runtime.csv_cache[table][idx]

    return {
        "table": table,
        "rid": rid,
        "row": row,
    }


def _values_equal_for_context(left: Any, right: Any) -> bool:
    return str(left if left is not None else "").strip() == str(right if right is not None else "").strip()


def _resolve_row_by_column_values(
    table: str,
    columns: List[str],
    values: List[Any],
    dataset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not table or not columns or len(columns) != len(values):
        return None

    _load_csvs_once(dataset)
    runtime = _dataset_runtime(dataset)
    for row in runtime.csv_cache.get(table, []):
        if all(_values_equal_for_context(row.get(col), value) for col, value in zip(columns, values)):
            rid = str(row.get("__rid__") or row.get(f"{table}_rownum") or "").strip()
            if not rid:
                return None
            return {
                "table": table,
                "rid": rid,
                "row": row,
            }

    return None


def _resolve_linked_context_row(
    linked: Dict[str, Any],
    dataset: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    rid = str(linked.get("rid") or linked.get("row_id") or linked.get("rownum_value") or "").strip()
    if rid:
        resolved = _resolve_row_by_rid(rid, dataset)
        if resolved is not None:
            return resolved

    return _resolve_row_by_column_values(
        table=str(linked.get("to_table") or ""),
        columns=[str(col) for col in (linked.get("to_columns") or [])],
        values=list(linked.get("from_values") or linked.get("to_values") or []),
        dataset=dataset,
    )


def _add_correlated_rows_from_metadata(
    ctx: Dict[str, Any],
    metadata: Dict[str, Any],
    dataset: Optional[str] = None,
    remaining: Optional[int] = None,
) -> Tuple[int, List[Dict[str, str]]]:
    if not INCLUDE_CORRELATED_CONTEXT_ROWS:
        return 0, []
    if remaining is not None and remaining <= 0:
        return 0, []

    linked_rows = metadata.get("linked_rows") or []
    if not isinstance(linked_rows, list):
        return 0, []

    added = 0
    additions: List[Dict[str, str]] = []
    for linked in linked_rows:
        if remaining is not None and added >= remaining:
            break
        if not isinstance(linked, dict):
            continue

        resolved = _resolve_linked_context_row(linked, dataset)
        if resolved is None:
            continue

        table = resolved["table"]
        rid = resolved["rid"]
        if table not in ctx and len(ctx) >= MAX_TABLES:
            continue
        if rid in ctx[table]:
            continue

        ctx[table][rid] = resolved["row"]
        added += 1
        additions.append({
            "table": table,
            "rid": rid,
            "source_table": str(metadata.get("table") or ""),
            "source_rid": str(metadata.get("rid") or metadata.get("rownum_value") or ""),
        })

    return added, additions


# =========================
# Retrieval and indexing
# ========================

def _context_to_prompt_text(ctx: Dict[str, Any]) -> str:
    lines = []
    for table, rows in ctx.items():
        for rid, row in rows.items():
            parts = [f"{k}={v}" for k, v in row.items()]
            lines.append(f"{rid} | table={table} | " + " | ".join(parts))
    return "\n".join(lines)


def _get_or_build_faiss(dataset: Optional[str] = None):
    config = _dataset_config(dataset)
    runtime = _dataset_runtime(config.name)
    if runtime.faiss_manager is None:
        runtime.faiss_manager = FaissIndexManager(
            index_folder=config.faiss_index_folder,
            embeddings_factory=lambda: _get_embeddings(config.name),
            csv_cache=runtime.csv_cache,
            load_csvs=lambda: _load_csvs_once(config.name),
            index_set=config.index_set,
            batch_size=BATCH_SIZE,
            emb_model=config.emb_model,
            emb_strategy=config.emb_strategy,
            log_event=_log_event,
        )

    return runtime.faiss_manager.get_or_build()


def _rag_source_identifier(table: str, row_id: str, chunk_id: str) -> str:
    def local_part(value: str) -> str:
        prefix = f"{table}_"
        return value[len(prefix):] if value.startswith(prefix) else value

    local_row_id = local_part(row_id)
    local_chunk_id = local_part(chunk_id)
    parts = ["rag", table, local_row_id]
    if local_chunk_id and local_chunk_id != local_row_id:
        parts.append(local_chunk_id)
    return "_".join(parts)


def _retrieval_metadata_rid(
    metadata: Dict[str, Any],
    row_index: Optional[Dict[str, int]] = None,
) -> str:
    """Accept gateway-built and offline row-index document identities."""
    candidates = []
    for key in ("rid", "rownum_value", "row_id"):
        value = metadata.get(key)
        if value is not None and str(value).strip():
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            candidates.append(str(value).strip())
    if row_index is not None:
        for rid in candidates:
            if rid in row_index:
                return rid
            # Older Mathe indexes used numeric rownums. Resolve them to the
            # corrected <table>_<number> CSV identity without re-embedding.
            if rid.isdecimal():
                prefixed = f"{metadata.get('table')}_{rid}"
                if prefixed in row_index:
                    return prefixed
    return candidates[0] if candidates else ""


def retrieve_context_data_iterative(
    question: str,
    dataset: Optional[str] = None,
    target_tables: Optional[List[str]] = None,
    include_correlated_rows: bool = False,
    annotation_sink: Optional[List[Dict[str, Any]]] = None,
    annotation_scope: Optional[Dict[str, str]] = None,
    annotation_pipeline: str = "rag",
    unavailable_tables: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Accumulate scored FAISS candidates before model extraction."""
    blocked_tables = set(unavailable_tables or [])
    if blocked_tables and include_correlated_rows:
        raise ValueError("Correlated-row expansion is unavailable with source restrictions")
    retrieval_started_at = time.monotonic()
    config = _dataset_config(dataset)
    runtime = _dataset_runtime(config.name)
    _load_csvs_once(config.name)
    print("\n[ITERATIVE RETRIEVAL] START", flush=True)
    print(f"[ITERATIVE RETRIEVAL] dataset={config.name}", flush=True)
    print(f"[ITERATIVE RETRIEVAL] question={question}", flush=True)
    target_table_set = {
        str(table).strip()
        for table in (target_tables or [])
        if str(table).strip()
    }
    if target_table_set:
        print(f"[ITERATIVE RETRIEVAL] target_tables={sorted(target_table_set)}", flush=True)

    vs = _get_or_build_faiss(config.name)

    ctx: Dict[str, Any] = defaultdict(dict)
    seen_docs = set()
    scored_evidence: List[Dict[str, Any]] = []
    correlated_rows_added = 0
    k = RETRIEVER_CANDIDATE_K
    seen_candidates = set()
    iteration = 0
    stop_reason = None
    context_budget, no_row_patience, max_rounds = retrieval_limits(
        PLANNER_LLM_PROVIDER, LLM_MAX_TOKENS, question)
    context_tokens = 0
    empty_rounds = 0

    while stop_reason is None:
        iteration += 1
        # Scores are needed for stopping even when annotations are not requested.
        scored_docs = vs.similarity_search_with_relevance_scores(question, k=k)
        new_documents = 0
        below_threshold = False
        new_count = 0
        new_rids = []
        correlated_additions: List[Dict[str, str]] = []

        print(f"\n[ITERATION {iteration}] k={k} | docs_returned={len(scored_docs)}", flush=True)

        for rank, (d, relevance_score) in enumerate(scored_docs, start=1):
            meta = d.metadata or {}
            document_key = (json.dumps(meta, sort_keys=True, default=str),
                            getattr(d, "page_content", ""))
            if document_key not in seen_candidates:
                seen_candidates.add(document_key)
                new_documents += 1
            # Do not assume score ordering: retain every qualifying item in a round.
            if not isinstance(relevance_score, Real) or isinstance(relevance_score, bool):
                raise ValueError("FAISS returned a nonnumeric relevance score")
            if not float("-inf") < relevance_score < float("inf"):
                raise ValueError("FAISS returned a nonfinite relevance score")
            if relevance_score < RETRIEVER_MIN_SIMILARITY:
                below_threshold = True
                continue
            table = meta.get("table")
            if table in blocked_tables:
                continue
            rid = _retrieval_metadata_rid(meta, runtime.csv_rid_index.get(table, {}))

            if not table or not rid:
                continue

            if target_table_set and table not in target_table_set:
                continue

            if (table, rid) in seen_docs:
                continue

            idx0 = runtime.csv_rid_index.get(table, {}).get(rid)
            if idx0 is None:
                continue

            if table not in ctx and len(ctx) >= MAX_TABLES:
                continue

            if rid in ctx[table]:
                seen_docs.add((table, rid))
                continue

            row = runtime.csv_cache[table][idx0]
            row_tokens = count_tokens(json.dumps({table: {rid: row}}, ensure_ascii=False))
            if context_tokens + row_tokens > context_budget:
                if context_tokens == 0:
                    raise ValueError("A source row exceeds the retrieval context budget; "
                                     "increase the configured context window or RETRIEVER_CONTEXT_WINDOWS")
                stop_reason = "context_budget"
                break
            context_tokens += row_tokens
            ctx[table][rid] = row
            seen_docs.add((table, rid))
            new_count += 1
            new_rids.append((rank, table, rid))
            if relevance_score is not None:
                chunk_id = str(meta.get("chunk_id") or rid)
                scored_evidence.append({
                    "table": table,
                    "row_id": rid,
                    "chunk_id": chunk_id,
                    "source_id": _rag_source_identifier(table, rid, chunk_id),
                    "source_type": "rag",
                    "rank": rank,
                    "score": float(relevance_score),
                })

            if include_correlated_rows:
                remaining_correlated = max(MAX_CORRELATED_CONTEXT_ROWS - correlated_rows_added, 0)
                added, additions = _add_correlated_rows_from_metadata(
                    ctx,
                    meta,
                    dataset=config.name,
                    remaining=remaining_correlated,
                )
                correlated_rows_added += added
                correlated_additions.extend(additions)

        print(f"[ITERATION {iteration}] new_rows_added={new_count}", flush=True)
        if correlated_additions:
            print(
                f"[ITERATION {iteration}] correlated_rows_added={len(correlated_additions)}",
                flush=True,
            )

        for rank, table, rid in new_rids:
            print(f"  + rank={rank:>3} | table={table:<12} | rid={rid}", flush=True)
            print(
                json.dumps(runtime.csv_cache[table][runtime.csv_rid_index[table][rid]], ensure_ascii=False),
                flush=True,
            )

        print(
            f"[ITERATION {iteration}] tables={list(ctx.keys())} | "
            f"total_rows={sum(len(rows) for rows in ctx.values())}",
            flush=True
        )

        ctx_snapshot = {table: dict(rows) for table, rows in ctx.items()}
        new_rows = {
            rid: {
                "rank": rank,
                "table": table,
                "row": runtime.csv_cache[table][runtime.csv_rid_index[table][rid]],
            }
            for rank, table, rid in new_rids
        }

        empty_rounds = empty_rounds + 1 if new_count == 0 else 0
        if stop_reason is not None:
            pass
        elif new_documents == 0:
            stop_reason = "no_new_documents"
        elif empty_rounds >= no_row_patience:
            stop_reason = "no_new_rows"
        elif below_threshold:
            stop_reason = "similarity_threshold"
        elif len(scored_docs) < k:
            stop_reason = "index_exhausted"
        elif iteration >= max_rounds:
            stop_reason = "max_rounds"

        print(f"[ITERATION {iteration}] context_tokens={context_tokens}/{context_budget} "
              f"| stop_reason={stop_reason or 'continue'}", flush=True)
        _log_event({
            "type": "iterative_retrieval",
            "new_documents": new_documents,
            "context_tokens": context_tokens,
            "context_token_budget": context_budget,
            "consecutive_no_new_rows": empty_rounds,
            "min_similarity": RETRIEVER_MIN_SIMILARITY,
            "stop_reason": stop_reason,
            "dataset": config.name,
            "iteration": iteration,
            "retriever_k": k,
            "new_rows_added": new_count,
            "new_rids": [
                {"rank": rank, "table": table, "rid": rid}
                for rank, table, rid in new_rids
            ],
            "tables": list(ctx.keys()),
            "new_rows": new_rows,
            "correlated_rows_added": len(correlated_additions),
            "correlated_rows": correlated_additions,
            "context_data": ctx_snapshot,
            "context_rows_total": sum(len(rows) for rows in ctx_snapshot.values()),
            "question": question,
            "target_tables": sorted(target_table_set),
        })

        k *= 2

    preview = {table: list(rows.keys())[:3] for table, rows in ctx.items()}
    final_rids = {table: list(rows.keys()) for table, rows in ctx.items()}

    print("\n[ITERATIVE RETRIEVAL] FINAL SUMMARY", flush=True)
    for table, rids in final_rids.items():
        print(f"  table={table} | rows={len(rids)}", flush=True)
        for rid in rids:
            print(f"    - {rid}", flush=True)
            print(json.dumps(ctx[table][rid], ensure_ascii=False), flush=True)

    final_context_data = {table: dict(rows) for table, rows in ctx.items()}
    _log_event({
        "type": "iterative_retrieval_final",
        "iterations": iteration,
        "context_tokens": context_tokens,
        "context_token_budget": context_budget,
        "stop_reason": stop_reason,
        "min_similarity": RETRIEVER_MIN_SIMILARITY,
        "dataset": config.name,
        "tables": list(ctx.keys()),
        "rows_preview": preview,
        "final_rids": final_rids,
        "correlated_rows_added": correlated_rows_added,
        "context_data": final_context_data,
        "context_rows_total": sum(len(rows) for rows in final_context_data.values()),
        "duration_seconds": round(time.monotonic() - retrieval_started_at, 4),
        "question": question,
        "target_tables": sorted(target_table_set),
    })

    if annotation_sink is not None:
        annotation_sink.append({
            "type": "rag_similarity",
            "pipeline": _canonical_pipeline_id(annotation_pipeline),
            "stage": "retrieval",
            "scope": annotation_scope or {"type": "retrieval"},
            "dataset": config.name,
            "embedding_model": config.emb_model,
            "embedding_strategy": config.emb_strategy,
            "retrieval_query": question,
            "metric": "faiss_relevance",
            "interpretation": "higher_is_more_similar",
            "evidence": scored_evidence,
        })

    return dict(ctx)
def _retrieve_context_data(
    question: str,
    dataset: Optional[str] = None,
    annotation_sink: Optional[List[Dict[str, Any]]] = None,
    annotation_pipeline: str = "rag",
) -> Dict[str, Any]:
    config = _dataset_config(dataset)
    runtime = _dataset_runtime(config.name)
    _load_csvs_once(config.name)
    vs = _get_or_build_faiss(config.name)

    if annotation_sink is not None:
        scored_docs = vs.similarity_search_with_relevance_scores(question, k=RETRIEVER_K)
    else:
        scored_docs = [(document, None) for document in vs.similarity_search(question, k=RETRIEVER_K)]

    ctx: Dict[str, Any] = defaultdict(dict)
    scored_evidence: List[Dict[str, Any]] = []
    used = 0
    correlated_rows_added = 0
    correlated_additions: List[Dict[str, str]] = []

    for rank, (d, relevance_score) in enumerate(scored_docs, start=1):
        meta = d.metadata or {}
        table = meta.get("table")
        rid = _retrieval_metadata_rid(meta, runtime.csv_rid_index.get(table, {}))
        if not table or not rid:
            continue

        idx0 = runtime.csv_rid_index.get(table, {}).get(rid)
        if idx0 is None:
            continue
        row = runtime.csv_cache[table][idx0]
        if table not in ctx and len(ctx) >= MAX_TABLES:
            continue

        if rid in ctx[table]:
            continue

        ctx[table][rid] = row
        used += 1
        if relevance_score is not None:
            chunk_id = str(meta.get("chunk_id") or rid)
            scored_evidence.append({
                "table": table,
                "row_id": rid,
                "chunk_id": chunk_id,
                "source_id": _rag_source_identifier(table, rid, chunk_id),
                "source_type": "rag",
                "rank": rank,
                "score": float(relevance_score),
            })

        if used >= MAX_CONTEXT_ROWS:
            break

    ctx = dict(ctx)

    preview = {table: list(rows.keys())[:3] for table, rows in ctx.items()}

    _log_event({
        "type": "retrieval",
        "dataset": config.name,
        "tables": list(ctx.keys()),
        "rows_preview": preview,
        "context_data": ctx,
        "n_rows_used": used,
        "correlated_rows_added": correlated_rows_added,
        "correlated_rows": correlated_additions,
        "question": question,
    })

    if annotation_sink is not None:
        annotation_sink.append({
            "type": "rag_similarity",
            "pipeline": _canonical_pipeline_id(annotation_pipeline),
            "stage": "retrieval",
            "scope": {"type": "query"},
            "dataset": config.name,
            "embedding_model": config.emb_model,
            "embedding_strategy": config.emb_strategy,
            "retrieval_query": question,
            "metric": "faiss_relevance",
            "interpretation": "higher_is_more_similar",
            "evidence": scored_evidence,
        })

    return ctx
# =========================
# Planner-only helpers
# =========================

def _dedupe_strings(values: List[Any]) -> List[str]:
    seen: set[str] = set()
    deduped: List[str] = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def _build_leaf_retrieval_query(
    task: Dict[str, Any],
    include_pushdown: bool = False,
) -> str:
    """Describe the leaf's table and fields for semantic retrieval."""
    table = str(task.get("table_name") or task.get("table") or "").strip()
    predicates = (
        _dedupe_strings(task.get("local_predicates") or [])
        if include_pushdown else []
    )
    columns = _dedupe_strings(
        [
            *(task.get("select_columns") or []),
            *(task.get("join_keys") or []),
            *(task.get("group_by_columns") or []),
            *(task.get("aggregate_columns") or []),
            *(task.get("columns") or []),
        ]
    )

    # The row documents embed field names and values. Include requested fields
    # even without pushdown, instead of embedding only a generic instruction.
    parts: List[str] = []
    if table:
        parts.append(f"Table: {table}")
    if columns and not task.get("all_columns"):
        parts.append("Columns: " + ", ".join(columns))
    if predicates:
        parts.append("Conditions: " + " and ".join(predicates))
    return "\n".join(parts)


def _leaf_rows_by_id(ctx: Dict[str, Any], table_name: str) -> Dict[str, Dict[str, Any]]:
    return dict(ctx.get(table_name) or {})

def _run_rag_leaf_batches(task, ollama_model, model_provider, temperature, ctx,
                          retrieval_query, make_prompt, status_event=None):
    table = str(task.get("table_name") or task.get("table") or "").strip()
    task = {**task, "table_name": table}
    batches = plan_batches(task, ctx, make_prompt,
                           context_tokens=context_window(model_provider), max_output_tokens=LLM_MAX_TOKENS)
    required = None if task.get("all_columns") else required_leaf_columns(task)
    generation_prompts, batch_outputs, merged, errors = [], [], {}, []
    pending = list(batches)
    while pending:
        batch = pending.pop(0)
        index = len(batch_outputs) + 1
        expected = _leaf_rows_by_id(batch["context"], table)
        if status_event:
            status_event("leaf_batch_start", {"batch": index, "batch_count": index + len(pending),
                "context_tokens": batch["context_tokens"], "prompt_tokens": batch["prompt_tokens"],
                "max_output_tokens": batch["max_output_tokens"]})
        prompt_start = len(generation_prompts)
        try:
            text = _call_model_with_retry(ollama_model, batch["prompt"], temperature,
                provider=model_provider, max_tries=2,
                validator=lambda text: _validate_leaf_json_array(text, expected, required),
                scorer=lambda text: len(_parse_leaf_json_array_partial(text, expected, required)[2] or []),
                status_event=status_event, prompt_sink=generation_prompts,
                max_output_tokens=batch["max_output_tokens"], context_tokens=batch["context_tokens"],
                split_on_output_limit=True)
        except OutputTokenLimitError as exc:
            target_rows = list(expected.items())
            if len(target_rows) < 2:
                raise OutputTokenLimitError(
                    f"A single {table} row still exceeds the output limit; increase LLM_MAX_TOKENS "
                    "or reduce requested columns. No truncated output was accepted."
                ) from exc
            mid = len(target_rows) // 2
            children = []
            for half in (target_rows[:mid], target_rows[mid:]):
                child_context = {**batch["context"], table: dict(half)}
                children.extend(plan_batches(task, child_context, make_prompt,
                    context_tokens=batch["context_tokens"], max_output_tokens=LLM_MAX_TOKENS))
            pending[0:0] = children
            batch_outputs.append({**{k: v for k, v in batch.items() if k != "context"},
                "generation_prompts": generation_prompts[prompt_start:],
                "output_text": "", "valid_leaf_output": False,
                "status": "split", "split_reason": "output_token_limit", "parse_error": str(exc)})
            if status_event:
                status_event("leaf_batch_split", {"batch": index,
                    "message": "Output token limit reached; splitting candidate rows into smaller batches."})
            continue
        valid, error, rows = _parse_leaf_json_array_partial(text, expected, required)
        if not valid:
            errors.append(f"Batch {index}: {error}")
        for row in rows or []:
            merged.setdefault(row["row_id"], row)
        batch_outputs.append({**{k: v for k, v in batch.items() if k != "context"},
                              "generation_prompts": generation_prompts[prompt_start:],
                              "output_text": text, "valid_leaf_output": valid, "parse_error": error})
    # Retain source order and the full retrieved context for provenance/navigation.
    parsed = [merged[rid] for rid in (ctx.get(table) or {}) if rid in merged]
    return {"table_name": table, "task": task, "retrieval_query": retrieval_query,
            "context_data": ctx, "prompt": batches[0]["prompt"],
            "generation_prompts": generation_prompts,
            "output_text": batch_outputs[0]["output_text"] if len(batch_outputs) == 1 else json.dumps(parsed),
            "parsed_output": parsed, "parse_error": "; ".join(errors) if errors else None,
            "valid_leaf_output": not errors, "batches": batch_outputs}


def _run_leaf_task(
    task: Dict[str, Any], ollama_model: str, model_provider: str, temperature: float,
    ctx: Dict[str, Any], retrieval_query: str,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    pushdown: bool = False,
) -> Dict[str, Any]:
    return _run_rag_leaf_batches(task, ollama_model, model_provider, temperature, ctx,
        retrieval_query, lambda context: build_leaf_prompt(task, context, mode="first", pushdown=pushdown),
        status_event)


def _run_iterative_join_leaf_task(
    task: Dict[str, Any], ollama_model: str, model_provider: str, temperature: float,
    ctx: Dict[str, Any], retrieval_query: str, inherited_bindings: Dict[str, List[str]],
    source_row_ids: List[str],
    source_rows: Optional[List[Dict[str, Any]]] = None,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    return _run_rag_leaf_batches(task, ollama_model, model_provider, temperature, ctx,
        retrieval_query, lambda context: build_iterative_join_leaf_prompt(
            task=task, ctx=context, inherited_bindings=inherited_bindings,
            source_row_ids=source_row_ids, source_rows=source_rows),
        status_event)

def _run_planner_first(
    sql_query: str,
    ollama_model: str,
    model_provider: str,
    temperature: float,
    dataset: Optional[str] = None,
    pipeline_id: str = PLANNER_ONLY_MODEL_ID,
) -> Dict[str, Any]:
    selected_dataset = _dataset_config(dataset).name
    plan = build_query_plan(sql_query)

    if plan is None:
        raise RuntimeError("build_query_plan returned None")

    if not hasattr(plan, "to_dict") or not hasattr(plan, "leaf_tasks"):
        raise RuntimeError("Invalid plan object returned by build_query_plan")

    plan_dict = plan.to_dict()

    leaf_outputs = []
    for task in plan.leaf_tasks:
        task_dict = asdict(task)
        pushdown = _pipeline_uses_pushdown_retrieval(pipeline_id)
        retrieval_query = _build_leaf_retrieval_query(task_dict, include_pushdown=pushdown)
        print(f"\n--- Running leaf task for table '{task.table_name}' with retrieval query: {retrieval_query}\n", flush=True)

        print("[planner only] calling retrieve_context_data_iterative()", flush=True)
        annotations: List[Dict[str, Any]] = []
        leaf_ctx = retrieve_context_data_iterative(
            retrieval_query,
            dataset=selected_dataset,
            annotation_sink=annotations,
            annotation_scope={"type": "leaf", "table": task.table_name},
            annotation_pipeline=pipeline_id,
        )
        print("[planner only] retrieve_context_data_iterative() returned", flush=True)

        leaf_output = _run_leaf_task(
            task=task_dict,
            ollama_model=ollama_model,
            model_provider=model_provider,
            temperature=temperature,
            ctx=leaf_ctx,
            retrieval_query=retrieval_query,
            pushdown=pushdown,
        )
        leaf_output["annotations"] = annotations
        leaf_outputs.append(leaf_output)

    return {
        "dataset": selected_dataset,
        "sql": sql_query,
        "plan": plan_dict,
        "leaf_outputs": leaf_outputs,
        "annotations": _collect_leaf_annotations(leaf_outputs),
    }

def _manual_leaf_output(
    task: Dict[str, Any],
    ctx: Dict[str, Any],
    retrieval_query: str,
) -> Dict[str, Any]:
    table_name = str(task.get("table_name") or task.get("table") or "").strip()
    rows_by_id = _leaf_rows_by_id(ctx, table_name)
    columns = required_leaf_columns(task)
    parsed_output = [
        {
            "row_id": row_id,
            "values": dict(row) if task.get("all_columns") else {column: row[column] for column in columns if column in row},
        }
        for row_id, row in rows_by_id.items()
    ]

    return {
        "table_name": table_name,
        "task": task,
        "retrieval_query": retrieval_query,
        "context_data": ctx,
        "prompt": "MANUAL REVIEW MODE",
        "output_text": json.dumps(parsed_output, ensure_ascii=False, indent=2),
        "parsed_output": parsed_output,
        "parse_error": None,
        "valid_leaf_output": True,
    }

def _sql_table_leaf_output(
    task: Dict[str, Any],
    dataset: str,
) -> Dict[str, Any]:
    """Stage source rows; the AP service evaluates the complete SQL query."""
    table_name = str(task.get("table_name") or task.get("table") or "").strip()
    if table_name in task.get("unavailable_tables", []):
        raise ValueError(f"Source data unavailable: {table_name}")
    _load_csvs_once(dataset)
    runtime = _dataset_runtime(dataset)
    rows = runtime.csv_cache.get(table_name)
    if rows is None:
        raise ValueError(f"SQL table leaf references unknown table: {table_name}")
    parsed_output = []
    columns = required_leaf_columns(task)
    for source_index, row in enumerate(rows):
        row_id = str(
            row.get(f"{table_name}_rownum")
            or row.get("__rid__")
            or f"{table_name}_{source_index + 1}"
        )
        parsed_output.append({
            "row_id": row_id,
            "source_id": f"sql_{row_id}",
            "values": dict(row) if task.get("all_columns") else {column: row[column] for column in columns if column in row},
        })
    return {
        "table_name": table_name,
        "task": task,
        "retrieval_query": "",
        "context_data": {},
        "prompt": "SQL TABLE MODE",
        "pushdown": False,
        "question_sql": _leaf_question_sql(task),
        "output_text": "",
        "parsed_output": parsed_output,
        "parse_error": None,
        "valid_leaf_output": True,
    }

def _llm_internal_leaf_output(
    task: Dict[str, Any],
    dataset: str,
    temperature: float,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    table_name = str(task.get("table_name") or task.get("table") or "").strip()
    leaf_question = _leaf_question_nl_internal(task, dataset)
    columns = internal_knowledge_output_columns(required_leaf_columns(task))
    generation_prompts: List[str] = []
    answer, raw_output, confidence, prompt = _run_llm_internal_query(
        leaf_question,
        dataset,
        temperature,
        status_event=status_event,
        output_columns=columns,
        prompt_sink=generation_prompts,
    )
    parsed_output: List[Dict[str, Any]] = []
    for index, item in enumerate(answer, start=1):
        provenance = item.get("provenance") or []
        row_id = f"{table_name}_internal_{index}"
        if provenance and isinstance(provenance[0], list) and provenance[0]:
            row_id = str(provenance[0][0])
        result = item["result"]
        projected_result = dict(result) if not columns else {
            column: result[column] for column in columns if column in result
        }
        if uses_plain_internal_results(dataset):
            # Keep the synthetic ID even when it is not a requested query column;
            # CSV materialization reads only the values in this projection.
            projected_result = {"id": result["id"], **projected_result}
        parsed_output.append({"row_id": row_id, "values": projected_result})
        row_assessments = confidence.get("row_assessments") or []
        if index <= len(row_assessments):
            parsed_output[-1]["confidence_annotations"] = [{
                **row_assessments[index - 1],
                "type": "llm_row_confidence",
                "display_label": "Self-assessment",
                "assessment_method": "llm_self_assessment",
                "scope": {"type": "row", "table": table_name, "row_id": row_id},
            }]
    return {
        "table_name": table_name,
        "task": task,
        "retrieval_query": "",
        "context_data": {},
        "prompt": prompt,
        "generation_prompts": generation_prompts,
        "output_text": raw_output,
        "parsed_output": parsed_output,
        "parse_error": None,
        "valid_leaf_output": True,
        "annotations": [{
            **confidence,
            "scope": {"type": "leaf", "table": table_name},
        }],
    }


def _pipeline_uses_pushdown_retrieval(pipeline: str) -> bool:
    return _canonical_pipeline_id(pipeline) == PLANNER_ONLY_PUSHDOWN_MODEL_ID


def _run_ui_leaf_pipeline(
    task: Dict[str, Any],
    pipeline: str,
    sql_query: str,
    temperature: float,
    dataset: Optional[str] = None,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    if ((task.get("table_name") or task.get("table")) in task.get("unavailable_tables", [])
            and _canonical_pipeline_id(pipeline) != LLM_INTERNAL_PIPELINE_ID):
        raise ValueError("Unavailable source tables require LLM internal")
    if task.get("empty_dependency"):
        return {"table_name": task.get("table_name") or task.get("table"), "task": task,
                "parsed_output": [], "output_text": "[]", "context_data": {}, "annotations": [],
                "prompt": "Skipped: previous linked table returned no records.",
                "parse_error": None, "valid_leaf_output": True, "skipped": True,
                "skip_reason": "Empty previous linked table", "pipeline": pipeline,
                "output_columns": internal_knowledge_output_columns(required_leaf_columns(task))
                                  if pipeline == LLM_INTERNAL_PIPELINE_ID else required_leaf_columns(task)}
    pipeline = _canonical_pipeline_id(pipeline)
    selected_dataset = _dataset_config(dataset).name
    retrieval_query = _build_leaf_retrieval_query(
        task,
        include_pushdown=_pipeline_uses_pushdown_retrieval(pipeline),
    )

    if pipeline == LLM_INTERNAL_PIPELINE_ID:
        return _llm_internal_leaf_output(
            task, selected_dataset, temperature, status_event=status_event
        )
    if pipeline == SQL_TABLE_PIPELINE_ID:
        return _sql_table_leaf_output(task, selected_dataset)

    retrieval_pipelines = {
        "manual",
        RAG_PIPELINE_ID,
        PLANNER_ONLY_MODEL_ID,
        PLANNER_ONLY_PUSHDOWN_MODEL_ID,
        PLANNER_ONLY_EXPLANATION_MODEL_ID,
    }
    if pipeline not in retrieval_pipelines:
        raise ValueError(f"Unsupported UI pipeline: {pipeline}")

    annotations: List[Dict[str, Any]] = []
    ctx = retrieve_context_data_iterative(
        retrieval_query,
        dataset=dataset,
        annotation_sink=annotations,
        annotation_scope={"type": "leaf", "table": str(task.get("table_name") or "")},
        annotation_pipeline=pipeline,
        unavailable_tables=task.get("unavailable_tables"),
    )
    if pipeline == "manual":
        leaf_output = _manual_leaf_output(task, ctx, retrieval_query)
    else:
        model_id = pipeline
        model_provider = PLANNER_LLM_PROVIDER
        leaf_output = _run_leaf_task(
            task=task,
            ollama_model=MODEL_ROUTING[model_id],
            model_provider=model_provider,
            temperature=temperature,
            ctx=ctx,
            retrieval_query=retrieval_query,
            pushdown=_pipeline_uses_pushdown_retrieval(pipeline),
        )
    leaf_output["annotations"] = annotations
    return leaf_output

def _context_row_count(ctx: Dict[str, Any]) -> int:
    total = 0
    for rows in ctx.values():
        if isinstance(rows, dict):
            total += len(rows)
        elif isinstance(rows, list):
            total += len(rows)
    return total

def _context_preview(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Return all retrieved context for display in the UI."""
    return {
        table_name: dict(rows) if isinstance(rows, dict) else list(rows)
        for table_name, rows in ctx.items()
        if isinstance(rows, (dict, list))
    }


def _collect_leaf_annotations(leaf_outputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    annotations: List[Dict[str, Any]] = []
    for leaf_output in leaf_outputs:
        leaf_annotations = leaf_output.get("annotations")
        if isinstance(leaf_annotations, list):
            annotations.extend(
                annotation for annotation in leaf_annotations if isinstance(annotation, dict)
            )
    return annotations

def _run_ui_leaf_pipeline_with_context(
    task: Dict[str, Any],
    pipeline: str,
    sql_query: str,
    temperature: float,
    retrieval_query: str,
    ctx: Dict[str, Any],
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    pipeline = _canonical_pipeline_id(pipeline)

    if pipeline == "manual":
        return _manual_leaf_output(task, ctx, retrieval_query)

    if pipeline == RAG_PIPELINE_ID:
        return _run_leaf_task(
            task=task,
            ollama_model=MODEL_ROUTING[RAG_PIPELINE_ID],
            model_provider=PLANNER_LLM_PROVIDER,
            temperature=temperature,
            ctx=ctx,
            retrieval_query=retrieval_query,
            status_event=status_event,
        )

    if pipeline == PLANNER_ONLY_EXPLANATION_MODEL_ID:
        return _run_leaf_task(
            task=task,
            ollama_model=MODEL_ROUTING[PLANNER_ONLY_EXPLANATION_MODEL_ID],
            model_provider=PLANNER_LLM_PROVIDER,
            temperature=temperature,
            ctx=ctx,
            retrieval_query=retrieval_query,
            status_event=status_event,
        )

    if pipeline not in {PLANNER_ONLY_MODEL_ID, PLANNER_ONLY_PUSHDOWN_MODEL_ID}:
        raise ValueError(f"Unsupported UI pipeline: {pipeline}")

    return _run_leaf_task(
        task=task,
        ollama_model=MODEL_ROUTING[pipeline],
        model_provider=PLANNER_LLM_PROVIDER,
        temperature=temperature,
        ctx=ctx,
        retrieval_query=retrieval_query,
        status_event=status_event,
        pushdown=_pipeline_uses_pushdown_retrieval(pipeline),
    )

def _ui_uses_iterative_join_pipeline(
    leaf_tasks: List[Dict[str, Any]],
    leaf_pipeline_choices: Dict[str, str],
) -> bool:
    for task in leaf_tasks:
        if not isinstance(task, dict):
            continue
        table_name = str(task.get("table_name") or task.get("table") or "").strip()
        pipeline = _canonical_pipeline_id(leaf_pipeline_choices.get(table_name))
        if pipeline == ITERATIVE_PIPELINE_MODEL_ID:
            return True
    return False

def _run_ui_iterative_join_pipeline(
    sql_query: str,
    plan: Dict[str, Any],
    temperature: float,
    dataset: str,
    pushdown: bool = False,
    progress_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    def run_leaf(
        task: Dict[str, Any],
        retrieval_query: str,
        inherited_bindings: Dict[str, List[str]],
        source_row_ids: List[str],
        source_rows: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        table_name = str(task.get("table_name") or task.get("table") or "").strip()
        annotations: List[Dict[str, Any]] = []
        retrieval_method = "semantic RAG search"
        if progress_event:
            progress_event("leaf_retrieval_start", {
                "table": table_name,
                "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                "message": f"Retrieving {table_name} rows using {retrieval_method}.",
                "retrieval_query": retrieval_query,
                "inherited_bindings": inherited_bindings,
                "source_row_ids": source_row_ids,
            })
        retrieval_started_at = time.monotonic()
        ctx = retrieve_context_data_iterative(
            retrieval_query,
            dataset=dataset,
            # Iterative leaves must only consume rows returned by FAISS. Hidden
            # relationship expansion made a circuit row appear in the answer
            # even though the circuits retrieval card contained only races.
            include_correlated_rows=False,
            annotation_sink=annotations,
            annotation_scope={"type": "leaf", "table": table_name},
            annotation_pipeline=ITERATIVE_PIPELINE_MODEL_ID,
        )
        if progress_event:
            progress_event("leaf_context", {
                "table": table_name,
                "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                "message": (
                    f"Retrieved {table_name} context using {retrieval_method}."
                ),
                "rows": _context_row_count(ctx),
                "duration_seconds": round(time.monotonic() - retrieval_started_at, 4),
                "tables": sorted(ctx.keys()),
                "retrieval_query": retrieval_query,
                "inherited_bindings": inherited_bindings,
                "source_row_ids": source_row_ids,
                "context_preview": _context_preview(ctx),
                "annotations": annotations,
            })
            progress_event("leaf_model_start", {
                "table": table_name,
                "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                "message": (
                    f"Attempting {MODEL_ROUTING[ITERATIVE_PIPELINE_MODEL_ID]} for {table_name}; "
                    "no response received yet."
                ),
                "stage": "model_extraction",
                "model": MODEL_ROUTING[ITERATIVE_PIPELINE_MODEL_ID],
                "model_provider": PLANNER_LLM_PROVIDER,
                "request_status": "attempting",
            })

        def forward_model_status(event_type: str, payload: Dict[str, Any]) -> None:
            if not progress_event:
                return
            progress_event(event_type, {
                **payload,
                "table": table_name,
                "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                "stage": "model_extraction",
            })

        extraction_started_at = time.monotonic()
        leaf_output = _run_iterative_join_leaf_task(
            task=task,
            ollama_model=MODEL_ROUTING[ITERATIVE_PIPELINE_MODEL_ID],
            model_provider=PLANNER_LLM_PROVIDER,
            temperature=temperature,
            ctx=ctx,
            retrieval_query=retrieval_query,
            inherited_bindings=inherited_bindings,
            source_row_ids=source_row_ids,
            source_rows=source_rows,
            status_event=forward_model_status,
        )
        leaf_output["annotations"] = annotations
        if progress_event:
            parsed_rows = leaf_output.get("parsed_output") or []
            progress_event("leaf_model_done", {
                "table": table_name,
                "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                "message": f"Model extraction completed for {table_name}.",
                "rows": len(parsed_rows) if isinstance(parsed_rows, list) else 0,
                "duration_seconds": round(time.monotonic() - extraction_started_at, 4),
            })
        return leaf_output

    def log_iterative_event(event: Dict[str, Any]) -> None:
        _log_event(event)
        if progress_event:
            progress_event(str(event.get("type") or "iterative_progress"), event)

    planner_result = run_iterative_join_pipeline(
        sql_query=sql_query,
        plan=plan,
        dataset=dataset,
        pipeline_id=ITERATIVE_PIPELINE_MODEL_ID,
        run_leaf=run_leaf,
        build_base_retrieval_query=lambda task, iterative_pushdown: _build_leaf_retrieval_query(
            task,
            # The iterative controller needs local predicates on its first leaf
            # to establish useful join bindings.  Gating them behind the UI's
            # separate pushdown option can retrieve unrelated rows, produce an
            # empty first leaf, and leave later join leaves unbound.
            include_pushdown=iterative_pushdown,
        ),
        log_event=log_iterative_event,
    )
    planner_result["annotations"] = _collect_leaf_annotations(
        planner_result.get("leaf_outputs") or []
    )
    return planner_result

def _ui_rows_from_leaf_outputs(
    leaf_outputs: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    answer: List[Dict[str, Any]] = []
    rows_by_id: Dict[str, Any] = {}
    errors: List[str] = []

    for leaf in leaf_outputs:
        table_name = leaf.get("table_name", "")
        parse_error = leaf.get("parse_error")
        if parse_error:
            errors.append(f"{table_name}: {parse_error}")

        parsed_output = leaf.get("parsed_output") or []
        if not isinstance(parsed_output, list):
            continue

        for item in parsed_output:
            if not isinstance(item, dict):
                continue
            row_id = item.get("row_id")
            values = item.get("values")
            if not isinstance(row_id, str) or not isinstance(values, dict):
                continue

            rows_by_id[row_id] = {
                "table": table_name,
                "row": values,
                "pipeline": _canonical_pipeline_id(leaf.get("pipeline")),
                "source_identifier": str(item.get("source_id") or row_id),
            }
            answer.append({
                "result": {
                    "table": table_name,
                    "row_id": row_id,
                    **values,
                },
                "provenance": [[row_id]],
            })

    return answer, rows_by_id, errors

def _leaf_question_sql(task: Dict[str, Any]) -> str:
    existing = str(task.get("question_sql") or task.get("sql") or "").strip()
    columns = required_leaf_columns(task)
    if existing and "*" not in existing and not task.get("all_columns"):
        return existing

    table_name = str(task.get("table_name") or task.get("table") or "").strip()
    if not table_name:
        return "SELECT " + ", ".join(columns) + ";" if columns else "SELECT 1;"

    predicates = [
        str(predicate).strip()
        for predicate in task.get("local_predicates") or []
        if str(predicate).strip()
    ]

    projection = "*" if task.get("all_columns") else (", ".join(columns) if columns else "1")
    sql = f"SELECT {projection} FROM {table_name}"
    if predicates:
        sql += " WHERE " + " AND ".join(predicates)
    return sql + ";"


def _prepare_sequential_leaf_task(task: Dict[str, Any], plan: Dict[str, Any],
                                  leaf_outputs: List[Dict[str, Any]], dataset: str) -> Dict[str, Any]:
    """Propagate only actual records from completed, directly joined table steps."""
    task = dict(task)
    task.pop("internal_query_context", None)
    table = task.get("table_name") or task.get("table")
    linked = set()
    for join in plan.get("joins") or []:
        tables = {column.get("table_name") for column in join.get("on_columns") or []}
        if table in tables:
            linked.update(tables - {table, None})
    previous, sources, target_entities = [], [], []
    for leaf in leaf_outputs:
        source_table = leaf.get("table_name")
        if source_table not in linked:
            continue
        rows = leaf.get("parsed_output") or []
        if not rows:
            task["empty_dependency"] = True
        facts = []
        for row in rows:
            values = dict(row.get("values") or {})
            columns = internal_knowledge_output_columns(list(values)) or []
            facts.append({key: values[key] for key in columns if not key.startswith("__")})
            prefix = str(table) + "_"
            entity = {key[len(prefix):]: values[key] for key in columns
                      if key.startswith(prefix) and values[key] is not None}
            if entity and entity not in target_entities:
                target_entities.append(entity)
            sources.append({"table": source_table, "row_id": row.get("row_id")})
        previous.append({"table": source_table, "records": facts})
    task["previous_leaf_records"] = previous
    task["previous_leaf_sources"] = sources
    task["previous_target_entities"] = target_entities
    return task


def _leaf_question_nl_internal(task: Dict[str, Any], dataset: str = "") -> str:
    existing = str(task.get("question_nl") or "").strip()
    columns = internal_knowledge_output_columns(required_leaf_columns(task))
    projection_instruction = " Include all available information about each item." if not columns else ""
    if existing:
        return existing + projection_instruction
    table_name = str(task.get("table_name") or task.get("table") or "").strip()
    subject = table_name.replace("_", " ")
    predicates = [
        str(predicate).strip()
        for predicate in task.get("local_predicates") or []
        if str(predicate).strip()
    ]
    return build_internal_knowledge_question(subject, predicates) + projection_instruction

def _prepare_ui_semantic_tasks(req: UiRunRequest, sql_query: str, dataset: str) -> None:
    automatic = any(pipeline == LLM_INTERNAL_PIPELINE_ID for pipeline in req.leaf_pipeline_choices.values())
    if not req.semantic_matching and not automatic:
        return
    validate_semantic_query(sql_query)
    # Preserve the planner's projection: matching must use the requested data,
    # without adding same-table descriptions or related-table attributes.
    for task in req.plan.get("leaf_tasks") or []:
        task.pop("internal_query_context", None)


def _run_ui_ap_explanation(
    sql_query: str,
    plan: Dict[str, Any],
    leaf_outputs: List[Dict[str, Any]],
    dataset: Optional[str] = None,
    semantic_matching: bool = False,
    matching_event: Optional[Callable] = None,
) -> Dict[str, Any]:
    if semantic_matching or any(leaf.get("pipeline") == LLM_INTERNAL_PIPELINE_ID for leaf in leaf_outputs):
        with _EXPLANATION_PIPELINE_LOCK:
            metadata: Dict[str, Any] = {}
            files = _generate_ui_csv_files(sql_query, plan, leaf_outputs, metadata, keep_rownum=True)
            return _run_ui_ap_explanation_for_csv_files(
                sql_query, files, dataset, metadata, semantic_matching=semantic_matching, matching_event=matching_event)
    service_sql_query = _service_sql_for_dataset(sql_query, dataset)
    planner_result = {
        "sql": sql_query,
        "plan": plan,
        "leaf_outputs": leaf_outputs,
    }

    with _EXPLANATION_PIPELINE_LOCK:
        explanation_client = ExplanationClient(
            base_url=EXPLANATION_URL,
            post_endpoint=EXPLANATION_ENDPOINT,
            timeout=EXPLANATION_REQUEST_TIMEOUT,
            event_logger=_log_event,
        )

        pipeline_result = run_planner_first_explanation_pipeline(
            sql_query=sql_query,
            planner_result=planner_result,
            bucket_dir=EXPLANATION_BUCKET_DIR,
            explanation_client=explanation_client,
            delimiter=EXPLANATION_CSV_DELIMITER,
            keep_rownum=EXPLANATION_KEEP_ROWNUM,
            service_sql_query=service_sql_query,
        )

    return {
        "scope": "query",
        "query_sql": sql_query,
        "service_sql": service_sql_query,
        "execution_metrics": pipeline_result.get("execution_metrics", {}),
        "generated_csv_files": pipeline_result["generated_csv_files"],
        "explanation_output": pipeline_result["explanation_output"],
        "response_text": pipeline_result["response_text"],
        "probability_metadata": pipeline_result.get("probability_metadata", {}),
    }

def _planner_result_from_ui_run(
    sql_query: str,
    plan: Dict[str, Any],
    leaf_outputs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "sql": sql_query,
        "plan": plan,
        "leaf_outputs": leaf_outputs,
    }

def _generate_ui_csv_files(
    sql_query: str,
    plan: Dict[str, Any],
    leaf_outputs: List[Dict[str, Any]],
    probability_metadata: Dict[str, Any] | None = None,
    keep_rownum: bool | None = None,
) -> List[str]:
    if any(leaf.get("pipeline") == LLM_INTERNAL_PIPELINE_ID for leaf in leaf_outputs):
        keep_rownum = True
    clean_bucket(EXPLANATION_BUCKET_DIR)
    return planner_result_to_csv_files(
        planner_result=_planner_result_from_ui_run(sql_query, plan, leaf_outputs),
        probability_metadata=probability_metadata,
        output_dir=EXPLANATION_BUCKET_DIR,
        delimiter=EXPLANATION_CSV_DELIMITER,
        keep_rownum=EXPLANATION_KEEP_ROWNUM if keep_rownum is None else keep_rownum,
    )

def _copy_dataset_csv_files(
    dataset: Optional[str] = None,
    table_names: Optional[set[str]] = None,
    unavailable_tables: Optional[List[str]] = None,
) -> List[str]:
    """Stage the selected database's source tables for deterministic AP execution."""
    config = _dataset_config(dataset)
    source_dir = Path(config.csv_dir)
    if not source_dir.is_dir():
        raise RuntimeError(f"Dataset CSV directory not found: {source_dir}")

    clean_bucket(EXPLANATION_BUCKET_DIR)
    copied: List[str] = []
    for source in sorted(source_dir.glob("*.csv")):
        table = source.stem.lower() if config.name == "rel_arxiv" else source.stem
        if table in (unavailable_tables or []):
            continue
        if table_names is not None and table not in table_names:
            continue
        destination = EXPLANATION_BUCKET_DIR / f"{table}.csv"
        shutil.copy2(source, destination)
        copied.append(destination.name)
    if not copied and not unavailable_tables:
        raise RuntimeError(f"No CSV tables found for dataset '{config.name}'")
    return copied

def _run_ui_sql_reference(sql_query: str, dataset: str,
                          unavailable_tables: Optional[List[str]] = None) -> Dict[str, Any]:
    """Execute SQL over permitted source tables; never send restricted tables to AP."""
    started = time.monotonic()
    try:
        with _EXPLANATION_PIPELINE_LOCK:
            files = (_copy_dataset_csv_files(dataset, unavailable_tables=unavailable_tables)
                     if unavailable_tables else _copy_dataset_csv_files(dataset))
            if unavailable_tables:
                referenced = {table.name for table in sqlglot.parse_one(sql_query).find_all(exp.Table)}
                missing = sorted(referenced.intersection(unavailable_tables))
                if missing:
                    return {"status": "unavailable", "answer": [],
                            "unavailable_tables": sorted(unavailable_tables),
                            "error": "Cannot execute SQL: source data unavailable for " + ", ".join(missing)}
            explanation = _run_ui_ap_explanation_for_csv_files(
                sql_query=sql_query, csv_files=files, dataset=dataset,
            )
        output = explanation.get("explanation_output") or {}
        if not isinstance(output.get("result"), dict) or not isinstance(output["result"].get("derivations"), list):
            raise ValueError("SQL reference service did not return answer derivations")
        return {"status": "complete", "answer": _answer_from_ap_explanation(explanation),
                "explanation": explanation,
                "execution_metrics": {"total_seconds": time.monotonic() - started,
                    "ap_seconds": explanation.get("execution_metrics", {}).get("ap_seconds"),
                    "table_count": len(files), "engine": "AP"}}
    except Exception as exc:
        _log_event({"type": "ui_sql_reference_error", "error": str(exc), "dataset": dataset})
        return {"status": "failed", "answer": [], "error": str(exc)}


def _ui_result_comparison(answer: List[Dict[str, Any]], reference: Dict[str, Any],
                          errors: List[str]) -> Dict[str, Any]:
    if reference["status"] != "complete" or errors:
        return {"status": "unavailable", "reference": reference,
                "reason": reference.get("error", "SQL reference failed") if reference["status"] != "complete" else "Selected pipeline did not complete"}
    return {"status": "complete", "reference": reference, **compare_answers(answer, reference["answer"])}


def _validate_ui_source_restrictions(req: UiRunRequest, dataset: str,
                                     leaf_tasks: List[Dict[str, Any]]) -> None:
    blocked = sorted(set(req.unavailable_tables))
    unknown = set(blocked) - set(_dataset_config(dataset).schema_info)
    if unknown:
        raise ValueError("Unknown unavailable tables: " + ", ".join(sorted(unknown)))
    if blocked and _ui_uses_iterative_join_pipeline(leaf_tasks, req.leaf_pipeline_choices):
        raise ValueError("Disable iterative RAG when source tables are unavailable; it overrides all leaves with RAG")
    for task in leaf_tasks:
        if not isinstance(task, dict):
            continue
        table = task.get("table_name") or task.get("table")
        if table in blocked and req.leaf_pipeline_choices.get(table) != LLM_INTERNAL_PIPELINE_ID:
            raise ValueError(f"Source data unavailable: {table}. Select LLM internal or restore source access")
        # Overwrite client-supplied task metadata, including when restrictions are removed.
        task["unavailable_tables"] = blocked
    req.unavailable_tables = blocked
    req.plan["unavailable_tables"] = blocked


def _apply_ui_leaf_pipeline_options(req: UiRunRequest, leaf_tasks: List[Dict[str, Any]]) -> None:
    config = _dataset_config(req.dataset)
    recommendations = recommend_leaf_pipelines(
        leaf_tasks, config.csv_dir, config.schema_info,
        dataset=config.name, unavailable_tables=req.unavailable_tables,
    )
    choices: Dict[str, str] = {}
    for task in leaf_tasks:
        if not isinstance(task, dict):
            continue
        table_name = str(task.get("table_name") or task.get("table") or "").strip()
        recommendation = recommendations.get(table_name)
        if recommendation:
            task["pipeline_recommendation"] = recommendation
        pipeline = _canonical_pipeline_id(
            req.leaf_pipeline_choices.get(table_name)
            or (recommendation or {}).get("pipeline")
        )
        if pipeline not in {
            RAG_PIPELINE_ID,
            PLANNER_ONLY_PUSHDOWN_MODEL_ID,
            PLANNER_ONLY_EXPLANATION_MODEL_ID,
            ITERATIVE_PIPELINE_MODEL_ID,
            LLM_INTERNAL_PIPELINE_ID,
            SQL_TABLE_PIPELINE_ID,
        }:
            raise ValueError(f"Unsupported UI pipeline for {table_name}: {pipeline}")
        options = req.leaf_pipeline_options.get(table_name)
        if pipeline == RAG_PIPELINE_ID and options:
            if options.iterative:
                pipeline = ITERATIVE_PIPELINE_MODEL_ID
            elif options.pushdown:
                pipeline = PLANNER_ONLY_PUSHDOWN_MODEL_ID
        choices[table_name] = pipeline
    req.leaf_pipeline_choices = choices

def _run_llm_internal_query(
    question: str,
    dataset: str,
    temperature: float,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    output_columns: Optional[List[str]] = None,
    prompt_sink: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any], str]:
    use_plain_results = uses_plain_internal_results(dataset)
    output_columns = internal_knowledge_output_columns(output_columns)

    def parse_plain_results(text: str) -> List[Dict[str, Any]]:
        return parse_internal_rows(text, output_columns)

    def validate(text: str) -> Tuple[bool, Optional[str]]:
        try:
            if use_plain_results:
                parse_plain_results(text)
            else:
                _parse_answer_json(text)
            return True, None
        except ValueError as exc:
            return False, str(exc)

    prompt = build_internal_knowledge_prompt(dataset, question, output_columns)
    internal_provider = PLANNER_LLM_PROVIDER
    internal_model = (
        PLANNER_LLM_MODEL
        if internal_provider in {"openai", "openai-compatible"}
        else MODEL_ROUTING[LLM_INTERNAL_PIPELINE_ID]
    )
    raw_output = _call_model_with_retry(
        internal_model,
        prompt,
        temperature,
        provider=internal_provider,
        max_tries=2,
        validator=validate,
        status_event=status_event,
        prompt_sink=prompt_sink,
    )
    output_is_valid, validation_error = validate(raw_output)
    if not output_is_valid:
        _log_event({
            "type": "llm_internal_invalid_output",
            "dataset": dataset,
            "model": internal_model,
            "model_provider": internal_provider,
            "error": validation_error,
            "output_chars": len(raw_output),
            "fallback_answer": [],
        })
        # Internal-knowledge mode explicitly prefers abstaining over inventing
        # data. After all JSON retries are exhausted, keep the UI run alive and
        # represent that abstention as an empty result.
        answer = []
    elif use_plain_results:
        answer = [
            {"result": row, "provenance": []}
            for row in parse_plain_results(raw_output)
        ]
    else:
        answer = _parse_answer_json(raw_output)

    def assessment_status(event_type: str, payload: Dict[str, Any]) -> None:
        if status_event:
            status_event(
                "confidence_prompt" if event_type == "generation_prompt" else event_type,
                {**payload, "stage": "confidence_assessment"},
            )

    confidence = _assess_llm_internal_confidence(
        question=question,
        generation_prompt=prompt,
        generated_output=answer,
        temperature=temperature,
        model=internal_model,
        provider=internal_provider,
        status_event=assessment_status,
    )
    return answer, raw_output, confidence, prompt


def _assess_llm_internal_confidence(
    question: str,
    generated_output: List[Dict[str, Any]],
    temperature: float,
    model: str,
    provider: str,
    status_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    generation_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    def parse_assessment(text: str) -> Dict[str, Any]:
        return parse_confidence(text, len(generated_output))

    def validate_assessment(text: str) -> Tuple[bool, Optional[str]]:
        try:
            parse_assessment(text)
            return True, None
        except ValueError as exc:
            return False, str(exc)

    assessment_prompt = confidence_prompt(question, generated_output, generation_prompt)
    assessment_error = None
    try:
        raw_assessment = _call_model_with_retry(
            model,
            assessment_prompt,
            temperature,
            provider=provider,
            max_tries=2,
            validator=validate_assessment,
            retry_suffix=confidence_retry_suffix(len(generated_output)),
            status_event=status_event,
        )
        assessment = parse_assessment(raw_assessment)
    except Exception as exc:
        # Confidence is optional metadata: failed requests or malformed ratings must not discard
        # the generated answer or be presented as a factual low-confidence rating.
        assessment_error = str(exc)
        assessment = {
            "level": "unknown",
            "reason": "Confidence assessment unavailable: the request failed or the model returned an invalid assessment.",
            "row_assessments": [],
        }
    return {
        "type": "llm_confidence",
        "pipeline": LLM_INTERNAL_PIPELINE_ID,
        "stage": "generation",
        "level": assessment["level"],
        "reason": assessment["reason"],
        "row_assessments": assessment["row_assessments"],
        "assessment_method": "llm_self_assessment",
        "model": model,
        "model_provider": provider,
        "assessment_status": "unavailable" if assessment_error else "complete",
        "assessment_error": assessment_error,
    }

def _run_ui_ap_explanation_for_csv_files(
    sql_query: str,
    csv_files: List[str],
    dataset: Optional[str] = None,
    probability_metadata: Dict[str, Any] | None = None,
    semantic_matching: bool = False,
    matching_event: Optional[Callable] = None,
) -> Dict[str, Any]:
    preparation_started = time.monotonic()
    matching_seconds = 0.0
    matching_trace = None
    llm_tables = set((probability_metadata or {}).get("llm_tables") or [])
    llm_tables.update(source.get("table") for source in (probability_metadata or {}).get("source_probabilities", [])
                      if source.get("pipeline") == LLM_INTERNAL_PIPELINE_ID and source.get("table"))
    if semantic_matching or llm_tables:
        matching_limits = resolve_matching_limits(
            context_tokens=OLLAMA_NUM_CTX if PLANNER_LLM_PROVIDER == "ollama" else None,
            default_output_tokens=LLM_MAX_TOKENS)
        matching_started = time.monotonic()
        prepared = prepare_semantic_joins(
            sql_query, csv_files, EXPLANATION_BUCKET_DIR,
            lambda prompt: _generate_model(PLANNER_LLM_PROVIDER, PLANNER_LLM_MODEL, prompt, 0.0,
                max_output_tokens=matching_limits["max_output_tokens"]),
            delimiter=EXPLANATION_CSV_DELIMITER, event=matching_event,
            max_output_tokens=matching_limits["max_output_tokens"],
            context_tokens=matching_limits["context_tokens"],
            schema_info=_dataset_config(dataset).schema_info,
            source_backed_columns=(probability_metadata or {}).get("source_backed_columns"),
            llm_tables=None if semantic_matching else llm_tables,
        )
        matching_seconds = time.monotonic() - matching_started
        matching_trace = prepared["trace"]
        matching_trace["budget_policy"] = matching_limits
        csv_files = prepared["csv_files"]
        probability_metadata = dict(probability_metadata or {})
        mappings = prepared.get("mapping_columns_by_file") or {}
        if matching_trace.get("mapping_file"):
            mappings[matching_trace["mapping_file"]] = prepared["mapping_columns"]
        if mappings:
            probability_metadata.setdefault("compute_probability", True)
            probability_metadata["probability_columns"] = {
                **probability_metadata.get("probability_columns", {}),
                **{filename: "__probability" for filename in mappings},
            }
            probability_metadata["csv_columns"] = {
                **probability_metadata.get("csv_columns", {}),
                **mappings,
            }
    service_sql_query = _service_sql_for_dataset(
        matching_trace["rewritten_sql"] if matching_trace else sql_query, dataset)
    if matching_trace:
        if probability_metadata.get("probability_columns"):
            service_sql_query = protect_probability_projection(service_sql_query, probability_metadata.get("csv_columns", {}))
        matching_trace["service_sql"] = service_sql_query
        if matching_event:
            matching_event("matching_sql", {"semantic_matching": matching_trace})
    explanation_client = ExplanationClient(
        base_url=EXPLANATION_URL,
        post_endpoint=EXPLANATION_ENDPOINT,
        timeout=EXPLANATION_REQUEST_TIMEOUT,
        event_logger=_log_event,
    )
    ap_started = time.monotonic()
    explanation_output = explanation_client.run_explanation(
        sql_query=service_sql_query,
        csv_files=csv_files,
        compute_probability=(probability_metadata or {}).get("compute_probability", True),
        probability_columns=(probability_metadata or {}).get("probability_columns", {}),
        csv_columns=(probability_metadata or {}).get("csv_columns", {}),
        delimiter=EXPLANATION_CSV_DELIMITER,
    )
    ap_seconds = time.monotonic() - ap_started
    response_text = render_explanation_markdown(
        sql_query, csv_files, explanation_output, probability_metadata,
    )

    return {
        "execution_metrics": {"ap_seconds": ap_seconds, "matching_seconds": matching_seconds, "preparation_seconds": ap_started - preparation_started},
        "semantic_matching": matching_trace,
        "scope": "query",
        "query_sql": sql_query,
        "service_sql": service_sql_query,
        "generated_csv_files": csv_files,
        "explanation_output": explanation_output,
        "response_text": response_text,
        "probability_metadata": probability_metadata or {},
    }

def _answer_from_ap_explanation(explanation: Dict[str, Any]) -> List[Dict[str, Any]]:
    output = explanation.get("explanation_output")
    if not isinstance(output, dict):
        return []

    result = output.get("result")
    if not isinstance(result, dict):
        return []

    derivations = result.get("derivations")
    if not isinstance(derivations, list):
        return []

    answer: List[Dict[str, Any]] = []
    for derivation in derivations:
        if not isinstance(derivation, dict):
            continue
        row = derivation.get("answer")
        if not isinstance(row, dict):
            continue
        answer.append({
            "result": row,
            "provenance": derivation.get("provenance"),
            "probability": derivation.get("probability"),
            "probability_unavailable_reason": (
                explanation.get("probability_metadata", {}).get("probability_unavailable_reason",
                    "Probability computation skipped because input probabilities are unknown.")
                if explanation.get("probability_metadata", {}).get("compute_probability") is False
                else "The explanation service did not return a probability."
            ),
        })
    return answer


def _provenance_row_ids(provenance: Any, known_row_ids: set[str]) -> List[str]:
    found: List[str] = []
    seen: set[str] = set()
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(re.escape(row_id) for row_id in sorted(known_row_ids, key=len, reverse=True))
        + r")(?![A-Za-z0-9_])"
    ) if known_row_ids else None

    def visit(value: Any) -> None:
        if isinstance(value, str):
            if value in known_row_ids:
                matches = [value]
            else:
                matches = (match.group(0) for match in pattern.finditer(value)) if pattern else []
            for row_id in matches:
                if row_id not in seen:
                    seen.add(row_id)
                    found.append(row_id)
            return
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        if isinstance(value, dict):
            for item in value.values():
                visit(item)

    visit(provenance)
    return found


def _page_zero_provenance_aliases(
    leaf_outputs: List[Dict[str, Any]],
) -> Dict[str, str]:
    """Map AP/ProvSQL page-zero tuple names back to gateway row identifiers.

    CSV rows are inserted in ``parsed_output`` order. PostgreSQL tuple offsets
    on heap page zero therefore use that same one-based order. The AP service
    normally returns the row data (including ``*_rownum``), but can omit it
    while retaining a formula token such as ``races@p0r1``. These aliases keep
    that source row attributable in the final answer.
    """
    aliases: Dict[str, str] = {}
    seen_row_ids: Dict[str, set[str]] = defaultdict(set)
    for leaf in leaf_outputs:
        table_name = str(leaf.get("table_name") or "").strip()
        if not table_name:
            continue
        page_zero_offset = 0
        for item in leaf.get("parsed_output") or []:
            if not isinstance(item, dict):
                continue
            row_id = item.get("row_id")
            values = item.get("values")
            if not isinstance(row_id, str) or not isinstance(values, dict):
                continue
            if row_id in seen_row_ids[table_name]:
                continue
            seen_row_ids[table_name].add(row_id)
            page_zero_offset += 1
            aliases[f"{table_name}@p0r{page_zero_offset}"] = row_id
    return aliases


def _provenance_alias_row_ids(
    provenance: Any,
    aliases: Dict[str, str],
) -> List[str]:
    found: List[str] = []
    seen: set[str] = set()
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
        + r")(?![A-Za-z0-9_])"
    ) if aliases else None

    def visit(value: Any) -> None:
        if isinstance(value, str):
            for match in pattern.finditer(value) if pattern else []:
                row_id = aliases[match.group(0)]
                if row_id not in seen:
                    seen.add(row_id)
                    found.append(row_id)
            return
        if isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            for child in value.values():
                visit(child)

    visit(provenance)
    return found


def _retrieval_confidence_band(score: float) -> str:
    if score >= 0.75:
        return "close"
    if score >= 0.50:
        return "relevant"
    if score >= 0.25:
        return "weak"
    return "far"


def _annotate_final_answer(
    answer: List[Dict[str, Any]],
    leaf_outputs: List[Dict[str, Any]],
    rows_by_id: Dict[str, Any],
    semantic_matching: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    rows_by_id = dict(rows_by_id)
    mapping_traces = (semantic_matching or {}).get("joins") or [semantic_matching or {}]
    mapping_tables = [trace["mapping_table"] for trace in mapping_traces if trace.get("mapping_table")]
    mapping_row_ids = []
    mapping_aliases = {}
    for trace in mapping_traces:
        table = trace.get("mapping_table", "")
        for index, row in enumerate(trace.get("mapping_rows", []), start=1):
            row_id = row.get(table + "_rownum")
            if row_id:
                mapping_row_ids.append(row_id)
                mapping_aliases[f"{table}@p0r{index}"] = row_id
                rows_by_id[row_id] = {
                    "table": table, "pipeline": "semantic-matching",
                    "source_identifier": row_id, "values": row,
                }
    leaf_annotations = _collect_leaf_annotations(leaf_outputs)
    resolved_probabilities = resolve_row_probabilities(leaf_outputs)
    for row_id in mapping_row_ids:
        mapping_table = rows_by_id[row_id]["table"]
        row = rows_by_id[row_id]["values"]
        try:
            probability = float(row.get("__probability"))
        except (TypeError, ValueError):
            probability = None
        resolved_probabilities[(mapping_table, row_id)] = {
            "table": mapping_table, "row_id": row_id, "pipeline": "semantic-matching",
            "probability": probability if valid_probability(probability) else None,
            "metric": "semantic_match_decision",
        }
    known_row_ids = set(rows_by_id)
    provenance_aliases = _page_zero_provenance_aliases(leaf_outputs)
    provenance_aliases.update(mapping_aliases)
    rag_evidence: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    llm_annotations_by_table: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for annotation in leaf_annotations:
        annotation_type = annotation.get("type")
        if annotation_type == "rag_similarity":
            for evidence in annotation.get("evidence") or []:
                if isinstance(evidence, dict) and isinstance(evidence.get("row_id"), str):
                    rag_evidence[evidence["row_id"]].append({
                        **evidence,
                        "pipeline": annotation.get("pipeline"),
                        "embedding_model": annotation.get("embedding_model"),
                    })
        elif annotation_type == "llm_confidence":
            table_name = str((annotation.get("scope") or {}).get("table") or "")
            llm_annotations_by_table[table_name].append(annotation)

    level_rank = {"low": 0, "medium": 1, "high": 2}
    for result_index, item in enumerate(answer, start=1):
        if not isinstance(item, dict):
            continue
        provenance_row_ids = _provenance_row_ids(item.get("provenance"), known_row_ids)
        for row_id in _provenance_alias_row_ids(item.get("provenance"), provenance_aliases):
            if row_id in known_row_ids and row_id not in provenance_row_ids:
                provenance_row_ids.append(row_id)
        row_ids = provenance_row_ids
        if not row_ids:
            row_ids = list(known_row_ids)

        source_rows = [rows_by_id[row_id] for row_id in row_ids if row_id in rows_by_id]
        source_pipelines = sorted({
            str(source.get("pipeline") or "")
            for source in source_rows
            if source.get("pipeline")
        })
        provenance_annotations = [{
            "type": "final_answer_provenance_source",
            "source_type": "pipeline",
            "pipelines": source_pipelines,
            "source_rows": [
                {
                    "row_id": row_id,
                    "table": str((rows_by_id.get(row_id) or {}).get("table") or ""),
                    "pipeline": str((rows_by_id.get(row_id) or {}).get("pipeline") or ""),
                    "source_identifier": next(
                        (
                            str(evidence.get("source_id"))
                            for evidence in rag_evidence.get(row_id, [])
                            if evidence.get("source_id")
                            and evidence.get("pipeline")
                            == (rows_by_id.get(row_id) or {}).get("pipeline")
                        ),
                        str((rows_by_id.get(row_id) or {}).get("source_identifier") or row_id),
                    ),
                }
                for row_id in provenance_row_ids
                if row_id in rows_by_id
            ],
            "scope": {"type": "result", "index": result_index},
        }]
        # Semantic bridge rows are created after leaf extraction, so they are
        # absent from rows_by_id. Attribute only tokens present in this result;
        # retain AP's exact tuple identity instead of guessing a CSV row number.
        semantic_tokens: List[str] = []

        def collect_semantic_tokens(value: Any) -> None:
            if isinstance(value, str):
                for token in re.findall(
                    r"(?<![A-Za-z0-9_])(?:semantic_matches_[A-Za-z0-9_]+"
                    + ("|" + "|".join(re.escape(table) for table in mapping_tables) if mapping_tables else "")
                    + r")@(?:k[0-9a-fA-F]+|p[0-9]+r[0-9]+)(?![A-Za-z0-9_])",
                    value,
                ):
                    if token not in semantic_tokens:
                        semantic_tokens.append(token)
            elif isinstance(value, list):
                for child in value:
                    collect_semantic_tokens(child)
            elif isinstance(value, dict):
                for child in value.values():
                    collect_semantic_tokens(child)

        collect_semantic_tokens(item.get("provenance"))
        resolved_mapping_tables = {rows_by_id[row_id]["table"] for row_id in mapping_row_ids
                                   if row_id in provenance_row_ids}
        semantic_tokens = [token for token in semantic_tokens
                           if token.split("@", 1)[0] not in resolved_mapping_tables]
        if semantic_tokens:
            provenance_annotations[0]["pipelines"] = sorted({*source_pipelines, "semantic-matching"})
            provenance_annotations[0]["source_rows"].extend({
                "row_id": token,
                "table": token.split("@", 1)[0],
                "pipeline": "semantic-matching",
                "source_identifier": token,
            } for token in semantic_tokens)
        confidence_annotations: List[Dict[str, Any]] = []

        contributing_rag = [
            evidence
            for row_id in row_ids
            for evidence in rag_evidence.get(row_id, [])
            if isinstance(evidence.get("score"), (int, float))
        ]
        if contributing_rag:
            minimum_score = min(float(evidence["score"]) for evidence in contributing_rag)
            confidence_annotations.append({
                "type": "final_answer_confidence",
                "source_type": "rag_retrieval",
                "pipelines": sorted({
                    str(evidence.get("pipeline") or RAG_PIPELINE_ID)
                    for evidence in contributing_rag
                }),
                "metric": "faiss_relevance",
                "score": minimum_score,
                "level": _retrieval_confidence_band(minimum_score),
                "aggregation": "minimum_contributing_score",
                "source_row_ids": sorted({
                    str(evidence["row_id"]) for evidence in contributing_rag
                }),
                "source_ids": sorted({
                    str(evidence["source_id"])
                    for evidence in contributing_rag
                    if evidence.get("source_id")
                }),
                "reason": "The final result uses the weakest relevance score among its contributing retrieved rows.",
                "scope": {"type": "result", "index": result_index},
            })

        llm_tables = {
            str(source.get("table") or "")
            for source in source_rows
            if source.get("pipeline") == LLM_INTERNAL_PIPELINE_ID
        }
        contributing_llm = [
            annotation
            for table_name in llm_tables
            for annotation in llm_annotations_by_table.get(table_name, [])
        ]
        if contributing_llm:
            lowest = min(
                contributing_llm,
                key=lambda annotation: level_rank.get(str(annotation.get("level")), -1),
            )
            confidence_annotations.append({
                "type": "final_answer_confidence",
                "source_type": "llm_internal",
                "pipelines": [LLM_INTERNAL_PIPELINE_ID],
                "level": lowest.get("level"),
                "aggregation": "lowest_contributing_level",
                "reason": lowest.get("reason"),
                "assessment_method": "llm_self_assessment",
                "source_tables": sorted(llm_tables),
                "scope": {"type": "result", "index": result_index},
            })

        sql_rows = [
            row_id for row_id in row_ids
            if (rows_by_id.get(row_id) or {}).get("pipeline") == SQL_TABLE_PIPELINE_ID
        ]
        if sql_rows:
            confidence_annotations.append({
                "type": "final_answer_confidence",
                "source_type": "deterministic_sql",
                "pipelines": [SQL_TABLE_PIPELINE_ID],
                "level": "verified_execution",
                "source_row_ids": sql_rows,
                "reason": "These contributing rows were read deterministically from the selected table; this is not a probability of source-data correctness.",
                "scope": {"type": "result", "index": result_index},
            })

        row_probabilities = [source for source in resolved_probabilities.values()
                             if source["row_id"] in provenance_row_ids]
        probability = item.get("probability")
        probability_annotations = [{
            "type": "final_answer_probability",
            "source_type": "explanation_service",
            "probability": probability if valid_probability(probability) else None,
            "aggregation": "service_provenance",
            "source_probabilities": row_probabilities,
            "complete": valid_probability(probability),
            "reason": ("Computed by the explanation service from tuple probabilities and provenance."
                       if valid_probability(probability) else item.get("probability_unavailable_reason")
                       or "The explanation service did not return a probability."),
            "scope": {"type": "result", "index": result_index},
        }]

        item["source_pipelines"] = source_pipelines
        item["provenance_annotations"] = provenance_annotations
        item["probability_annotations"] = probability_annotations
        item["confidence_annotations"] = confidence_annotations

    return answer


# =========================
# Provenance helpers
# =========================
def _parse_answer_json(text: str) -> List[Dict[str, Any]]:
    array_text, extraction_error = _extract_json_array_text(text)
    if array_text is None:
        raise ValueError(f"Invalid JSON: {extraction_error}")
    try:
        obj = json.loads(array_text)
    except Exception as e:
        raise ValueError(f"Invalid JSON: {e}")

    if not isinstance(obj, list):
        raise ValueError("Model output is not a JSON array")

    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            raise ValueError(f"Item {i} is not an object")

        if set(item.keys()) != {"result", "provenance"}:
            raise ValueError(f"Item {i} must have exactly these keys: result, provenance")

        if not isinstance(item["result"], dict):
            raise ValueError(f"Item {i}.result must be an object")

        prov = item["provenance"]
        if not isinstance(prov, list):
            raise ValueError(f"Item {i}.provenance must be a list")

        for j, ws in enumerate(prov):
            if not isinstance(ws, list):
                raise ValueError(f"Item {i}.provenance[{j}] must be a list")
            for k, rid in enumerate(ws):
                if not isinstance(rid, str):
                    raise ValueError(f"Item {i}.provenance[{j}][{k}] must be a string")

    return obj

def _display_value(value: Any) -> str:
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value.strip()
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        text = str(value)

    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")
    if len(text) > GATEWAY_MARKDOWN_MAX_CELL_CHARS:
        text = text[: GATEWAY_MARKDOWN_MAX_CELL_CHARS - 3].rstrip() + "..."
    return text

def _markdown_cell(value: Any) -> str:
    return _display_value(value).replace("|", "\\|")

def _markdown_code(value: str) -> str:
    return "`" + value.replace("`", "\\`") + "`"

def _render_markdown_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "No rows."

    columns: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in columns:
                columns.append(key)

    visible_rows = rows[:GATEWAY_MARKDOWN_MAX_ROWS]
    header = "| " + " | ".join(_markdown_cell(col) for col in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_markdown_cell(row.get(col, "")) for col in columns) + " |"
        for row in visible_rows
    ]

    table = "\n".join([header, separator, *body])
    omitted = len(rows) - len(visible_rows)
    if omitted > 0:
        table += f"\n\nShowing {len(visible_rows)} of {len(rows)} rows."
    return table

def _result_label(result: Dict[str, Any]) -> str:
    if not result:
        return "{}"
    parts = [f"{key}={_display_value(value)}" for key, value in result.items()]
    return ", ".join(parts)

def _provenance_label(provenance: Any) -> str:
    if not isinstance(provenance, list) or not provenance:
        return ""

    witness_labels: List[str] = []
    for witness_set in provenance:
        if isinstance(witness_set, list):
            witness_labels.append(" + ".join(_markdown_code(str(rid)) for rid in witness_set))
        else:
            witness_labels.append(_markdown_code(str(witness_set)))
    return "<br>".join(witness_labels)

def _raw_json_details(raw_payload: Any, summary: str = "Raw JSON") -> str:
    if not GATEWAY_MARKDOWN_INCLUDE_RAW:
        return ""
    raw_text = json.dumps(raw_payload, ensure_ascii=False, indent=2)
    return f"\n\n<details>\n<summary>{summary}</summary>\n\n```json\n{raw_text}\n```\n\n</details>"

def _render_answer_items_markdown(answer_items: List[Dict[str, Any]]) -> str:
    if not answer_items:
        return "### Answer\n\nNo results found.\n\n### Provenance\n\nNo provenance rows."

    result_rows = [
        item.get("result", {})
        for item in answer_items
        if isinstance(item, dict) and isinstance(item.get("result"), dict)
    ]
    provenance_rows = [
        {
            "result": _result_label(item.get("result", {})),
            "supporting_rows": _provenance_label(item.get("provenance")),
        }
        for item in answer_items
        if isinstance(item, dict)
    ]

    markdown = (
        "### Answer\n\n"
        + _render_markdown_table(result_rows)
        + "\n\n### Provenance\n\n"
        + _render_markdown_table(provenance_rows)
    )
    return markdown + _raw_json_details(answer_items)

def _render_planner_first_markdown(planner_result: Dict[str, Any]) -> str:
    plan = planner_result.get("plan") or {}
    leaf_outputs = planner_result.get("leaf_outputs") or []
    leaf_rows: List[Dict[str, Any]] = []

    for index, leaf in enumerate(leaf_outputs):
        parsed = leaf.get("parsed_output")
        if isinstance(parsed, list):
            output_rows = len(parsed)
        else:
            output_rows = 0

        context_data = leaf.get("context_data") or {}
        context_rows = sum(len(rows) for rows in context_data.values() if isinstance(rows, dict))
        leaf_rows.append({
            "leaf": index + 1,
            "table": leaf.get("table_name", ""),
            "retrieval_query": leaf.get("retrieval_query", ""),
            "context_rows": context_rows,
            "output_rows": output_rows,
            "valid": leaf.get("valid_leaf_output", False),
            "parse_error": leaf.get("parse_error") or "",
        })

    joins = plan.get("joins") or []
    post_ops = plan.get("post_ops") or []
    summary_rows = [{
        "query_type": plan.get("query_type", ""),
        "leaf_tasks": len(leaf_outputs),
        "joins": len(joins),
        "post_ops": len(post_ops),
    }]

    markdown = (
        "### Planner Only Result\n\n"
        + _render_markdown_table(summary_rows)
        + "\n\n### Leaf Tasks\n\n"
        + _render_markdown_table(leaf_rows)
    )

    return markdown + _raw_json_details(planner_result, summary="Raw planner output")

def _render_chat_response(raw_text: str, parsed_payload: Optional[Any] = None) -> str:
    if GATEWAY_RESPONSE_FORMAT not in {"markdown", "md", "ui"}:
        return raw_text

    payload = parsed_payload
    if payload is None:
        try:
            payload = json.loads(raw_text)
        except Exception:
            array_text, _ = _extract_json_array_text(raw_text)
            if array_text is not None:
                try:
                    payload = json.loads(array_text)
                except Exception:
                    payload = None

    try:
        if isinstance(payload, list):
            return _render_answer_items_markdown(payload)
        if isinstance(payload, dict) and "leaf_outputs" in payload:
            return _render_planner_first_markdown(payload)
    except Exception as e:
        _log_event({
            "type": "markdown_render_error",
            "error": str(e),
            "raw_text": raw_text,
        })

    return raw_text

def _collect_provenance_rows(
    answer_items: List[Dict[str, Any]],
    dataset: Optional[str] = None,
) -> Dict[str, Any]:
    rows_by_id: Dict[str, Any] = {}
    missing_ids: List[str] = []

    for item in answer_items:
        for witness_set in item["provenance"]:
            for rid in witness_set:
                if rid in rows_by_id:
                    continue
                resolved = _resolve_row_by_rid(rid, dataset=dataset)
                if resolved is None:
                    missing_ids.append(rid)
                else:
                    rows_by_id[rid] = resolved

    return {
        "rows_by_id": rows_by_id,
        "missing_ids": sorted(set(missing_ids)),
    }

def _validate_provenance_structure(
    answer_items: List[Dict[str, Any]],
    rows_by_id: Dict[str, Any],
) -> List[str]:
    errors: List[str] = []

    for i, item in enumerate(answer_items):
        prov = item["provenance"]
        seen_ws = set()

        for j, ws in enumerate(prov):
            if len(ws) == 0:
                errors.append(f"result[{i}] witness_set[{j}] is empty")

            if len(ws) != len(set(ws)):
                errors.append(f"result[{i}] witness_set[{j}] contains duplicate row ids")

            for rid in ws:
                if rid not in rows_by_id:
                    errors.append(f"result[{i}] witness_set[{j}] references unknown row id '{rid}'")

            ws_key = tuple(sorted(ws))
            if ws_key in seen_ws:
                errors.append(f"result[{i}] contains duplicate witness set {ws}")
            seen_ws.add(ws_key)

    return errors

def _build_schema_subset_from_rows(
    rows_by_id: Dict[str, Any],
    dataset: Optional[str] = None,
) -> Dict[str, Any]:
    schema_info = _dataset_config(dataset).schema_info
    tables = sorted({info["table"] for info in rows_by_id.values()})
    return {t: schema_info[t] for t in tables if t in schema_info}

def _provenance_to_formula(prov: List[List[str]]) -> str:
    parts = []
    for ws in prov:
        if len(ws) == 1:
            parts.append(ws[0])
        else:
            parts.append("(" + " AND ".join(ws) + ")")
    return " OR ".join(parts)

def _explain_provenance_with_model(
    question: str,
    answer_items: List[Dict[str, Any]],
    rows_by_id: Dict[str, Any],
    temperature: float = 0.0,
    explainer_model: Optional[str] = None,
    dataset: Optional[str] = None,
) -> str:
    schema_info = _build_schema_subset_from_rows(rows_by_id, dataset=dataset)
    model_name = explainer_model or EXPLAIN_MODEL

    prompt = EXPLAIN_PROMPT_TEMPLATE.format(
        schema_info=json.dumps(schema_info, ensure_ascii=False, indent=2),
        question=question,
        answer_with_provenance=json.dumps(answer_items, ensure_ascii=False, indent=2),
        rows_by_id=json.dumps(rows_by_id, ensure_ascii=False, indent=2),
    )

    last = ""
    for attempt in range(1, EXPLAIN_MAX_TRIES + 1):
        print("\n========== EXPLAIN PROMPT START ==========\n", flush=True)
        print(prompt, flush=True)
        print("\n========== EXPLAIN PROMPT END ==========\n", flush=True)
        out = _ollama_generate(model_name, prompt, temperature)
        last = out.strip()
        _log_event({
            "type": "explain_attempt",
            "model": model_name,
            "attempt": attempt,
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "output": last,
            "output_chars": len(last),
            "empty": not bool(last),
        })
        if last:
            return last

        _log_event({
            "type": "explain_attempt_empty",
            "model": model_name,
            "attempt": attempt,
        })

    return last

# =========================
# Routes (OpenAI-compatible: OpenWebUI has already an OPENAI-compatible backend, so we can just mimic that) 
# =========================

UI_DIR = PROJECT_ROOT / "ui"

def _ui_file_response(path: Path) -> FileResponse:
    return FileResponse(
        path,
        headers={
            "Cache-Control": "no-store, max-age=0",
            "Pragma": "no-cache",
        },
    )

@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/ui")

@app.get("/ui/technical", response_class=HTMLResponse)
@app.get("/ui/technical/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
@app.get("/ui/", response_class=HTMLResponse)
def ui_index() -> FileResponse:
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found")
    return _ui_file_response(index_path)

@app.get("/ui/demo", response_class=HTMLResponse)
@app.get("/ui/demo/", response_class=HTMLResponse)
def ui_demo() -> FileResponse:
    demo_path = UI_DIR / "demo.html"
    if not demo_path.exists():
        raise HTTPException(status_code=404, detail="Demo UI not found")
    return _ui_file_response(demo_path)

@app.get("/ui/{asset_name}")
def ui_asset(asset_name: str) -> Any:
    if asset_name == "csv":
        return ui_csv_files()

    if asset_name not in {"app.js", "styles.css", "source.html", "source.js", "demo.js", "demo.css"}:
        raise HTTPException(status_code=404, detail="UI asset not found")

    asset_path = UI_DIR / asset_name
    if not asset_path.exists():
        raise HTTPException(status_code=404, detail=f"UI asset not found: {asset_name}")
    return _ui_file_response(asset_path)

@app.get("/ui/data/source-table")
def ui_source_table(dataset: str, table: str, row_id: str = "", page: int = 0) -> Dict[str, Any]:
    config = _dataset_config(dataset)
    _load_csvs_once(config.name)
    runtime = _dataset_runtime(config.name)
    if table not in runtime.csv_cache:
        raise HTTPException(status_code=404, detail="Source table not found")
    rows = runtime.csv_cache[table]
    if row_id:
        position = runtime.csv_rid_index[table].get(row_id)
        if position is None:
            raise HTTPException(status_code=404, detail="Source tuple not found in the original dataset")
        page = position // 100
    page = max(0, min(page, max(0, (len(rows) - 1) // 100)))
    return {"table": table, "dataset": config.name, "total": len(rows), "page": page,
            "page_size": 100, "rows": rows[page * 100:(page + 1) * 100]}

@app.get("/ui/csv", response_class=HTMLResponse)
def ui_csv_files() -> HTMLResponse:
    rows = []
    if EXPLANATION_BUCKET_DIR.exists():
        for path in sorted(EXPLANATION_BUCKET_DIR.glob("*.csv")):
            try:
                preview = path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                preview = f"Could not read {path.name}: {e}"
            rows.append(
                "<section class='csv-card'>"
                f"<h2>{html.escape(path.name)}</h2>"
                f"<pre>{html.escape(preview)}</pre>"
                "</section>"
            )

    body = "\n".join(rows) if rows else "<p class='empty'>No generated CSV files yet.</p>"
    return HTMLResponse(
        """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Generated CSV files</title>
    <link rel="stylesheet" href="/ui/styles.css?v=flow-6" />
  </head>
  <body>
    <main class="csv-page">
      <header class="csv-header">
        <div>
          <p class="eyebrow">Generated Data</p>
          <h1>CSV files produced by the selected pipelines</h1>
        </div>
        <a class="button-link" href="/ui">Back to workspace</a>
      </header>
      """
        + body
        + """
    </main>
  </body>
</html>
        """
    )

def _resolve_input_query(query: str, dataset: str, input_type: str = "auto") -> Dict[str, Any]:
    schema = _dataset_config(dataset).schema_info
    try:
        return resolve_query(
            query, schema,
            lambda prompt: _generate_model(PLANNER_LLM_PROVIDER, PLANNER_LLM_MODEL, prompt, 0.0),
            input_type=input_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"NL-to-SQL translation failed: {exc}") from exc


@app.post("/ui/plan")
def ui_plan(req: UiPlanRequest) -> Dict[str, Any]:
    explicit_sql = (req.sql or "").strip()
    sql_query = explicit_sql or req.question.strip()
    if not sql_query:
        raise HTTPException(status_code=400, detail="Empty query")

    try:
        config = _dataset_config(req.dataset)
        dataset = config.name
        resolution = _resolve_input_query(sql_query, dataset, "sql" if explicit_sql else req.input_type)
        sql_query = resolution["sql"]
        plan = build_query_plan(sql_query)
        if plan is None:
            raise RuntimeError("build_query_plan returned None")

        plan_dict = plan.to_dict()
        recommendations = recommend_leaf_pipelines(
            plan_dict.get("leaf_tasks", []), config.csv_dir, config.schema_info, dataset=dataset,
        )
        for task in plan_dict.get("leaf_tasks", []):
            if isinstance(task, dict):
                task["pipeline_recommendation"] = recommendations.get(task.get("table_name"))
                if not task.get("question_sql"):
                    task["question_sql"] = _leaf_question_sql(task)

        _log_event({
            "type": "ui_plan",
            "dataset": dataset,
            "sql_query": sql_query,
            "question": req.question,
            "query_resolution": resolution,
            "leaf_tasks": len(plan_dict.get("leaf_tasks", [])),
        })
        return {
            "source": "gateway",
            "dataset": dataset,
            "sql": sql_query,
            "query_resolution": resolution,
            "plan": plan_dict,
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=400 if isinstance(e, ValueError) else 500,
            detail=f"UI planning failed: {e}",
        )

@app.post("/ui/run")
def ui_run(req: UiRunRequest) -> Dict[str, Any]:
    sql_query = req.sql.strip() or req.question.strip()
    if not sql_query:
        raise HTTPException(status_code=400, detail="Empty SQL query")

    leaf_tasks = req.plan.get("leaf_tasks") or []
    if not isinstance(leaf_tasks, list):
        raise HTTPException(status_code=400, detail="plan.leaf_tasks must be a list")

    temperature = 0.0 if req.temperature is None else float(req.temperature)
    leaf_outputs: List[Dict[str, Any]] = []
    pipeline_choices: List[Dict[str, str]] = []
    matching_trace = None

    def on_matching_event(kind, payload):
        nonlocal matching_trace
        matching_trace = payload["semantic_matching"]

    try:
        dataset = _dataset_config(req.dataset).name
        _apply_ui_leaf_pipeline_options(req, leaf_tasks)
        _prepare_ui_semantic_tasks(req, sql_query, dataset)
        _validate_ui_source_restrictions(req, dataset, leaf_tasks)
        sql_reference = _run_ui_sql_reference(sql_query, dataset, req.unavailable_tables)
        selected_started = time.monotonic()
        if _ui_uses_iterative_join_pipeline(leaf_tasks, req.leaf_pipeline_choices):
            print("\n[UI] Running iterative join-aware query pipeline\n", flush=True)
            planner_result = _run_ui_iterative_join_pipeline(
                sql_query=sql_query,
                plan=req.plan,
                temperature=temperature,
                dataset=dataset,
                pushdown=any(
                    options.iterative and options.pushdown
                    for options in req.leaf_pipeline_options.values()
                ),
            )
            leaf_outputs = planner_result.get("leaf_outputs") or []
            pipeline_choices = [
                {
                    "table": str(leaf.get("table_name") or ""),
                    "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                }
                for leaf in leaf_outputs
            ]
        else:
            for task in leaf_tasks:
                if not isinstance(task, dict):
                    continue

                if any(value == LLM_INTERNAL_PIPELINE_ID for value in req.leaf_pipeline_choices.values()):
                    task = _prepare_sequential_leaf_task(task, req.plan, leaf_outputs, dataset)
                table_name = str(task.get("table_name") or task.get("table") or "").strip()
                pipeline = _canonical_pipeline_id(req.leaf_pipeline_choices.get(table_name))
                print(
                    f"\n[UI] Running table '{table_name}' with pipeline '{pipeline}'\n",
                    flush=True,
                )
                leaf_output = _run_ui_leaf_pipeline(
                    task=task,
                    pipeline=pipeline,
                    sql_query=sql_query,
                    temperature=temperature,
                    dataset=dataset,
                )
                leaf_output["pipeline"] = pipeline
                leaf_outputs.append(leaf_output)
                pipeline_choices.append({
                    "table": table_name,
                    "pipeline": pipeline,
                })

        _leaf_answer, rows_by_id, errors = _ui_rows_from_leaf_outputs(leaf_outputs)
        explanations: List[Dict[str, Any]] = []
        answer: List[Dict[str, Any]] = []
        evidence_seconds = time.monotonic() - selected_started
        finalization_started = time.monotonic()
        try:
            explanation = _run_ui_ap_explanation(
                sql_query=sql_query,
                plan=req.plan,
                leaf_outputs=leaf_outputs,
                dataset=dataset,
                semantic_matching=req.semantic_matching,
                matching_event=on_matching_event,
            )
            explanations.append(explanation)
            answer = _answer_from_ap_explanation(explanation)
            answer = _annotate_final_answer(
                answer, leaf_outputs, rows_by_id, explanation.get("semantic_matching"))
        except Exception as e:
            errors.append(f"ap-explanation: {e}")
            _log_event({
                "type": "ui_ap_explanation_error",
                "sql_query": sql_query,
                "error": str(e),
            })

        result = {
            "comparison": _ui_result_comparison(answer, sql_reference, errors),
            "execution_metrics": {
                "total_seconds": time.monotonic() - selected_started,
                "evidence_seconds": evidence_seconds,
                "finalization_seconds": time.monotonic() - finalization_started,
                "ap_seconds": (explanations[-1].get("execution_metrics", {}).get("ap_seconds") if explanations else None),
                "matching_seconds": (explanations[-1].get("execution_metrics", {}).get("matching_seconds", 0) if explanations else None),
                "table_count": len(leaf_outputs),
                "materialized_rows": sum(len(leaf.get("parsed_output") or []) for leaf in leaf_outputs),
                "engine": "AP",
            },
            "semantic_matching": matching_trace,
            "source": "gateway",
            "dataset": dataset,
            "sql": sql_query,
            "plan": req.plan,
            "answer": answer,
            "final_answer_annotations": [
                annotation
                for item in answer
                for annotation in (
                    (item.get("provenance_annotations") or [])
                    + (item.get("probability_annotations") or [])
                    + (item.get("confidence_annotations") or [])
                )
            ],
            "rows_by_id": rows_by_id,
            "leaf_answer": _leaf_answer,
            "leaf_outputs": leaf_outputs,
            "annotations": _collect_leaf_annotations(leaf_outputs),
            "pipeline_choices": pipeline_choices,
            "errors": errors,
            "explanations": explanations,
            "csv_page_url": "/ui/csv",
            "csv_ready": bool(explanations),
        }

        _log_event({
            "type": "ui_run",
            "dataset": dataset,
            "sql_query": sql_query,
            "pipeline_choices": pipeline_choices,
            "answer_rows": len(answer),
            "explanations": len(explanations),
            "errors": errors,
        })
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"UI run failed: {e}")

@app.post("/ui/run/stream")
def ui_run_stream(req: UiRunRequest) -> StreamingResponse:
    sql_query = req.sql.strip() or req.question.strip()
    if not sql_query:
        raise HTTPException(status_code=400, detail="Empty SQL query")

    leaf_tasks = req.plan.get("leaf_tasks") or []
    if not isinstance(leaf_tasks, list):
        raise HTTPException(status_code=400, detail="plan.leaf_tasks must be a list")

    temperature = 0.0 if req.temperature is None else float(req.temperature)
    dataset = _dataset_config(req.dataset).name
    try:
        _apply_ui_leaf_pipeline_options(req, leaf_tasks)
        _prepare_ui_semantic_tasks(req, sql_query, dataset)
        _validate_ui_source_restrictions(req, dataset, leaf_tasks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    def encode_event(event_type: str, payload: Dict[str, Any]) -> str:
        return json.dumps(
            {
                "type": event_type,
                **payload,
            },
            ensure_ascii=False,
        ) + "\n"

    outgoing_events: queue.Queue[Optional[str]] = queue.Queue()

    def event_stream():
        leaf_outputs: List[Dict[str, Any]] = []
        pipeline_choices: List[Dict[str, str]] = []
        explanations: List[Dict[str, Any]] = []
        errors: List[str] = []
        rows_by_id: Dict[str, Any] = {}
        leaf_answer: List[Dict[str, Any]] = []
        answer: List[Dict[str, Any]] = []
        generated_csv_files: List[str] = []
        matching_trace: Dict[str, Any] | None = None

        def emit(event_type: str, payload: Dict[str, Any]) -> None:
            outgoing_events.put(encode_event(event_type, payload))

        def on_matching_event(kind, payload):
            nonlocal matching_trace, generated_csv_files
            matching_trace = payload["semantic_matching"]
            if kind == "matching_done":
                mapping_files = matching_trace.get("mapping_files") or []
                if matching_trace.get("mapping_file"):
                    mapping_files = [*mapping_files, matching_trace["mapping_file"]]
                generated_csv_files = list(dict.fromkeys([*generated_csv_files, *mapping_files]))
            emit(kind, {**payload, "message": kind.replace("_", " ").capitalize()})

        try:
            yield encode_event("start", {
                "message": "Running selected leaf pipelines.",
                "dataset": dataset,
                "leaf_count": len(leaf_tasks),
            })

            yield encode_event("reference_start", {"message": "Computing SQL reference using permitted source tables."})
            sql_reference = _run_ui_sql_reference(sql_query, dataset, req.unavailable_tables)
            yield encode_event("reference_done", {"reference": sql_reference, "message": "SQL reference execution finished."})

            selected_started = time.monotonic()
            if _ui_uses_iterative_join_pipeline(leaf_tasks, req.leaf_pipeline_choices):
                yield encode_event("leaf_start", {
                    "table": "",
                    "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                    "index": 1,
                    "message": "Running iterative join-aware query pipeline.",
                })
                progress_queue: queue.Queue[Tuple[str, Any]] = queue.Queue()

                def forward_progress(event_type: str, payload: Dict[str, Any]) -> None:
                    ui_payload = dict(payload)
                    if "step" in ui_payload and "iterative_step" not in ui_payload:
                        ui_payload["iterative_step"] = ui_payload["step"]
                    progress_queue.put(("event", (event_type, ui_payload)))

                def run_iterative_worker() -> None:
                    try:
                        result = _run_ui_iterative_join_pipeline(
                            sql_query=sql_query,
                            plan=req.plan,
                            temperature=temperature,
                            dataset=dataset,
                            pushdown=any(
                                options.iterative and options.pushdown
                                for options in req.leaf_pipeline_options.values()
                            ),
                            progress_event=forward_progress,
                        )
                        progress_queue.put(("result", result))
                    except Exception as exc:
                        progress_queue.put(("error", exc))

                worker = threading.Thread(target=run_iterative_worker, daemon=True)
                worker.start()
                planner_result: Optional[Dict[str, Any]] = None
                last_event_at = time.monotonic()
                active_stage = "iterative_pipeline"
                active_table = ""
                active_model = ""
                active_provider = ""
                active_stage_started_at = last_event_at
                while planner_result is None:
                    try:
                        item_type, item = progress_queue.get(timeout=1.0)
                    except queue.Empty:
                        if time.monotonic() - last_event_at >= 15.0:
                            elapsed_seconds = int(time.monotonic() - active_stage_started_at)
                            stage_label = (
                                "model extraction"
                                if active_stage == "model_extraction"
                                else "iterative processing"
                            )
                            table_suffix = f" for {active_table}" if active_table else ""
                            yield encode_event("heartbeat", {
                                "message": (
                                    f"Attempting {active_model or stage_label}{table_suffix}; "
                                    f"no response received yet ({elapsed_seconds}s elapsed)."
                                ),
                                "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                                "table": active_table,
                                "stage": active_stage,
                                "elapsed_seconds": elapsed_seconds,
                                "model": active_model,
                                "model_provider": active_provider,
                                "request_status": "attempting",
                            })
                            last_event_at = time.monotonic()
                        continue

                    last_event_at = time.monotonic()
                    if item_type == "event":
                        event_type, payload = item
                        if event_type in {
                            "leaf_retrieval_start",
                            "leaf_model_start",
                            "model_request_start",
                            "model_fallback_start",
                        }:
                            active_stage = str(payload.get("stage") or event_type)
                            active_table = str(payload.get("table") or "")
                            active_model = str(payload.get("model") or "")
                            active_provider = str(payload.get("model_provider") or "")
                            active_stage_started_at = time.monotonic()
                        yield encode_event(event_type, payload)
                    elif item_type == "result":
                        planner_result = item
                    else:
                        raise item

                leaf_outputs = planner_result.get("leaf_outputs") or []
                for leaf_output in leaf_outputs:
                    table_name = str(leaf_output.get("table_name") or "")
                    pipeline_choices.append({
                        "table": table_name,
                        "pipeline": ITERATIVE_PIPELINE_MODEL_ID,
                    })
            else:
                for index, task in enumerate(leaf_tasks):
                    if not isinstance(task, dict):
                        continue

                    if any(value == LLM_INTERNAL_PIPELINE_ID for value in req.leaf_pipeline_choices.values()):
                        task = _prepare_sequential_leaf_task(task, req.plan, leaf_outputs, dataset)
                    table_name = str(task.get("table_name") or task.get("table") or "").strip()
                    pipeline = _canonical_pipeline_id(req.leaf_pipeline_choices.get(table_name))
                    pipeline_choices.append({
                        "table": table_name,
                        "pipeline": pipeline,
                    })
                    yield encode_event("leaf_start", {
                        "table": table_name,
                        "pipeline": pipeline,
                        "index": index + 1,
                        "message": f"Running {table_name} with {pipeline}.",
                    })

                    def forward_leaf_model_status(
                        event_type: str,
                        payload: Dict[str, Any],
                    ) -> None:
                        emit(event_type, {
                            **payload,
                            "table": table_name,
                            "pipeline": pipeline,
                            "stage": payload.get("stage", "model_extraction"),
                        })

                    if pipeline != SQL_TABLE_PIPELINE_ID:
                        requested_model = (
                            PLANNER_LLM_MODEL
                            if pipeline == LLM_INTERNAL_PIPELINE_ID
                            and PLANNER_LLM_PROVIDER in {"openai", "openai-compatible"}
                            else MODEL_ROUTING.get(pipeline, MODEL_ROUTING[LLM_INTERNAL_PIPELINE_ID])
                        )
                        yield encode_event("leaf_model_start", {
                            "table": table_name,
                            "pipeline": pipeline,
                            "stage": "model_extraction",
                            "message": f"Preparing {requested_model} for {table_name}.",
                            "model": requested_model,
                            "model_provider": PLANNER_LLM_PROVIDER,
                            "request_status": "attempting",
                        })

                    if task.get("empty_dependency") or pipeline in {LLM_INTERNAL_PIPELINE_ID, SQL_TABLE_PIPELINE_ID}:
                        yield encode_event("leaf_context", {
                            "table": table_name,
                            "pipeline": pipeline,
                            "message": (
                                "Skipped: a previous linked table returned no records."
                                if task.get("empty_dependency") else
                                "Using previous linked records with internal LLM knowledge."
                                if pipeline == LLM_INTERNAL_PIPELINE_ID and task.get("previous_leaf_records") else
                                "No retrieval needed; using internal LLM knowledge."
                                if pipeline == LLM_INTERNAL_PIPELINE_ID
                                else "No retrieval needed; loading the complete source table."
                            ),
                            "rows": 0,
                            "source_row_ids": [entry["row_id"] for entry in task.get("previous_leaf_sources") or []
                                               if entry.get("row_id")],
                            "source_row_summaries": [json.dumps(entry, ensure_ascii=False)
                                                     for entry in task.get("previous_leaf_records") or []],
                        })
                        leaf_output = _run_ui_leaf_pipeline(
                            task=task,
                            pipeline=pipeline,
                            sql_query=sql_query,
                            temperature=temperature,
                            dataset=dataset,
                            status_event=forward_leaf_model_status,
                        )
                    else:
                        retrieval_query = _build_leaf_retrieval_query(
                            task,
                            include_pushdown=_pipeline_uses_pushdown_retrieval(pipeline),
                        )
                        annotations: List[Dict[str, Any]] = []
                        ctx = retrieve_context_data_iterative(
                            retrieval_query,
                            dataset=dataset,
                            annotation_sink=annotations,
                            annotation_scope={"type": "leaf", "table": table_name},
                            annotation_pipeline=pipeline,
                            unavailable_tables=req.unavailable_tables,
                        )
                        yield encode_event("leaf_context", {
                            "table": table_name,
                            "pipeline": pipeline,
                            "message": f"Context retrieved for {table_name}.",
                            "rows": _context_row_count(ctx),
                            "tables": sorted(ctx.keys()),
                            "retrieval_query": retrieval_query,
                            "context_preview": _context_preview(ctx),
                            "annotations": annotations or [],
                        })
                        leaf_output = _run_ui_leaf_pipeline_with_context(
                            task=task,
                            pipeline=pipeline,
                            sql_query=sql_query,
                            temperature=temperature,
                            retrieval_query=retrieval_query,
                            ctx=ctx,
                            status_event=forward_leaf_model_status,
                        )
                        if annotations:
                            leaf_output["annotations"] = annotations

                    leaf_output["pipeline"] = pipeline
                    leaf_outputs.append(leaf_output)
                    parsed_rows = leaf_output.get("parsed_output") or []
                    yield encode_event("leaf_done", {
                        "table": table_name,
                        "pipeline": pipeline,
                        "rows": len(parsed_rows) if isinstance(parsed_rows, list) else 0,
                        "message": f"{table_name} leaf pipeline completed.",
                    })

            leaf_answer, rows_by_id, errors = _ui_rows_from_leaf_outputs(leaf_outputs)

            evidence_seconds = time.monotonic() - selected_started
            finalization_started = time.monotonic()
            try:
                with _EXPLANATION_PIPELINE_LOCK:
                    probability_metadata: Dict[str, Any] = {}
                    generated_csv_files = _generate_ui_csv_files(
                        sql_query=sql_query,
                        plan=req.plan,
                        leaf_outputs=leaf_outputs,
                        probability_metadata=probability_metadata,
                        keep_rownum=True if req.semantic_matching else None,
                    )
                    yield encode_event("csv_done", {
                        "files": generated_csv_files,
                        "csv_page_url": "/ui/csv",
                        "message": "CSV files generated from leaf outputs.",
                    })

                    explanation = _run_ui_ap_explanation_for_csv_files(
                        sql_query=sql_query,
                        csv_files=generated_csv_files,
                        dataset=dataset,
                        probability_metadata=probability_metadata,
                        semantic_matching=req.semantic_matching,
                        matching_event=on_matching_event,
                    )
                    generated_csv_files = explanation["generated_csv_files"]
                    matching_trace = explanation.get("semantic_matching")
                    explanations.append(explanation)
                    answer = _answer_from_ap_explanation(explanation)
                    answer = _annotate_final_answer(
                        answer, leaf_outputs, rows_by_id, explanation.get("semantic_matching"))
                    yield encode_event("ap_explanation_done", {
                        "explanation": explanation,
                        "answer": answer,
                        "message": "AP explanation service completed.",
                    })
                    yield encode_event("answer_done", {
                        "answer": answer,
                        "message": "Answer received from AP explanation service.",
                    })
            except Exception as e:
                errors.append(f"ap-explanation: {e}")
                _log_event({
                    "type": "ui_ap_explanation_error",
                    "sql_query": sql_query,
                    "error": str(e),
                })
                yield encode_event("error", {
                    "message": f"AP explanation failed: {e}",
                    "errors": errors,
                })

            result = {
                "comparison": _ui_result_comparison(answer, sql_reference, errors),
                "execution_metrics": {
                    "total_seconds": time.monotonic() - selected_started,
                    "evidence_seconds": evidence_seconds,
                    "finalization_seconds": time.monotonic() - finalization_started,
                    "ap_seconds": (explanations[-1].get("execution_metrics", {}).get("ap_seconds") if explanations else None),
                    "matching_seconds": (explanations[-1].get("execution_metrics", {}).get("matching_seconds", 0) if explanations else None),
                    "table_count": len(leaf_outputs),
                    "materialized_rows": sum(len(leaf.get("parsed_output") or []) for leaf in leaf_outputs),
                    "engine": "AP",
                },
                "source": "gateway",
                "dataset": dataset,
                "sql": sql_query,
                "plan": req.plan,
                "answer": answer,
                "final_answer_annotations": [
                    annotation
                    for item in answer
                    for annotation in (
                        (item.get("provenance_annotations") or [])
                        + (item.get("probability_annotations") or [])
                        + (item.get("confidence_annotations") or [])
                    )
                ],
                "rows_by_id": rows_by_id,
                "leaf_answer": leaf_answer,
                "leaf_outputs": leaf_outputs,
                "annotations": _collect_leaf_annotations(leaf_outputs),
                "pipeline_choices": pipeline_choices,
                "errors": errors,
                "explanations": explanations,
                "semantic_matching": matching_trace,
                "generated_csv_files": generated_csv_files,
                "csv_page_url": "/ui/csv",
                "csv_ready": bool(generated_csv_files),
            }

            _log_event({
                "type": "ui_run",
                "dataset": dataset,
                "sql_query": sql_query,
                "pipeline_choices": pipeline_choices,
                "answer_rows": len(answer),
                "explanations": len(explanations),
                "errors": errors,
            })
            yield encode_event("complete", {
                "result": result,
                "message": "Pipeline execution complete.",
            })
        except GenerationLimitError as e:
            # A bounded generation failure is an expected outcome, not a server crash.
            yield encode_event("fatal_error", {
                "message": str(e),
                "error_type": "generation_limit",
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            yield encode_event("fatal_error", {
                "message": f"UI run failed: {e}",
            })

    def stream_live_events():
        # Model calls block; a worker lets their callbacks reach the browser
        # immediately instead of waiting for the leaf's answer.
        def produce():
            try:
                for event in event_stream():
                    outgoing_events.put(event)
            finally:
                outgoing_events.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while True:
            event = outgoing_events.get()
            if event is None:
                break
            yield event

    return StreamingResponse(
        stream_live_events(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

# API for listing available models
@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    return {"object": "list", "data": EXPOSED_MODELS}

# API for calling a model to get a chat completion
@app.post("/v1/chat/completions")
def chat_completions(
    req: ChatCompletionRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    
    request_id = str(uuid.uuid4())[:8]
    global _LAST_EXPLAIN_DEBUG
    question = _extract_user_question(req.messages)
    if not question:
        raise HTTPException(status_code=400, detail="Empty user question")

    # Routing: UI model -> Ollama model
    ui_model = _canonical_model_id(req.model)
    ollama_model = MODEL_ROUTING.get(ui_model)
    if not ollama_model:
        raise HTTPException(status_code=400, detail=f"Unknown model id: {req.model}")

    # if not specified, default to 0.0 (deterministic)
    temperature = 0.0 if req.temperature is None else float(req.temperature)
    dataset = _dataset_config(req.dataset).name

    resolution = _resolve_input_query(question, dataset, req.input_type)
    _log_event({"type": "query_resolution", "request_id": request_id,
                "dataset": dataset, "question": question, **resolution})
    question = resolution["sql"]

    if ui_model == SQL_TABLE_PIPELINE_ID:
        try:
            plan = build_query_plan(question)
            if plan is None:
                raise RuntimeError("build_query_plan returned None")
            table_names = {
                str(task.table_name)
                for task in plan.leaf_tasks
                if str(task.table_name).strip()
            }
            with _EXPLANATION_PIPELINE_LOCK:
                csv_files = _copy_dataset_csv_files(dataset, table_names=table_names)
                pipeline_result = _run_ui_ap_explanation_for_csv_files(
                    sql_query=question,
                    csv_files=csv_files,
                    dataset=dataset,
                )
            created = _now()
            return {
                "id": f"chatcmpl-{created}",
                "object": "chat.completion",
                "query_resolution": resolution,
                "created": created,
                "model": ui_model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": pipeline_result["response_text"],
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"SQL table pipeline failed: {exc}")

    if ui_model == PLANNER_ONLY_MODEL_ID:

        try:
            planner_result = _run_planner_first(
                sql_query=question,
                ollama_model=ollama_model,
                model_provider=PLANNER_LLM_PROVIDER,
                temperature=temperature,
                dataset=dataset,
                pipeline_id=PLANNER_ONLY_MODEL_ID,
            )

            out_text = json.dumps(planner_result, ensure_ascii=False, indent=2)
            response_text = _render_chat_response(out_text, planner_result)

            _log_event({
                "type": "planner_first_request",
                "dataset": dataset,
                "ui_model": ui_model,
                "requested_model": req.model,
                "request_id": request_id,
                "ollama_model": ollama_model,
                "model_provider": PLANNER_LLM_PROVIDER,
                "temperature": temperature,
                "stream": req.stream,
                "sql_query": question,
                "messages_count": len(req.messages),
                "raw_messages": [m.model_dump() for m in req.messages],
                "has_auth": bool(authorization),
                "response_format": GATEWAY_RESPONSE_FORMAT,
                "planner_result": planner_result,
            })

            _set_last_debug(
                question=question,
                raw_messages=[m.model_dump() for m in req.messages],
                ui_model=ui_model,
                ollama_model=ollama_model,
                model_provider=PLANNER_LLM_PROVIDER,
                temperature=temperature,
                context_tables=[],
                context_preview={},
                context_data={},
                prompt_full="PLANNER ONLY MODE",
                output_text=out_text,
                response_text=response_text,
                planner_result=planner_result,
            )

            _LAST_EXPLAIN_DEBUG = {}

            created = _now()
            return {
                "id": f"chatcmpl-{created}",
                "object": "chat.completion",
                "query_resolution": resolution,
                "created": created,
                "model": ui_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": response_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"planner only failed: {e}")
        
    if ui_model == PLANNER_ONLY_EXPLANATION_MODEL_ID:
        
        try:
            with _EXPLANATION_PIPELINE_LOCK:
                planner_result = _run_planner_first(
                    sql_query=question,
                    ollama_model=ollama_model,
                    model_provider=PLANNER_LLM_PROVIDER,
                    temperature=temperature,
                    dataset=dataset,
                    pipeline_id=PLANNER_ONLY_EXPLANATION_MODEL_ID,
                )

                explanation_client = ExplanationClient(
                    base_url=EXPLANATION_URL,
                    post_endpoint=EXPLANATION_ENDPOINT,
                    timeout=EXPLANATION_REQUEST_TIMEOUT,
                    event_logger=_log_event,
                )

                pipeline_result = run_planner_first_explanation_pipeline(
                    sql_query=question,
                    planner_result=planner_result,
                    bucket_dir=EXPLANATION_BUCKET_DIR,
                    explanation_client=explanation_client,
                    delimiter=EXPLANATION_CSV_DELIMITER,
                    keep_rownum=EXPLANATION_KEEP_ROWNUM,
                    service_sql_query=_service_sql_for_dataset(question, dataset),
                )

                response_text = pipeline_result["response_text"]

                _log_event({
                    "type": "planner_first_explanation_request",
                    "dataset": dataset,
                    "ui_model": ui_model,
                    "requested_model": req.model,
                    "request_id": request_id,
                    "ollama_model": ollama_model,
                    "model_provider": PLANNER_LLM_PROVIDER,
                    "temperature": temperature,
                    "sql_query": question,
                    "generated_csv_files": pipeline_result["generated_csv_files"],
                    "explanation_output": pipeline_result["explanation_output"],
                    "planner_result": planner_result,
                })

                created = _now()

                return {
                    "id": f"chatcmpl-{created}",
                    "object": "chat.completion",
                    "query_resolution": resolution,
                    "created": created,
                    "model": ui_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": response_text,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                }

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"planner only explanation pipeline failed: {e}",
            )

    if ui_model == ITERATIVE_PIPELINE_MODEL_ID:
        try:
            plan = build_query_plan(question)
            if plan is None:
                raise RuntimeError("build_query_plan returned None")
            planner_result = _run_ui_iterative_join_pipeline(
                sql_query=question,
                plan=plan.to_dict(),
                temperature=temperature,
                dataset=dataset,
            )

            with _EXPLANATION_PIPELINE_LOCK:
                explanation_client = ExplanationClient(
                    base_url=EXPLANATION_URL,
                    post_endpoint=EXPLANATION_ENDPOINT,
                    timeout=EXPLANATION_REQUEST_TIMEOUT,
                    event_logger=_log_event,
                )
                pipeline_result = run_planner_first_explanation_pipeline(
                    sql_query=question,
                    planner_result=planner_result,
                    bucket_dir=EXPLANATION_BUCKET_DIR,
                    explanation_client=explanation_client,
                    delimiter=EXPLANATION_CSV_DELIMITER,
                    keep_rownum=EXPLANATION_KEEP_ROWNUM,
                    service_sql_query=_service_sql_for_dataset(question, dataset),
                )

            response_text = pipeline_result["response_text"]
            _log_event({
                "type": "iterative_join_explanation_request",
                "dataset": dataset,
                "ui_model": ui_model,
                "requested_model": req.model,
                "request_id": request_id,
                "ollama_model": ollama_model,
                "model_provider": PLANNER_LLM_PROVIDER,
                "temperature": temperature,
                "sql_query": question,
                "generated_csv_files": pipeline_result["generated_csv_files"],
                "explanation_output": pipeline_result["explanation_output"],
                "planner_result": planner_result,
            })

            created = _now()
            return {
                "id": f"chatcmpl-{created}",
                "object": "chat.completion",
                "query_resolution": resolution,
                "created": created,
                "model": ui_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response_text,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"iterative join-aware pipeline failed: {e}",
            )

    if ui_model == LLM_INTERNAL_PIPELINE_ID:
        answer, out_text, confidence, prompt = _run_llm_internal_query(
            question,
            dataset,
            temperature,
        )
        confidence["scope"] = {"type": "query"}
        annotations = [confidence]
        response_text = _render_chat_response(out_text, answer)
        _log_event({
            "type": "internal_knowledge_request",
            "dataset": dataset,
            "ui_model": req.model,
            "request_id": request_id,
            "requested_model": confidence.get("model"),
            "model_provider": confidence.get("model_provider"),
            "temperature": temperature,
            "stream": req.stream,
            "question": question,
            "output": out_text,
            "response_chars": len(out_text),
            "annotations": annotations,
            "messages_count": len(req.messages),
            "raw_messages": [m.model_dump() for m in req.messages],
            "has_auth": bool(authorization),
            "response_format": GATEWAY_RESPONSE_FORMAT,
        })
        return {
            "id": f"chatcmpl-{_now()}",
            "object": "chat.completion",
            "query_resolution": resolution,
            "created": _now(),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": response_text},
                    "finish_reason": "stop",
                }
            ],
            "annotations": annotations,
            "prompt": prompt,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


    #schema_info = _get_relevant_schema_info(question)
    annotations: List[Dict[str, Any]] = []
    ctx = _retrieve_context_data(
        question,
        dataset=dataset,
        annotation_sink=annotations,
        annotation_pipeline="rag",
    )

    base_prompt = PROMPT_TEMPLATE.format(
        question=question,
        #schema_info=json.dumps(schema_info, ensure_ascii=False, indent=2),
        context_data=json.dumps(_context_to_prompt_text(ctx), ensure_ascii=False),
    )

    _log_event({
        "type": "request",
        "dataset": dataset,
        "ui_model": req.model,
        "request_id": request_id,
        "ollama_model": ollama_model,
        "temperature": temperature,
        "stream": req.stream,
        "question": question,
        "prompt": base_prompt,
        "context_tables": list(ctx.keys()),
        "context_data": ctx,
        "annotations": annotations,
        "messages_count": len(req.messages),
        "raw_messages": [m.model_dump() for m in req.messages],
        "has_auth": bool(authorization),
        "prompt_chars": len(base_prompt),
    })

    # Call + retry JSON validity
    out_text = _call_model_with_retry(ollama_model, base_prompt, temperature, max_tries=2)
    _log_event({
        "type": "response",
        "ui_model": req.model,
        "ollama_model": ollama_model,
        "request_id": request_id,
        "output": out_text,
        "response_format": GATEWAY_RESPONSE_FORMAT,
        "response_chars": len(out_text),
    })
    response_text = _render_chat_response(out_text)

    _set_last_debug(
        question=question,
        raw_messages=[m.model_dump() for m in req.messages],
        ui_model=req.model,
        ollama_model=ollama_model,
        temperature=temperature,
        context_tables=list(ctx.keys()),
        context_preview={k: list(v.keys())[:5] for k, v in ctx.items()},
        context_data=ctx,
        #schema_info=schema_info,
        prompt_full=base_prompt,
        output_text=out_text,
        response_text=response_text,
    )

    _LAST_EXPLAIN_DEBUG = {}
    created = _now()
    return {
        "id": f"chatcmpl-{created}",
        "object": "chat.completion",
        "query_resolution": resolution,
        "created": created,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }
        ],
        "annotations": annotations,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }

@app.post("/v1/provenance/explain")
def explain_provenance(
    req: ProvenanceExplainRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    try:
        dataset = _dataset_config(req.dataset).name
        _load_csvs_once(dataset)

        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Empty question")

        try:
            answer_items = _parse_answer_json(req.answer_json)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid answer_json: {e}")

        collected = _collect_provenance_rows(answer_items, dataset=dataset)
        rows_by_id = collected["rows_by_id"]
        missing_ids = collected["missing_ids"]

        validation_errors = _validate_provenance_structure(answer_items, rows_by_id)

        model_name = req.model or EXPLAIN_MODEL
        temperature = 0.0 if req.temperature is None else float(req.temperature)

        explanation_text: Optional[str] = None

        if not missing_ids:
            try:
                explanation_text = _explain_provenance_with_model(
                    question=req.question,
                    answer_items=answer_items,
                    rows_by_id=rows_by_id,
                    temperature=temperature,
                    explainer_model=model_name,
                    dataset=dataset,
                )
            except Exception as e:
                validation_errors.append(f"Explanation generation failed: {e}")
        else:
            validation_errors.append(
                "Some provenance ids could not be resolved to original rows; explanation skipped."
            )

        formulae = [
            {
                "result": item["result"],
                "formula": _provenance_to_formula(item["provenance"])
            }
            for item in answer_items
        ]

        _log_event({
            "type": "provenance_explain",
            "dataset": dataset,
            "has_auth": bool(authorization),
            "model": model_name,
            "temperature": temperature,
            "question": req.question,
            "answer_items": len(answer_items),
            "rows_resolved": len(rows_by_id),
            "missing_ids": missing_ids,
            "validation_errors": validation_errors,
        })
        _set_last_explain_debug(
            question=req.question,
            answer=answer_items,
            formulae=formulae,
            rows_by_id=rows_by_id,
            missing_ids=missing_ids,
            validation_errors=validation_errors,
            explanation_text=explanation_text,
            model=model_name,
            temperature=temperature,
            dataset=dataset,
        )

        return {
            "dataset": dataset,
            "question": req.question,
            "answer": answer_items,
            "formulae": formulae,
            "rows_by_id": rows_by_id,
            "missing_ids": missing_ids,
            "validation_errors": validation_errors,
            "explanation_text": explanation_text,
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
        
@app.get("/debug/ui", response_class=HTMLResponse)
def debug_ui() -> str:
    chat_data = _LAST_DEBUG or {}
    explain_data = _LAST_EXPLAIN_DEBUG or {}

    # chat section
    question_raw = chat_data.get("question", "")
    output_text_raw = chat_data.get("output_text", "")

    question = html.escape(question_raw)
    raw_messages = html.escape(json.dumps(chat_data.get("raw_messages", []), indent=2, ensure_ascii=False))
    context_tables = html.escape(json.dumps(chat_data.get("context_tables", []), indent=2, ensure_ascii=False))
    context_preview = html.escape(json.dumps(chat_data.get("context_preview", {}), indent=2, ensure_ascii=False))
    context_data = html.escape(json.dumps(chat_data.get("context_data", {}), indent=2, ensure_ascii=False))
    prompt_full = html.escape(chat_data.get("prompt_full", ""))
    output_text = html.escape(output_text_raw)

    model_routing = html.escape(json.dumps({
        "ui_model": chat_data.get("ui_model", ""),
        "ollama_model": chat_data.get("ollama_model", "")
    }, indent=2, ensure_ascii=False))

    # explain section
    explain_question = html.escape(explain_data.get("question", ""))
    explain_answer = html.escape(json.dumps(explain_data.get("answer", []), indent=2, ensure_ascii=False))
    explain_rows_by_id = html.escape(json.dumps(explain_data.get("rows_by_id", {}), indent=2, ensure_ascii=False))
    explain_missing_ids = html.escape(json.dumps(explain_data.get("missing_ids", []), indent=2, ensure_ascii=False))
    explain_validation_errors = html.escape(json.dumps(explain_data.get("validation_errors", []), indent=2, ensure_ascii=False))
    explain_text_raw = explain_data.get("explanation_text", "") or ""
    explain_text = html.escape(explain_text_raw)

    explain_metadata = html.escape(json.dumps({
        "model": explain_data.get("model", ""),
        "temperature": explain_data.get("temperature", ""),
    }, indent=2, ensure_ascii=False))

    # values for JS: use json.dumps so strings are valid JavaScript string literals
    explain_question_raw = explain_data.get("question", "")

    js_question = json.dumps(question_raw, ensure_ascii=False)
    js_answer = json.dumps(output_text_raw, ensure_ascii=False)
    js_explain_question = json.dumps(explain_question_raw, ensure_ascii=False)
    js_has_explain = "true" if bool(explain_text_raw.strip()) else "false"
    return f"""
    <html>
    <head>
        <meta charset="utf-8"/>
        <title>Gateway Debug</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 20px;
                background: #f7f7f9;
                color: #222;
            }}
            .card {{
                background: white;
                border-radius: 10px;
                padding: 16px;
                margin-bottom: 16px;
                box-shadow: 0 1px 4px rgba(0,0,0,0.08);
            }}
            pre {{
                white-space: pre-wrap;
                word-break: break-word;
                background: #f1f3f5;
                padding: 12px;
                border-radius: 8px;
                overflow-x: auto;
            }}
            button {{
                padding: 8px 14px;
                border: none;
                border-radius: 6px;
                background: #3b82f6;
                color: white;
                cursor: pointer;
                margin-bottom: 16px;
            }}
            button:hover {{
                background: #2563eb;
            }}
            h2 {{
                margin-top: 32px;
            }}
            .muted {{
                color: #666;
                font-style: italic;
            }}
        </style>
        <script>
        async function runExplain() {{
            try {{
                const question = {js_question};
                const answer = {js_answer};
                const explainQuestion = {js_explain_question};
                const hasExplain = {js_has_explain};

                const needsExplain =
                    !!question &&
                    !!answer &&
                    (!hasExplain || explainQuestion !== question);

                if (!needsExplain) {{
                    return;
                }}

                console.log("Calling /v1/provenance/explain ...");

                const resp = await fetch("/v1/provenance/explain", {{
                    method: "POST",
                    headers: {{
                        "Content-Type": "application/json"
                    }},
                    body: JSON.stringify({{
                        question: question,
                        answer_json: answer
                    }})
                }});

                if (!resp.ok) {{
                    const txt = await resp.text();
                    console.error("Explain call failed:", resp.status, txt);
                    return;
                }}

                location.reload();
            }} catch (e) {{
                console.error("Explain call failed", e);
            }}
        }}

        window.addEventListener("load", () => {{
            runExplain();
        }});
        </script>
    </head>
    <body>
        <h1>Gateway Debug</h1>

        <button onclick="location.reload()">Refresh</button>

        <h2>Chat Completion Debug</h2>

        <div class="card">
            <h3>Question</h3>
            <pre>{question}</pre>
        </div>

        <div class="card">
            <h3>Model Routing</h3>
            <pre>{model_routing}</pre>
        </div>

        <div class="card">
            <h3>Raw Messages</h3>
            <pre>{raw_messages}</pre>
        </div>

        <div class="card">
            <h3>Context Tables</h3>
            <pre>{context_tables}</pre>
        </div>

        <div class="card">
            <h3>Context Preview</h3>
            <pre>{context_preview}</pre>
        </div>

        <div class="card">
            <h3>Retrieved Context</h3>
            <pre>{context_data}</pre>
        </div>

        <div class="card">
            <h3>Extended Prompt</h3>
            <pre>{prompt_full}</pre>
        </div>

        <div class="card">
            <h3>Model Output</h3>
            <pre>{output_text}</pre>
        </div>

        <h2>Provenance Explain Debug</h2>
        <div class="card">
            <h3>Model Explanation</h3>
            <pre>{explain_metadata}</pre>
        </div>
        <div class="card">
            <h3>Explain Question</h3>
            <pre>{explain_question}</pre>
        </div>

        <div class="card">
            <h3>Explain Answer</h3>
            <pre>{explain_answer}</pre>
        </div>


        <div class="card">
            <h3>Resolved Rows</h3>
            <pre>{explain_rows_by_id}</pre>
        </div>

        <div class="card">
            <h3>Missing IDs</h3>
            <pre>{explain_missing_ids}</pre>
        </div>

        <div class="card">
            <h3>Validation Errors</h3>
            <pre>{explain_validation_errors}</pre>
        </div>

        <div class="card">
            <h3>Explanation Text</h3>
            <pre id="explain-empty">{explain_text}</pre>
            {"<div class='muted'>Generating explanation...</div>" if output_text_raw.strip() and not explain_text_raw.strip() else ""}
        </div>
    </body>
    </html>
    """
