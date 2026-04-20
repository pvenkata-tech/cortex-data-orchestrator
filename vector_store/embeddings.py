"""
Vector Store — ChromaDB-backed semantic search over maintenance documents.

Service notes parsed by the Silver pipeline are chunked and embedded using
ChromaDB's default sentence-transformer model (all-MiniLM-L6-v2).  The agent's
vector search tool queries this store to find relevant maintenance history when
performing root cause analysis.

In a production Databricks environment this would be replaced by
Databricks Vector Search (managed embedding + retrieval), but the interface
contract here is identical: index documents, query by natural language.
"""

import json
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.config import Settings
from rich.console import Console

from config.settings import (
    SILVER_SERVICE_NOTES,
    VECTOR_STORE_PATH,
    ensure_directories,
)

console = Console()

COLLECTION_NAME = "manufacturing_service_notes"


def _get_client() -> chromadb.PersistentClient:
    ensure_directories()
    return chromadb.PersistentClient(
        path=str(VECTOR_STORE_PATH),
        settings=Settings(anonymized_telemetry=False),
    )


def _get_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_store() -> int:
    """
    Index all Silver service notes into ChromaDB.
    Returns the number of documents indexed.
    """
    parquet_path = SILVER_SERVICE_NOTES / "part-00000.parquet"
    if not parquet_path.exists():
        console.print(
            "[yellow]  Silver service notes table not found — "
            "run the Silver pipeline first (or with --skip-llm to generate a stub).[/]"
        )
        return 0

    df = pd.read_parquet(str(parquet_path))
    if df.empty:
        console.print("[yellow]  Service notes table is empty — nothing to index.[/]")
        return 0

    client = _get_client()
    col = _get_collection(client)

    # Clear existing entries before re-indexing (idempotent rebuild)
    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])

    documents = []
    metadatas = []
    ids = []

    for _, row in df.iterrows():
        # Compose a rich text chunk that blends structured and narrative content
        doc_text = (
            f"Service Note: {row.get('sn_id', '')}\n"
            f"Date: {row.get('date', '')}\n"
            f"Machine: {row.get('machine_id', '')} | Line: {row.get('line', '')} | Plant: {row.get('plant', '')}\n"
            f"Title: {row.get('title', '')}\n"
            f"Root Cause: {row.get('root_cause_summary', '')}\n"
            f"Actions Taken: {row.get('actions_taken', '')}\n"
            f"Defect Types: {row.get('defect_types_mentioned', '')}\n"
            f"Risk Level: {row.get('risk_level', '')}\n"
            f"Quality Impact: {row.get('quality_impact', '')}"
        )

        meta = {
            "sn_id": str(row.get("sn_id", "")),
            "date": str(row.get("date", "")),
            "machine_id": str(row.get("machine_id", "")),
            "line": str(row.get("line", "")),
            "risk_level": str(row.get("risk_level", "")),
        }

        documents.append(doc_text)
        metadatas.append(meta)
        ids.append(str(row.get("sn_id", f"doc-{len(ids)}")))

    col.add(documents=documents, metadatas=metadatas, ids=ids)

    console.print(
        f"  [vector_store] Indexed {len(documents)} service notes into ChromaDB -> {VECTOR_STORE_PATH}"
    )
    return len(documents)


def search_documents(
    query: str,
    n_results: int = 3,
    where: dict | None = None,
) -> list[dict]:
    """
    Semantic search over indexed service notes.

    Args:
        query:     Natural language query string.
        n_results: Number of results to return.
        where:     Optional ChromaDB metadata filter, e.g. {"machine_id": "MDU-A01"}.

    Returns:
        List of dicts with keys: sn_id, date, machine_id, line, risk_level, text, distance.
    """
    client = _get_client()
    col = _get_collection(client)

    if col.count() == 0:
        return []

    kwargs: dict = {"query_texts": [query], "n_results": min(n_results, col.count())}
    if where:
        kwargs["where"] = where

    results = col.query(**kwargs)

    output = []
    for i, doc_id in enumerate(results["ids"][0]):
        output.append(
            {
                "sn_id": doc_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": round(results["distances"][0][i], 4),
            }
        )
    return output


def get_collection_stats() -> dict:
    client = _get_client()
    col = _get_collection(client)
    return {"collection": COLLECTION_NAME, "document_count": col.count()}
