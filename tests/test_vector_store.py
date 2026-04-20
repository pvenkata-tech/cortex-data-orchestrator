"""
Tests for vector_store/embeddings.py

Uses a temp ChromaDB directory so the production store is never touched.

Verifies:
  - Documents are indexed from the Silver service notes Parquet
  - Collection count reflects inserted documents
  - Semantic search returns relevant results
  - Metadata filters (machine_id) narrow results correctly
  - Empty store returns empty list (no crash)
  - Idempotent rebuild (re-indexing clears and re-adds without duplication)
"""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


class TestBuildVectorStore:
    @pytest.fixture(autouse=True)
    def patch_paths(self, tmp_vector_store, tmp_path, silver_service_notes_df, monkeypatch):
        # Write Silver service notes Parquet
        sn_dir = tmp_path / "silver" / "service_notes_parsed"
        sn_dir.mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pandas(silver_service_notes_df, preserve_index=False),
            str(sn_dir / "part-00000.parquet"),
        )

        import config.settings as s
        monkeypatch.setattr(s, "SILVER_SERVICE_NOTES", sn_dir)
        monkeypatch.setattr(s, "VECTOR_STORE_PATH", tmp_vector_store)

        import importlib
        import vector_store.embeddings as vs
        importlib.reload(vs)
        self.vs = vs
        self.vs_path = tmp_vector_store

    def test_returns_document_count(self):
        count = self.vs.build_vector_store()
        assert count == 1

    def test_collection_contains_docs(self):
        self.vs.build_vector_store()
        stats = self.vs.get_collection_stats()
        assert stats["document_count"] == 1

    def test_doc_id_matches_sn_id(self):
        self.vs.build_vector_store()
        client = self.vs._get_client()
        col = self.vs._get_collection(client)
        result = col.get()
        assert "SN-TEST-0001" in result["ids"]

    def test_idempotent_rebuild(self):
        """Running build twice should not double-index — count stays at 1."""
        self.vs.build_vector_store()
        self.vs.build_vector_store()
        stats = self.vs.get_collection_stats()
        assert stats["document_count"] == 1

    def test_missing_parquet_returns_zero(self, tmp_path, monkeypatch):
        empty_dir = tmp_path / "empty_silver"
        empty_dir.mkdir()
        import config.settings as s
        monkeypatch.setattr(s, "SILVER_SERVICE_NOTES", empty_dir)
        import importlib
        import vector_store.embeddings as vs
        importlib.reload(vs)
        result = vs.build_vector_store()
        assert result == 0


class TestSearchDocuments:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_vector_store, tmp_path, silver_service_notes_df, monkeypatch):
        sn_dir = tmp_path / "silver" / "service_notes_parsed"
        sn_dir.mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pandas(silver_service_notes_df, preserve_index=False),
            str(sn_dir / "part-00000.parquet"),
        )

        import config.settings as s
        monkeypatch.setattr(s, "SILVER_SERVICE_NOTES", sn_dir)
        monkeypatch.setattr(s, "VECTOR_STORE_PATH", tmp_vector_store)

        import importlib
        import vector_store.embeddings as vs
        importlib.reload(vs)
        vs.build_vector_store()
        self.vs = vs

    def test_search_returns_list(self):
        results = self.vs.search_documents("motor overheating")
        assert isinstance(results, list)

    def test_search_returns_correct_count(self):
        results = self.vs.search_documents("overheating", n_results=1)
        assert len(results) == 1

    def test_result_has_required_keys(self):
        results = self.vs.search_documents("cooling fan", n_results=1)
        assert len(results) == 1
        r = results[0]
        assert "sn_id" in r
        assert "text" in r
        assert "metadata" in r
        assert "distance" in r

    def test_relevant_query_returns_correct_note(self):
        """'overheating cooling fan' should surface SN-TEST-0001."""
        results = self.vs.search_documents("overheating cooling fan replacement", n_results=1)
        assert results[0]["sn_id"] == "SN-TEST-0001"

    def test_metadata_contains_machine_id(self):
        results = self.vs.search_documents("motor", n_results=1)
        assert "machine_id" in results[0]["metadata"]
        assert results[0]["metadata"]["machine_id"] == "MDU-A01"

    def test_distance_is_float_between_0_and_2(self):
        results = self.vs.search_documents("cooling system", n_results=1)
        d = results[0]["distance"]
        assert isinstance(d, float)
        assert 0.0 <= d <= 2.0

    def test_machine_filter_applied(self):
        """Filtering by a non-existent machine should return nothing."""
        results = self.vs.search_documents("overheating", n_results=1, where={"machine_id": "GHOST-99"})
        assert results == []

    def test_empty_store_returns_empty_list(self, tmp_path, monkeypatch):
        empty_vs = tmp_path / "empty_vs"
        empty_vs.mkdir()
        import config.settings as s
        monkeypatch.setattr(s, "VECTOR_STORE_PATH", empty_vs)
        import importlib
        import vector_store.embeddings as vs
        importlib.reload(vs)
        results = vs.search_documents("anything")
        assert results == []

    def test_get_collection_stats_returns_dict(self):
        stats = self.vs.get_collection_stats()
        assert "collection" in stats
        assert "document_count" in stats
        assert stats["document_count"] >= 1
