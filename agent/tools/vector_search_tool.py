"""
Vector Search Tool — Semantic search over indexed maintenance documents.

The agent calls this tool to find relevant service notes by meaning rather
than by keyword.  For example, querying "overheating motor" will surface notes
about cooling failures even if the exact phrase "overheating" is not present.

This mirrors the Databricks Vector Search capability described in the project
brief: documents (PDF service notes) are embedded and stored; the agent
retrieves them by cosine similarity at query time.
"""

from langchain_core.tools import tool

from vector_store.embeddings import search_documents


@tool
def search_maintenance_docs(
    query: str,
    machine_id: str = "",
    n_results: int = 3,
) -> str:
    """
    Perform semantic (vector) search over indexed PDF maintenance service notes.

    Use this tool when the user asks about past maintenance events, known failure
    modes, overheating, vibration, coolant issues, or other maintenance history
    that is documented in unstructured service reports.

    Args:
        query:      Natural language search query, e.g. "overheating motor cooling fan".
        machine_id: Optional machine ID filter, e.g. "MDU-A01".  Leave empty to search all.
        n_results:  Number of most relevant documents to return (default 3).

    Returns:
        Formatted text of the most relevant service note excerpts.
    """
    try:
        where = {"machine_id": machine_id} if machine_id else None
        results = search_documents(query=query, n_results=n_results, where=where)

        if not results:
            return (
                "No matching maintenance documents found. "
                "Ensure the vector store has been built (run the pipeline first)."
            )

        lines = [f"Vector search results for: '{query}'  (top {len(results)} matches)\n"]
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            lines.append(
                f"--- Result {i} | Similarity distance: {r['distance']:.4f} ---"
            )
            lines.append(
                f"Service Note: {meta.get('sn_id', 'N/A')}  |  "
                f"Date: {meta.get('date', 'N/A')}  |  "
                f"Machine: {meta.get('machine_id', 'N/A')}  |  "
                f"Line: {meta.get('line', 'N/A')}  |  "
                f"Risk: {meta.get('risk_level', 'N/A')}"
            )
            lines.append(r["text"])
            lines.append("")

        return "\n".join(lines)

    except Exception as e:
        return f"Vector search error: {type(e).__name__}: {e}"
