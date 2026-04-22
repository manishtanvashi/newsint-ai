import os
import warnings

# Suppress HF Hub warning
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)

# Lazy-load reranker - only load when needed
reranker = None


def _get_reranker():
    """Lazy-load the reranker model only when needed"""
    global reranker
    if reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception as e:
            print(f"Warning: Could not load reranker. Error: {e}")
            reranker = None
    return reranker


def rerank(query, docs, top_k=3):
    if not docs:
        return docs[:top_k]

    # Lazy-load reranker
    model = _get_reranker()
    
    if model is None:
        # If reranker failed to load, return docs as-is
        return docs[:top_k]

    try:
        pairs = [(query, doc.page_content) for doc in docs]
        scores = model.predict(pairs)
        scored_docs = list(zip(docs, scores))
        # sort by score (descending)
        ranked = sorted(scored_docs, key=lambda x: x[1], reverse=True)
        # return top_k docs only
        return [doc for doc, _ in ranked[:top_k]]
    except Exception as e:
        print(f"Warning: Reranking failed. Error: {e}")
        # Fallback: return docs as-is
        return docs[:top_k]