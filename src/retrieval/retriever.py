from src.embeddings.embedder import get_embedder
from src.vectordb.chroma_store import load_vector_store


def search(query, k=3, filter_dict=None):
    embedder = get_embedder()
    vectordb = load_vector_store(embedder)
    
    results = vectordb.similarity_search(query, k=k, filter=filter_dict)
    
    # Remove duplicate documents by doc_id
    seen = set()
    unique_results = []
    for doc in results:
        doc_id = doc.metadata.get("doc_id")
        if doc_id not in seen:
            unique_results.append(doc)
            seen.add(doc_id)
    
    return unique_results