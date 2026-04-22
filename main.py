import os
import warnings
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
warnings.filterwarnings("ignore")

import winsound
from src.evaluator import evaluate_chunks, intra_chunk_similarity
from src.loader import load_documents
from src.utils import filter_chunks
from src.enrichment import clean_chunk_text
from src.embeddings.embedder import get_embedder
from src.vectordb.chroma_store import create_vector_store
from src.retrieval.retriever import search
from src.retrieval.reranker import rerank
from src.retrieval.query_expansion import expand_query
from src.retrieval.context_filter import compress_context
from src.retrieval.hybrid import build_bm25_index, bm25_search
from src.generation.generator import generate_answer
from src.generation.validator import validate_answer
from src.generation.multi_agent import generate_multi_agent_answer
from src.agents.news_agents import summary_agent, insight_agent, trend_agent, contrarian_agent
from src.agents.news_combiner import combine_news

TEST_MODE = "token"

# --------- PICK CHUNKER ---------
if TEST_MODE == "recursive":
    from src.chunkers.recursive import recursive_chunk as chunk_fn, preview_chunks
elif TEST_MODE == "character":
    from src.chunkers.character import character_chunk as chunk_fn, preview_chunks
elif TEST_MODE == "token":
    from src.chunkers.token import token_chunk as chunk_fn, preview_chunks
elif TEST_MODE == "semantic":
    from src.chunkers.semantic import semantic_chunk as chunk_fn, preview_chunks
else:
    raise ValueError("Invalid TEST_MODE")




# --------- LOAD DATA ---------
docs = load_documents("data/news.csv")





# --------- CHUNK + CLEAN ---------
all_chunks = []
raw_chunk_count = 0

for doc in docs:
    text = doc.page_content.strip()
    if not text:
        continue

    if TEST_MODE == "semantic":
        text = text[:950]

    chunks = chunk_fn(text)
    raw_chunk_count += len(chunks)

    for i, chunk in enumerate(chunks):
        cleaned_text = clean_chunk_text(chunk.page_content.strip())
        if not cleaned_text:
            continue

        chunk.page_content = cleaned_text
        chunk.metadata = {
            "doc_id": doc.metadata.get("doc_id"),
            "chunk_id": i,
            "global_chunk_id": f"{doc.metadata.get('doc_id')}_{i}",
            "title": doc.metadata.get("title", ""),
            "source": doc.metadata.get("source", "").lower().strip(),
            "url": doc.metadata.get("url", ""),
            "timestamp": doc.metadata.get("timestamp", ""),
            "category": doc.metadata.get("category", ""),
            "language": doc.metadata.get("language", ""),
            "type": doc.metadata.get("type", "news"),
        }

        all_chunks.append(chunk)





# --------- FILTER ---------
all_chunks = filter_chunks(all_chunks)

print("\n===== DEBUG =====")
print("Docs loaded:", len(docs))
print("Raw chunks:", raw_chunk_count)
print("Final chunks:", len(all_chunks))

if not all_chunks:
    raise ValueError("No chunks left after filtering.")





# --------- BUILD BM25 INDEX ---------
print("\n===== BUILDING BM25 INDEX =====")
bm25 = build_bm25_index(all_chunks)
print("✅ BM25 index built")





# --------- EMBED + STORE ---------
print("\n===== EMBEDDING + CHROMADB =====")
embedder = get_embedder()
create_vector_store(all_chunks, embedder)
print(" Stored in ChromaDB")





# --------- QUERY ---------
query = "What are the applications of AI in radiology?"

# STEP 1: QUERY EXPANSION
expanded_queries = expand_query(query)

# STEP 2: MULTI-QUERY RETRIEVAL (HYBRID)
all_results = []
for q in expanded_queries:
    # Vector search
    vec_results = search(q, k=3)
    # BM25 keyword search
    bm25_results = bm25_search(q, all_chunks, bm25, k=3)
    all_results.extend(vec_results + bm25_results)

# STEP 3: REMOVE DUPLICATES (IMPORTANT)
unique_results = {}
for doc in all_results:
    key = doc.metadata.get("doc_id")  # Use doc_id instead of global_chunk_id
    if key not in unique_results:
        unique_results[key] = doc

unique_results = list(unique_results.values())

print(f"\nAfter dedup: {len(unique_results)} results")

# STEP 4: RERANK
final_results = rerank(query, unique_results, top_k=3)

# STEP 5: MULTI-AGENT GENERATION
final_answer = generate_multi_agent_answer(query, final_results)

print(final_answer)

# sound
winsound.MessageBeep()