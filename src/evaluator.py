from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def evaluate_chunks(chunks):
    total_chunks = len(chunks)

    if total_chunks == 0:
        print("No chunks to evaluate")
        return

    lengths = [len(chunk.page_content) for chunk in chunks]

    print("\n===== EVALUATION =====\n")
    print(f"Total Chunks: {total_chunks}")
    print(f"Average Length: {sum(lengths) / total_chunks:.2f}")
    print(f"Max Length: {max(lengths)}")
    print(f"Min Length: {min(lengths)}")

    empty_chunks = sum(1 for chunk in chunks if not chunk.page_content.strip())
    print(f"Empty Chunks: {empty_chunks}")

    print("\n--- Sample Chunk ---\n")
    print(chunks[0].page_content[:500])


def intra_chunk_similarity(chunks, n=3):
    print("\n===== INTRA-CHUNK SIMILARITY =====\n")

    for i, chunk in enumerate(chunks[:n], 1):
        sentences = [
            s.strip() for s in re.split(r"[.!?]+", chunk.page_content)
            if len(s.strip()) > 20
        ]

        if len(sentences) < 2:
            print(f"Chunk {i}: Skipped")
            continue

        vectors = np.array(embeddings.embed_documents(sentences))
        sim_matrix = cosine_similarity(vectors)

        avg_sim = (sim_matrix.sum() - len(sim_matrix)) / (sim_matrix.size - len(sim_matrix))

        print(f"Chunk {i} Avg Similarity: {avg_sim:.3f}")