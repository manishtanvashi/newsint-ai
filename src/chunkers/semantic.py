from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# load once
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def semantic_chunk(text):
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",   # ✅ best default
        breakpoint_threshold_amount=70            # ✅ IMPORTANT FIX (60–80 range)
    )

    return splitter.create_documents([text])


def preview_chunks(chunks, n=3):
    print(f"Total Chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:n], 1):
        print(f"--- Chunk {i} ---")
        print("CONTENT:\n", chunk.page_content[:300])
        print("\nMETADATA:\n", chunk.metadata)
        print("\n" + "-" * 50 + "\n")