from transformers import AutoTokenizer
from langchain_core.documents import Document

# ✅ Use SAME tokenizer family as embedding model
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def token_chunk(text, chunk_size=500, overlap=30):
    tokens = tokenizer.encode(text, add_special_tokens=False)

    chunks = []
    step = chunk_size - overlap
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]

        chunk_text = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        ).strip()

        if chunk_text and len(chunk_text) > 50:  # ✅ avoid tiny chunks
            chunks.append(Document(page_content=chunk_text))

        start += step

    return chunks


def preview_chunks(chunks, n=3):
    print(f"Total Chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:n], 1):
        print(f"--- Chunk {i} ---")
        print("CONTENT:\n", chunk.page_content[:300])
        print("\nMETADATA:\n", getattr(chunk, "metadata", {}))
        print("\n" + "-" * 40 + "\n")