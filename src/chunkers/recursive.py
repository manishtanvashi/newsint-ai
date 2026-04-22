from langchain_text_splitters import RecursiveCharacterTextSplitter


def recursive_chunk(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size= 3000,              # ✅ optimal size
        chunk_overlap=150,           # ✅ controlled overlap
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.create_documents([text])
    return chunks


def preview_chunks(chunks, n=3):
    print(f"Total Chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:n], 1):
        print(f"--- Chunk {i} ---")
        print("CONTENT:\n", chunk.page_content[:300])
        print("\nMETADATA:\n", chunk.metadata)
        print("\n" + "-" * 50 + "\n")