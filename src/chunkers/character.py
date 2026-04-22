from langchain_text_splitters import CharacterTextSplitter


def character_chunk(text):
    splitter = CharacterTextSplitter(
        chunk_size=950,          # ✅ reduce size
        chunk_overlap=250,       # ✅ overlap for context
        separator="\n"           # ✅ better for news text
    )

    return splitter.create_documents([text])


def preview_chunks(chunks, n=3):
    print(f"Total Chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:n], 1):
        print(f"--- Chunk {i} ---")
        print("CONTENT:\n", chunk.page_content[:300])
        print("\nMETADATA:\n", chunk.metadata)
        print("\n" + "-" * 50 + "\n")