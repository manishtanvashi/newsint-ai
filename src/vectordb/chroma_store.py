from langchain_chroma import Chroma
import os

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "news_chunks"


def create_vector_store(chunks, embedder):
    if not chunks:
        raise ValueError("No chunks to store.")

    # If DB exists → check if URL metadata is present in stored documents
    if os.path.exists(PERSIST_DIR):
        vectordb = Chroma(
            persist_directory=PERSIST_DIR,
            collection_name=COLLECTION_NAME,
            embedding_function=embedder,
        )
        # Check if stored documents have URL metadata
        try:
            sample_docs = vectordb.similarity_search("test", k=1)
            if sample_docs and "url" in sample_docs[0].metadata and sample_docs[0].metadata.get("url"):
                print("⚡ Using existing DB (no re-embedding)")
                return vectordb
            else:
                print("⚠️ DB missing URL metadata, rebuilding...")
                import shutil
                shutil.rmtree(PERSIST_DIR)
        except:
            print("⚠️ DB check failed, rebuilding...")
            import shutil
            shutil.rmtree(PERSIST_DIR)

    # First time → create
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
    )

    print("✅ Created new DB")
    return vectordb


def load_vector_store(embedder):
    return Chroma(
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
    )