from langchain_huggingface import HuggingFaceEmbeddings

# GLOBAL (loaded once)
def get_embedder():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",   # faster free model
        encode_kwargs={
            "batch_size": 32,
            "normalize_embeddings": True
        },
        model_kwargs={"device": "cpu"}
    )