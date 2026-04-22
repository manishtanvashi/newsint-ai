def compress_context(docs, max_chars=1200):
    compressed = []
    
    for doc in docs:
        text = doc.page_content.strip()
        
        if len(text) > max_chars:
            text = text[:max_chars]
        
        compressed.append({
            "content": text,
            "metadata": doc.metadata
        })
    
    return compressed
