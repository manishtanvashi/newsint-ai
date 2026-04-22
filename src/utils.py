def filter_chunks(chunks):
    clean = []

    for chunk in chunks:
        text = chunk.page_content.strip()

        if not text:
            continue
        if len(text) < 50:
            continue

        alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
        if alpha_ratio < 0.2:
            continue

        clean.append(chunk)

    return clean