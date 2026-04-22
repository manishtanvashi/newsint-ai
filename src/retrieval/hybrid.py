from rank_bm25 import BM25Okapi


def build_bm25_index(chunks):
    corpus = [doc.page_content.split() for doc in chunks]
    bm25 = BM25Okapi(corpus)
    return bm25


def bm25_search(query, chunks, bm25, k=5):
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, _ in ranked[:k]]
