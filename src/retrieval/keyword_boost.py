def keyword_match_boost(query, docs):
    """
    Boost documents based on keyword overlap with query.
    Returns documents sorted by keyword match count.
    More sophisticated: considers word frequency and position.
    """
    q_words = set(query.lower().split())

    scored = []
    for doc in docs:
        text = doc.page_content.lower()
        text_words = set(text.split())
        
        # Count exact word matches
        overlap = len(q_words.intersection(text_words))
        
        # Bonus for words appearing in title
        title = doc.metadata.get("title", "").lower()
        title_words = set(title.split())
        title_overlap = len(q_words.intersection(title_words))
        
        # Bonus for multiple occurrences of query words
        word_count = sum(text.count(word) for word in q_words)
        
        # Combined score
        score = overlap * 2 + title_overlap * 3 + word_count
        scored.append((doc, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in scored]


def clean_query(q):
    """
    Normalize query by lowercasing and removing common stop words.
    """
    stop_words = ["the", "a", "an", "is", "are", "was", "were", "be", "been", "being"]
    q_lower = q.lower()
    for word in stop_words:
        q_lower = q_lower.replace(f" {word} ", " ")
    return q_lower.strip()


def get_suggestions(docs):
    """
    Get suggestions from real document titles.
    Returns top 3 titles from retrieved documents.
    """
    titles = [doc.metadata.get("title", "") for doc in docs if doc.metadata.get("title")]
    return titles[:3]


def is_weak_match(query, docs):
    """
    Check if the match is weak based on keyword overlap.
    Returns True if match score is below threshold.
    """
    q_words = set(query.lower().split())

    match_score = 0
    for doc in docs:
        text = doc.page_content.lower()
        overlap = len(q_words.intersection(set(text.split())))
        match_score += overlap

    return match_score < 3  # threshold (tune as needed)
