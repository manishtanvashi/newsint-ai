import ast
import pandas as pd
from langchain_core.documents import Document


def parse_keywords(val):
    if pd.isna(val):
        return []

    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
        return []
    except (ValueError, SyntaxError, TypeError):
        return []


def load_documents(path):
    df = pd.read_csv(path)
    documents = []

    for idx, row in df.iterrows():
        content = str(row.get("content", "")).strip()

        # fallback if content missing
        if not content:
            content = str(row.get("description", "")).strip()
        if not content:
            continue

        doc = Document(
            page_content=content,
            metadata={
                "doc_id": idx,
                "title": str(row.get("title", "")).strip(),
                "summary": str(row.get("ai_summary", "")).strip(),
                "source": str(row.get("source_name", "")).lower().strip(),
                "url": str(row.get("link", "")).strip() or str(row.get("source_url", "")).strip(),
                "timestamp": str(row.get("pubDate", "")).strip(),
                "category": str(row.get("category", "")).strip(),
                "language": str(row.get("language", "")).strip(),
                "keywords": ", ".join(parse_keywords(row.get("keywords"))),
                "type": "news",
            }
        )

        documents.append(doc)

    return documents