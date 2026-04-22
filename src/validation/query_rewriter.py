from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
import time

load_dotenv()

llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)


def rewrite_query_prompt(query):
    return f"""
You are a search query optimizer.

Convert the user query into a SHORT semantic search query.

Rules:
- Max 6 words
- Keep only core topic
- Remove names, dates, filler words
- Focus on meaning, not sentence structure
- Handle any query format (with or without quotes)
- Return only the rewritten query, nothing else

User query:
{query}

Rewritten query:
"""


def rewrite_query(query):
    """
    Rewrite user query into a short semantic search query.
    Returns compressed query for better retrieval.
    """
    prompt = rewrite_query_prompt(query)
    
    # Retry logic for connection errors
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = llm.invoke(prompt).content.strip()
            return response
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Connection error (attempt {attempt + 1}/{max_retries}), retrying...")
                time.sleep(2)
            else:
                print(f"Failed after {max_retries} attempts. Error: {e}")
                # Fallback: crude truncation
                return " ".join(query.lower().split()[:5])


def rewrite_query_no_llm(query):
    """
    No-LLM version: crude but fast query compression.
    Takes first 5 words of the query.
    """
    return " ".join(query.lower().split()[:5])
