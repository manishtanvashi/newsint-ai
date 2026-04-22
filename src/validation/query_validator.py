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


def suggestion_prompt(query, context_titles):
    return f"""
User query:
{query}

Available topics:
{context_titles}

Generate 3 relevant topic suggestions.

Rules:
- Must be close to user query
- Short (3–5 words)
- Realistic search topics
- Use ONLY topics from the available list

Return only list:
1. [topic 1]
2. [topic 2]
3. [topic 3]
"""


def validate_query_prompt(query, available_topics):
    return f"""
You are an intelligent query analyzer.

User Query:
"{query}"

Available Topics in Database:
{available_topics}

Your task:
1. Check if the query is relevant to available topics.
2. If relevant → say VALID
3. If NOT relevant → determine match level:
   - PARTIAL: Query has some words or context similarity to available topics
   - NONE: Query has no relation to available topics

Rules:
- Do NOT answer the query
- Find topics that match or have similar context to the user's query
- Look for words that match or have same meaning/context
- Be helpful in guiding the user

Output format:

If relevant:
VALID

If not relevant (partial match):
MATCH_LEVEL: PARTIAL

If not relevant (no match):
MATCH_LEVEL: NONE
"""


def validate_query(query, topics, docs=None):
    """
    Validate query against available topics from database.
    Returns suggestions based on actual database topics, not hallucinated ones.
    Basic questions (what is, how does, etc.) are allowed through to LLM.
    More lenient: return VALID for most queries, only show suggestions when no docs found.
    If docs are provided, use real document titles for suggestions.
    """
    # If docs are found, always return VALID - let retrieval handle it
    if docs and len(docs) > 0:
        return "VALID"
    
    # Parse available topics from the topics string
    topic_list = []
    for line in topics.split('\n'):
        line = line.strip()
        if line.startswith('-'):
            topic = line[1:].strip()
            if topic:
                topic_list.append(topic.lower())
    
    query_lower = query.lower()
    
    # Allow basic questions through to LLM
    basic_question_patterns = ['what is', 'what are', 'how does', 'how do', 'why is', 'why are', 'explain', 'describe']
    for pattern in basic_question_patterns:
        if query_lower.startswith(pattern):
            return "VALID"
    
    # Check if query directly matches any topic
    for topic in topic_list:
        if topic in query_lower or query_lower in topic:
            return "VALID"
    
    # Check for partial word matches (more lenient)
    query_words = set(query_lower.split())
    matched_topics = []
    
    for topic in topic_list:
        topic_words = set(topic.split())
        # Check if any word from query matches any word in topic
        if query_words.intersection(topic_words):
            matched_topics.append(topic)
    
    # If no word matches, check for substring matches (even more lenient)
    if not matched_topics:
        for topic in topic_list:
            # Check if any word from query is a substring of topic
            for word in query_words:
                if len(word) > 3 and word in topic:  # Only match words longer than 3 chars
                    matched_topics.append(topic)
                    break
    
    if matched_topics:
        # Return VALID if there's any match - let retrieval handle it
        return "VALID"
    
    # No match at all - show fallback suggestions
    if topic_list:
        # Show top 3 topics as fallback suggestions
        fallback_suggestions = topic_list[:3]
        return f"MATCH_LEVEL: PARTIAL\nSUGGESTIONS:\n" + "\n".join([f"{i+1}. {s.title()}" for i, s in enumerate(fallback_suggestions)])
    
    # No topics available at all
    return "MATCH_LEVEL: NONE"
