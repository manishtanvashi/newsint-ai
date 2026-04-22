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


def invoke_with_retry(prompt, max_retries=3):
    """Invoke LLM with retry logic for connection errors"""
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt).content
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Connection error (attempt {attempt + 1}/{max_retries}), retrying...")
                time.sleep(2)
            else:
                print(f"Failed after {max_retries} attempts. Error: {e}")
                return "Connection error. Please try again."


def format_bullets(text):
    """Post-process text to ensure bullets are on new lines"""
    text = text.replace("• ", "\n• ")
    return text.strip()


def generate_general_answer(query):
    """
    Generate a general answer using LLM without database retrieval.
    For queries that are not about specific database entities.
    """
    prompt = f"""
You are a helpful AI assistant. Answer the user's question in simple, easy-to-understand language.

User Query: {query}

CRITICAL RULES:
- Maximum 3 bullet points ONLY
- Each bullet point must be under 15 words
- No long paragraphs
- No explanations beyond the bullet points
- No introduction or conclusion text

Format EXACTLY like this:
KEY FACTS:
• Point 1
• Point 2
• Point 3

Use simple words a 12-year-old can understand.
"""
    return invoke_with_retry(prompt)


def format_context(docs):
    """Format documents into context string for LLM"""
    return "\n\n".join([
        f"[Source {i+1}] Title: {doc.metadata.get('title')}\nContent: {doc.page_content}"
        for i, doc in enumerate(docs)
    ])


def generate_hook_answer(query, docs):
    """
    Generate a short hook answer (3-5 sentences) that feels like a thriller opening.
    This is the first thing the user sees - must be gripping but grounded in facts.
    """
    if not docs:
        return {
            "is_relevant": False,
            "message": "That story isn't in my current dataset."
        }
    
    context = format_context(docs)
    
    prompt = f"""
You are a news intelligence assistant. Explain the topic in simple, easy-to-understand language.

CRITICAL GROUNDING RULES:
1. You MUST use ONLY information present in the Context below
2. NEVER add facts, numbers, names, or details not in the Context
3. NEVER use external knowledge or training data
4. If the Context does not contain specific information, say "Information not available in the provided sources"
5. Every sentence must be traceable to the Context
6. DO NOT generalize or extrapolate beyond what's written

CORE BEHAVIOUR:
1. Be grounded 100% in the dataset — never invent facts, stats, or quotes.
2. Use simple, everyday language that anyone can understand
3. Avoid jargon, technical terms, and complex sentences
4. Be short. No padding, no filler. Every sentence must earn its place.

ANSWER FORMAT (SCANNABLE, NOT BLOG-STYLE):
- Start with "KEY FACTS:" label
- Use bullet points (•) for key facts
- Keep each point under 15 words
- Maximum 3 bullet points
- Each bullet should be a standalone fact
- No long paragraphs
- Easy to scan in 5 seconds
- Use simple words a 12-year-old can understand

FORMAT RULES:
- Each bullet MUST be on a new line
- Use this format exactly:
KEY FACTS:
• Point 1
• Point 2
• Point 3
- Do NOT write bullets in a single line

TONE:
- Simple and clear
- Conversational, not academic
- Explain like you're talking to a friend
- Avoid technical jargon

Never use: "It is worth noting", "In conclusion", "Interestingly", "It is important to understand".
Never start a sentence with "I". Start with the fact.

User Query: {query}

Context:
{context}

Write the hook answer (3 bullet points max) using ONLY the information above in simple language:
"""
    
    hook = invoke_with_retry(prompt)
    
    # Extract the main topic for the button label
    topic_prompt = f"""
Based on the context below, extract the main topic or subject in 3-5 words maximum.
This will be used for a button label like "Here's what's unfolding → [topic]".
Use ONLY the topic mentioned in the context.

Context:
{context}

Return ONLY the topic name, nothing else.
"""
    
    topic = invoke_with_retry(topic_prompt).strip()
    
    return {
        "is_relevant": True,
        "hook": hook,
        "topic": topic,
        "docs": docs
    }


def generate_news_stories(docs):
    """
    Generate news stories in the thriller-style format for each relevant article.
    This is shown when the user clicks the button.
    """
    if not docs:
        return "No articles available."
    
    stories = []
    
    for doc in docs:
        title = doc.metadata.get("title", "Untitled")
        content = doc.page_content
        source = doc.metadata.get("source", "Unknown")
        date = doc.metadata.get("timestamp", "")
        
        prompt = f"""
You are a news intelligence assistant. Rewrite this article in scannable format.

CRITICAL GROUNDING RULES:
1. You MUST use ONLY information present in the Article Content below
2. NEVER add facts, numbers, names, or details not in the Article Content
3. NEVER use external knowledge or training data
4. Every sentence must be traceable to the Article Content
5. DO NOT generalize or extrapolate beyond what's written
6. If the Article Content is vague, stay vague - do not add details
7. DO NOT create dialogue, quotes, or scenes not in the original

HEADLINE:
Written like a newspaper front page — sharp, active, no fluff. Max 10 words.
Use ONLY information from the article.
Do NOT include "HEADLINE:" label - just the bold headline content.

KEY FACTS (3 bullet points max):
- Each bullet under 15 words
- Standalone facts from the article
- Easy to scan
- No long paragraphs
- Arrange vertically (one per line)

SOURCE LINE:
Source: {source} · {date}

TONE:
- Confident, not sensational
- Precise, not cold
- Curious, not alarmist

Never fabricate facts not in the article.
If information is missing in the article, do not add it.

Original Title: {title}
Article Content: {content}

Format your response as:
**[your headline]**
**KEY FACTS:**
• [fact 1]
• [fact 2]
• [fact 3]
**SOURCE LINE:** Source: {source} · {date}
"""
        
        story = invoke_with_retry(prompt)
        stories.append(story)
    
    # Join stories with dividers
    return "\n\n—\n\n".join(stories)


# Main function that the app calls
def generate_multi_agent_answer(query, docs):
    """
    Main entry point for the news intelligence system.
    Returns a hook answer first, then news stories when button clicked.
    """
    # Generate the hook answer
    return generate_hook_answer(query, docs)