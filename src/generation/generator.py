from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

load_dotenv()

llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

def generate_answer(query, docs):
    context = ""
    sources = []
    
    for i, doc in enumerate(docs, 1):
        # Handle both Document objects and compressed dictionaries
        if isinstance(doc, dict):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
        else:
            content = doc.page_content[:500]  # LIMIT CHUNK TO 500 CHARS
            metadata = doc.metadata
        
        context += f"""
[Source {i}]
{content}
"""
        sources.append({
            "title": metadata.get("title", ""),
            "source": metadata.get("source", ""),
            "doc_id": metadata.get("doc_id", "")
        })
    
    prompt = f"""
You are an AI News Analyst.

Answer ONLY using the provided news context.
Do NOT add external knowledge.

Question:
{query}

Context:
{context}

Return answer in this format:

1. SUMMARY (based strictly on sources)

2. KEY INSIGHTS
- insights MUST come from patterns across sources
- avoid generic statements

3. FUTURE TRENDS
- only if supported or implied by sources

4. RISKS / CONCERNS
- only from context

5. EVIDENCE SNIPPETS
- include direct quotes from sources that support your points
- format: "quote from source" [source number]

IMPORTANT:
- cite sources like [1], [2]
- do NOT hallucinate
- keep it grounded in news
"""
    
    response = llm.invoke(prompt)
    
    return {
        "answer": response.content,
        "sources": sources
    }