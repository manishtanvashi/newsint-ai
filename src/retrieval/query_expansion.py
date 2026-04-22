from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

load_dotenv()

llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

def expand_query(query: str):
    prompt = f"""
Generate 3 different search queries for: "{query}"

Rules:
- each query must be different
- cover different angles (definition, application, trends)
- keep them short (max 8 words)
- DO NOT explain anything

Return ONLY queries (one per line).
"""

    response = llm.invoke(prompt)

    # 🔥 CLEAN OUTPUT PROPERLY
    queries = []
    for line in response.content.split("\n"):
        line = line.strip()

        # remove bullets / numbers
        line = line.lstrip("- ").lstrip("0123456789. ").strip()

        if line:
            queries.append(line)

    # ✅ ALWAYS include original query (VERY IMPORTANT)
    final_queries = [query] + queries[:3]

    # 🔍 DEBUG (keep this for now)
    print("\n🔍 Expanded Queries:")
    for q in final_queries:
        print("•", q)

    return final_queries