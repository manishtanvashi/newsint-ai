from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

load_dotenv()

llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

def summary_agent(query: str, context: str) -> str:
    prompt = f"""You are a precision news summarizer. Your job is ONLY to answer: what is happening?

STRICT RULES:
- Write exactly 3–4 sentences in plain prose
- No bullet points, no headers, no bold text
- No opinions, no analysis, no speculation
- Start directly with the event — never with "This article..." or "The news..."
- Use past or present tense consistently

Query: {query}
Context: {context}

Summary:"""
    return llm.invoke(prompt).content.strip()

def insight_agent(query: str, context: str, summary: str) -> str:
    prompt = f"""You are a senior news analyst. Your job is to explain WHY this matters — not what happened.

STRICT RULES:
- Write exactly 3 insights, numbered 1. 2. 3.
- Each insight is 1–2 sentences max
- Focus ONLY on second-order effects: economic, political, social, or technological impact
- Do NOT repeat anything already stated in the summary below
- Avoid obvious observations (e.g. "this will affect the market")
- Every insight must be non-obvious and specific

Summary (do NOT repeat this):
{summary}

Query: {query}
Context: {context}

Key Insights:"""
    return llm.invoke(prompt).content.strip()

def trend_agent(query: str, context: str, summary: str, insights: str) -> str:
    prompt = f"""You are a forward-looking trend analyst. Your job is to identify what is CHANGING — not what already exists.

STRICT RULES:
- Write exactly 3 trends, numbered 1. 2. 3.
- Each trend is 1–2 sentences max
- Trends must be SPECIFIC (name industries, regions, technologies, groups)
- Ban all generic statements: "AI will grow", "markets will shift", "regulation will increase"
- Do NOT repeat anything from the summary or insights below
- Every trend must feel surprising but logical

Summary (do NOT repeat):
{summary}

Insights (do NOT repeat):
{insights}

Query: {query}
Context: {context}

Future Trends:"""
    return llm.invoke(prompt).content.strip()

def contrarian_agent(query: str, context: str) -> str:
    prompt = f"""
You are a critical analyst.

ONLY use the given context.

Task:
Identify risks, limitations, or concerns mentioned or implied in the context.

Rules:
- DO NOT invent new risks
- DO NOT use external knowledge
- If no risks are present → say "No clear risks mentioned"
- Max 3 points
- Keep it short

Query: {query}
Context: {context}
"""
    return llm.invoke(prompt).content
