from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

load_dotenv()

llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

def validate_answer(query, answer, docs):
    context = "\n".join([doc.page_content for doc in docs])
    
    prompt = f"""
You are a strict evaluator.

Check if the answer is fully supported by the context.

Question:
{query}

Context:
{context}

Answer:
{answer}

Rules:
- If answer is fully grounded → say: VALID
- If answer has hallucination → say: PARTIAL
- If mostly wrong → say: INVALID

Also give a confidence score (0–100).

Return format:
STATUS: <VALID/PARTIAL/INVALID>
CONFIDENCE: <number>
"""
    
    response = llm.invoke(prompt)
    
    return response.content
