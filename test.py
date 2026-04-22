from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq

# 🔥 Load .env file
load_dotenv()

# Optional debug
print("API KEY:", os.getenv("GROQ_API_KEY"))

# 🔥 Try model
llm = ChatGroq(
    model_name="qwen/qwen3-32b",
    temperature=0
)

response = llm.invoke("Explain AI in radiology in 2 lines")

print("\n===== RESPONSE =====\n")
print(response.content)