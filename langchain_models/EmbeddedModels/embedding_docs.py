from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding=GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    dimensions=32
)
Document=[
    "Sachin is a good player",
    "Jasprit Bumrah is the fastest bowler in the world",
    "Kolkata is the capital of West Bengal"
]
result=embedding.embed_documents(Document)
print(str(result))