from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding=GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    dimension=32
)
result=embedding.embed_query("Sachin is the greatest cricketer of all time")
print(str(result))