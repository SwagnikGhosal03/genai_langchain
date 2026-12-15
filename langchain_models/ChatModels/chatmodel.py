from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv


load_dotenv()
model=ChatGoogleGenerativeAI(
    model='gemini-3.1-flash-lite',
    temperature=1.5,
)
result=model.invoke("generate an instagram caption")
# print(result)
print(result.text)