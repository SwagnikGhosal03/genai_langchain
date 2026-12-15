from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-120b',
    task='text-generation'
)
model=ChatHuggingFace(llm=llm)
result=model.invoke("How many centuries does Virat Kohli have")
print(result)
