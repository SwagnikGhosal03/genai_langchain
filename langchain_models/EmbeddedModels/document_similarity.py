from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings=GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    dimensions=32
)
documents=[
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query='who is Virat Kohli'

documents_embeddings=embeddings.embed_documents(documents)
query_embeddings=embeddings.embed_query(query)

scores=cosine_similarity([query_embeddings],documents_embeddings)[0]
print(scores)
index,score=sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]
print(query)
print(documents[index])
print("similarity score is:",score)