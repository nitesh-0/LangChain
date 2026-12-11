from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding  = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    output_dimensionality=300
)

document = [
    "Virat Kohli is an Indian Cricketer known for his aggressive batting and leadership",
    "MS Dhoni is a former Indian caption famous for his cam demeanor and finishing skills",
    "Sachin Tendulkar, also known as God of Cricket, holds many batting records",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers"
]

query = "who is Bumrah"

doc_embeddings = embedding.embed_documents(document)
query_embedding = embedding.embed_query(query)

similarity_scores = cosine_similarity([query_embedding], doc_embeddings)[0]

print(similarity_scores)