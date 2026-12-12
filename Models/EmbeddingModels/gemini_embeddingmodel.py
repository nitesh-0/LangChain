from langchain_google_genai import GoogleGenerativeAIEmbeddings

from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    output_dimensionality=32,  # small vector so the printout is readable; omit for full size
)

# 1. One piece of text -> one vector (a list of numbers)
result = embedding.embed_query("Kathmandu is the capital of Nepal")

print(result)








# 2. Several pieces of text -> one vector each
documents = [
    "Kathmandu is the capital of Nepal",
    "Delhi is the capital of India",
    "Mount Everest is the highest mountain on Earth",
]
vectors = embedding.embed_documents(documents)
print("\nNumber of vectors:", len(vectors))
for text, vec in zip(documents, vectors):
    print(f"{text!r} -> first 32 numbers: {vec[:32]}")
