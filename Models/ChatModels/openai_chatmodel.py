from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-6.2-astra")

result = model.invoke("what is the capital of Nepal")

print(result.content)