from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv

load_dotenv()

model  = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.6, max_output_tokens=2000)

result = model.invoke("write an story about human evolution")

print(result.text)
print(result.usage_metadata)