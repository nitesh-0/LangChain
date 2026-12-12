from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel

load_dotenv()

class Review(BaseModel):
    facts: List[str]


structured_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
model = structured_model.with_structured_output(Review)

template1 = PromptTemplate(
    template = """Give me some interesting fact about {topic}""",
    input_variables = ["topic"]
)

template2 = PromptTemplate(
    template = """summarize these facts in 4 lines: {facts}""",
    input_variables = ["facts"]
)


chain = template1 | model | template2 | model

result = chain.invoke({"topic": "Cricket"})

print(result)