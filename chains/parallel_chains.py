from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt1 = PromptTemplate(
    template = """Generate a detailed study note on this topic: {topic}""",
    input_variables = ["topic"]
)

prompt2 = PromptTemplate(
    template = """Generate interesting quizes on this topic: {topic}""",
    input_variables = ["topic"]
)

prompt3 = PromptTemplate(
    template = """combine these interesting quizes: {quizes}. and study note: {note} in an interesting way""",
    input_variables = ["quizes", "note"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "quizes": prompt1 | model | parser,
    "note": prompt2 | model | parser
})

merger_chain = prompt3 | model | parser

chain = parallel_chain | merger_chain

result = chain.invoke({
    "topic": "Cricket"
})

print(result)