from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(
    template = """Write a detialed report on {topic}""",
    input_variables = ["topic"]
)

prompt1 = template1.invoke({
    "topic": "Black Hole"
})

result = model.invoke(prompt1)


template2 = PromptTemplate(
    template = "Write a 5 line summary of this detailed report: /n {report}",
    input_variables = ["report"]
)

prompt2 = template2.invoke({
    "report": result.content
})

summary = model.invoke(prompt2)

print(summary.content)