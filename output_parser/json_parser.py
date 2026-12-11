from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task = "text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template = "Give me a name, age and city of a fictional person \n {format_instruction}",
    input_variables = [],
    partial_variables =  {"format_instruction": parser.get_format_instructions()}
)

# Normal code
# prompt = template.format()
# result = model.invoke(prompt)
# parsed_result = parser.parse(result.content)
# print(parsed_result.name)
# print(parsed_result["name"])


# Using Chain
chain = template | model | parser

result = chain.invoke({})
print(result)