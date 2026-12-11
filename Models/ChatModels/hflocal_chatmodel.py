from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 400, "temperature": 0.5},
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("why was 26/11 mumbai attack conducted?")
print(result.content)

