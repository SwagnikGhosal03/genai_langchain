from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

llm=HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs={
        "temperature":0.5
    }

)

result=ChatHuggingFace(llm=llm)
result.invoke("How many centuries does Virat Kohli have")