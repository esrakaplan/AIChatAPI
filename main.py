from fastapi import FastAPI
from schemas import ChatRequest
from llm_service import ask_llm

app = FastAPI()

@app.post("/chat")
def chat(request: ChatRequest):
    answer = ask_llm(request.message, request.temperature)
    return {"response": answer}