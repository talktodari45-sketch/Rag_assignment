from fastapi import FastAPI
from pydantic import BaseModel
from .agent import chat_with_agent

app = FastAPI(title="ShopEasy AI Customer Support")

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    response: str
    tools_used: list[str]
    documents_used: list[str]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    result = chat_with_agent(req.session_id, req.message)
    return ChatResponse(
        session_id=req.session_id,
        response=result["response"],
        tools_used=result["tools_used"],
        documents_used=result["documents_used"],
    )