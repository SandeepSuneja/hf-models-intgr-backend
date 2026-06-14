from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services.chat_service import chat, get_hardware_info

router = APIRouter()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=8192)
    enable_thinking: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)


@router.get("/chat/status")
def chat_status():
    """GPU/CPU capabilities and chat model configuration."""
    return get_hardware_info()


@router.post("/chat")
def chat_completion(req: ChatRequest):
    try:
        result = chat(
            [m.model_dump() for m in req.messages],
            max_new_tokens=req.max_new_tokens,
            enable_thinking=req.enable_thinking,
            temperature=req.temperature,
            top_p=req.top_p,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result
