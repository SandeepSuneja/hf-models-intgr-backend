from fastapi import APIRouter
from pydantic import BaseModel

from ..services.translation_service import translate_text

router = APIRouter()

class TranslationRequest(BaseModel):
    text: str
    target_lang: str

@router.post("/translate")
def translate(req: TranslationRequest):

    result = translate_text(
        req.text,
        req.target_lang
    )

    return {
        "translated_text": result
    }