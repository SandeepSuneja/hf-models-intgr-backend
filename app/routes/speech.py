from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
import shutil
import os

from ..services.speech_service import transcribe_audio

router = APIRouter()

UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/speech-to-text")
async def speech_to_text(
    file: Annotated[UploadFile | None, File()] = None,
    audio: Annotated[UploadFile | None, File()] = None,
    language: Annotated[str | None, Form()] = None,
):
    upload = file or audio
    if upload is None or not upload.filename:
        raise HTTPException(
            status_code=422,
            detail="Missing audio upload. Send multipart/form-data with field 'file' or 'audio'.",
        )

    safe_name = os.path.basename(upload.filename)
    file_path = os.path.join(UPLOAD_DIR, safe_name)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)

    try:
        text = transcribe_audio(file_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "text": text,
        "language": language,
    }