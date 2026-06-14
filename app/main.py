from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes.translation import router as translation_router
from .routes.speech import router as speech_router

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(translation_router)
app.include_router(speech_router)