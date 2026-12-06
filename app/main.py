from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated
from app.bigram_model import BigramModel
from app.embedding_model import calculate_embedding
from app.image_classifier import classify_image
from app.image_generator import generate_digit
from app.energy_generator import generate_energy_image
from app.diffusion_generator import generate_diffusion_image
from app.llm import MAX_ANSWER_TOKENS, generate_with_llm as generate_llm_answer

app = FastAPI()

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/generate_text")
@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}


class LLMGenerationRequest(TextGenerationRequest):
    start_word: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    length: int = Field(ge=1, le=MAX_ANSWER_TOKENS)
    context: str = Field(default="", max_length=16000)


@app.post("/generate_with_llm")
def generate_with_llm(request: LLMGenerationRequest):
    try:
        answer = generate_llm_answer(request.start_word, request.context, request.length)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"generated_text": answer}


@app.get("/embedding")
def get_embedding(word: str):
    embedding = calculate_embedding(word)
    return {"word": word, "embedding": embedding}


@app.post("/classify")
def classify(file: UploadFile):
    # Bound the upload read to 10 MiB plus one byte for the size check.
    image_bytes = file.file.read(10 * 1024 * 1024 + 1)
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 10 MiB or smaller.")
    try:
        return classify_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get(
    "/generate-digit",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def get_generated_digit():
    try:
        image_bytes = generate_digit()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get(
    "/generate-energy",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def get_generated_energy_image():
    try:
        image_bytes = generate_energy_image()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get(
    "/generate-diffusion",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def get_generated_diffusion_image():
    try:
        image_bytes = generate_diffusion_image()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )
