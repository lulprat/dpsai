import os
import json
import uuid
from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel
from pypdf import PdfReader
from huggingface_hub import InferenceClient


# =========================================================
# SETTINGS
# =========================================================

HF_TOKEN = os.getenv("HF_TOKEN")

# Changed to Gemma
CHAT_MODEL = os.getenv(
    "HF_MODEL",
    "google/gemma-2-2b-it"
)

EMBED_MODEL = os.getenv(
    "HF_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

IMAGE_MODEL = os.getenv(
    "HF_IMAGE_MODEL",
    "black-forest-labs/FLUX.1-schnell"
)


if not HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN is not set. "
        "Add HF_TOKEN to Render Environment Variables."
    )


# =========================================================
# HUGGING FACE
# =========================================================

# Automatically select an available provider.
client = InferenceClient(
    api_key=HF_TOKEN,
    provider="auto"
)


# =========================================================
# FOLDERS
# =========================================================

DATA_DIR = Path("data")
BOOKS_DIR = DATA_DIR / "textbooks"
GENERATED_DIR = DATA_DIR / "generated"
INDEX_FILE = DATA_DIR / "index.json"

DATA_DIR.mkdir(exist_ok=True)
BOOKS_DIR.mkdir(exist_ok=True)
GENERATED_DIR.mkdir(exist_ok=True)

if not INDEX_FILE.exists():
    INDEX_FILE.write_text(
        "[]",
        encoding="utf-8"
    )


# =========================================================
# FASTAPI
# =========================================================

app = FastAPI(
    title="TextbookAI"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# ERROR HANDLER
# =========================================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request,
    exc
):

    print(
        "UNHANDLED ERROR:",
        repr(exc)
    )

    return JSONResponse(
        status_code=500,
        content={
            "error":
                "Internal server error",

            "detail":
                str(exc),
        },
    )


# =========================================================
# STATIC / FRONTEND
# =========================================================

STATIC_DIR = Path("static")
ROOT_INDEX = Path("index.html")


if STATIC_DIR.exists():

    app.mount(
        "/static",
        StaticFiles(
            directory=str(STATIC_DIR)
        ),
        name="static",
    )


app.mount(
    "/generated",
    StaticFiles(
        directory=str(GENERATED_DIR)
    ),
    name="generated",
)


@app.get("/")
def home():

    static_index = (
        STATIC_DIR / "index.html"
    )

    if static_index.exists():

        return FileResponse(
            static_index
        )


    if ROOT_INDEX.exists():

        return FileResponse(
            ROOT_INDEX
        )


    return JSONResponse(
        status_code=404,
        content={
            "error":
                "index.html not found"
        },
    )


# =========================================================
# REQUEST MODELS
# =========================================================

class AskRequest(BaseModel):

    question: str

    mode: str = "textbook"

    class_name: str = "7"

    subject: str = "Science"


class ImageRequest(BaseModel):

    prompt: str


# =========================================================
# INDEX HELPERS
# =========================================================

def load_index():

    try:

        return json.loads(
            INDEX_FILE.read_text(
                encoding="utf-8"
            )
        )

    except Exception as error:

        print(
            "INDEX READ ERROR:",
            repr(error)
        )

        return []


def save_index(data):

    INDEX_FILE.write_text(
        json.dumps(
            data,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


# =========================================================
# TEXTBOOK CHUNKING
# =========================================================

def make_chunks(
    text: str,
    size: int = 900,
    overlap: int = 120
):

    text = " ".join(
        text.split()
    )

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = start + size

        chunk = (
            text[start:end]
            .strip()
        )

        if chunk:
            chunks.append(
                chunk
            )

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# =========================================================
# EMBEDDINGS
# =========================================================

def embedding(text):

    try:

        result = (
            client.feature_extraction(
                text,
                model=EMBED_MODEL
            )
        )

    except Exception as error:

        print(
            "EMBEDDING ERROR:",
            repr(error)
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face embedding request failed: "
                + str(error)
            )
        )


    if hasattr(
        result,
        "tolist"
    ):

        result = result.tolist()


    # Average token vectors if necessary.
    if (
        isinstance(result, list)
        and result
        and isinstance(
            result[0],
            list
        )
    ):

        result = [
            sum(values) / len(values)
            for values in zip(*result)
        ]


    return result


# =========================================================
# COSINE SIMILARITY
# =========================================================

def similarity(a, b):

    if not a or not b:

        return 0.0


    dot = sum(
        x * y
        for x, y in zip(a, b)
    )


    norm_a = (
        sum(
            x * x
            for x in a
        )
        ** 0.5
    )


    norm_b = (
        sum(
            y * y
            for y in b
        )
        ** 0.5
    )


    if (
        norm_a == 0
        or norm_b == 0
    ):

        return 0.0


    return (
        dot /
        (norm_a * norm_b)
    )


# =========================================================
# SEARCH TEXTBOOK
# =========================================================

def search_textbook(
    question,
    class_name,
    subject,
    top_k=5
):

    index = load_index()

    if not index:

        return []


    query_vector = embedding(
        question
    )


    results = []


    for item in index:

        if str(
            item.get(
                "class_name"
            )
        ) != str(
            class_name
        ):

            continue


        if (
            item.get(
                "subject",
                ""
            ).lower()
            != subject.lower()
        ):

            continue


        score = similarity(
            query_vector,
            item["embedding"]
        )


        results.append({

            "score":
                score,

            "text":
                item["text"],

            "file":
                item["file"],

            "page":
                item["page"],

        })


    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )


    return results[:top_k]


# =========================================================
# TEXT AI
# =========================================================

def generate_text(
    question,
    system_prompt
):

    try:

        response = (
            client.chat.completions.create(

                model=CHAT_MODEL,

                messages=[

                    {
                        "role":
                            "system",

                        "content":
                            system_prompt
                    },

                    {
                        "role":
                            "user",

                        "content":
                            question
                    }

                ],

                temperature=0.2,

                max_tokens=800
            )
        )

    except Exception as error:

        print(
            "HUGGING FACE CHAT ERROR:",
            repr(error)
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face AI request failed: "
                + str(error)
            )
        )


    try:

        answer = (
            response
            .choices[0]
            .message
            .content
        )

    except Exception as error:

        print(
            "HF RESPONSE ERROR:",
            repr(error)
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face returned an unexpected response."
            )
        )


    if not answer:

        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face returned an empty answer."
            )
        )


    return answer.strip()


# =========================================================
# ASK AI
# =========================================================

@app.post("/api/ask")
def ask(
    request: AskRequest
):

    question = (
        request.question.strip()
    )


    if not question:

        raise HTTPException(
            status_code=400,
            detail=
                "Question cannot be empty."
        )


    mode = (
        request.mode
        .lower()
        .strip()
    )


    # =====================================================
    # GENERAL MODE
    # =====================================================

    if mode == "general":

        answer = generate_text(

            question,

            """
You are TextbookAI in GENERAL mode.

Answer the user's question clearly,
accurately, and at an appropriate school level.

You may use general knowledge.

Do not claim that information came
from a school textbook.
"""
        )


        return {

            "answer":
                answer,

            "grounded":
                False,

            "sources":
                []

        }


    # =====================================================
    # TEXTBOOK MODE
    # =====================================================

    if mode != "textbook":

        raise HTTPException(
            status_code=400,
            detail=(
                "Mode must be 'textbook' "
                "or 'general'."
            )
        )


    try:

        results = search_textbook(

            question,

            request.class_name,

            request.subject

        )

    except Exception as error:

        print(
            "TEXTBOOK SEARCH ERROR:",
            repr(error)
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not search textbook: "
                + str(error)
            )
        )


    if not results:

        return {

            "answer":
                (
                    "I couldn't find enough "
                    "information in the "
                    "approved textbook."
                ),

            "grounded":
                False,

            "sources":
                []

        }


    if results[0]["score"] < 0.35:

        return {

            "answer":
                (
                    "I couldn't find enough "
                    "information in the "
                    "approved textbook."
                ),

            "grounded":
                False,

            "sources":
                []

        }


    context = "\n\n".join(

        f"""
TEXTBOOK PASSAGE

Book: {item["file"]}
Page: {item["page"]}

{item["text"]}
"""

        for item in results
    )


    system_prompt = f"""
You are TextbookAI.

Student:
Class {request.class_name}
Subject: {request.subject}

STRICT TEXTBOOK-ONLY RULE:

You may ONLY use information contained
in the textbook passages below.

Do NOT use:

- general knowledge
- internet knowledge
- memory
- outside sources
- other textbooks
- information not present in the passages

Do NOT invent:

- facts
- dates
- formulas
- definitions
- examples
- explanations

If the passages do not contain enough
information, reply exactly:

I couldn't find enough information in the approved textbook.

Keep the answer appropriate for the
student's class level.

TEXTBOOK PASSAGES:

{context}
"""


    answer = generate_text(
        question,
        system_prompt
    )


    sources = []

    seen = set()


    for item in results:

        key = (
            item["file"],
            item["page"]
        )


        if key in seen:

            continue


        seen.add(key)


        sources.append({

            "title":
                item["file"],

            "page":
                item["page"]

        })


    return {

        "answer":
            answer,

        "grounded":
            True,

        "sources":
            sources

    }


# =========================================================
# IMAGE GENERATION
# =========================================================

@app.post("/api/generate-image")
def generate_image(
    request: ImageRequest
):

    prompt = (
        request.prompt.strip()
    )


    if not prompt:

        raise HTTPException(
            status_code=400,
            detail=
                "Image prompt cannot be empty."
        )


    try:

        image = client.text_to_image(

            prompt=prompt,

            model=IMAGE_MODEL

        )

    except Exception as error:

        print(
            "IMAGE GENERATION ERROR:",
            repr(error)
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face image generation failed: "
                + str(error)
            )
        )


    try:

        filename = (
            f"{uuid.uuid4().hex}.png"
        )


        filepath = (
            GENERATED_DIR /
            filename
        )


        image.save(
            filepath
        )


    except Exception as error:

        print(
            "IMAGE SAVE ERROR:",
            repr(error)
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Image could not be saved: "
                + str(error)
            )
        )


    return {

        "success":
            True,

        "prompt":
            prompt,

        "image_url":
            f"/generated/{filename}",

        "download_url":
            f"/api/download/{filename}"

    }


# =========================================================
# IMAGE DOWNLOAD
# =========================================================

@app.get(
    "/api/download/{filename}"
)
def download_image(
    filename: str
):

    filename = Path(
        filename
    ).name


    filepath = (
        GENERATED_DIR /
        filename
    )


    if not filepath.exists():

        raise HTTPException(
            status_code=404,
            detail="Image not found."
        )


    return FileResponse(

        filepath,

        media_type="image/png",

        filename=filename

    )


# =========================================================
# TEXTBOOK UPLOAD
# =========================================================

@app.post("/api/upload-textbook")
async def upload_textbook(

    file: UploadFile =
        File(...),

    class_name: str =
        Form("7"),

    subject: str =
        Form("Science")

):

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )


    filename = Path(
        file.filename
    ).name


    if not filename.lower().endswith(
        ".pdf"
    ):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )


    filepath = (
        BOOKS_DIR /
        filename
    )


    try:

        contents = (
            await file.read()
        )


        filepath.write_bytes(
            contents
        )


    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not save textbook: "
                + str(error)
            )
        )


    # =====================================================
    # READ PDF
    # =====================================================

    try:

        pdf = PdfReader(
            str(filepath)
        )


    except Exception as error:

        filepath.unlink(
            missing_ok=True
        )


        raise HTTPException(
            status_code=400,
            detail=(
                "Could not read PDF: "
                + str(error)
            )
        )


    index = load_index()


    # Remove old copy.
    index = [

        item

        for item in index

        if item.get("file")
        != filename

    ]


    chunks_added = 0


    # =====================================================
    # PROCESS PDF
    # =====================================================

    for page_number, page in enumerate(

        pdf.pages,

        start=1

    ):

        text = (
            page.extract_text()
            or ""
        )


        for chunk in make_chunks(
            text
        ):

            try:

                vector =
                    embedding(
                        chunk
                    )


            except Exception as error:

                print(
                    "EMBEDDING ERROR:",
                    repr(error)
                )


                raise HTTPException(
                    status_code=502,
                    detail=(
                        "Could not create "
                        "Hugging Face embeddings: "
                        + str(error)
                    )
                )


            index.append({

                "file":
                    filename,

                "page":
                    page_number,

                "class_name":
                    str(class_name),

                "subject":
                    subject,

                "text":
                    chunk,

                "embedding":
                    vector

            })


            chunks_added += 1


    save_index(
        index
    )


    return {

        "success":
            True,

        "filename":
            filename,

        "pages":
            len(pdf.pages),

        "chunks":
            chunks_added,

        "class_name":
            class_name,

        "subject":
            subject

    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/api/health")
def health():

    return {

        "status":
            "ok",

        "chat_model":
            CHAT_MODEL,

        "embedding_model":
            EMBED_MODEL,

        "image_model":
            IMAGE_MODEL,

        "provider":
            "auto"

    }


# =========================================================
# LOCAL START
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        "main:app",

        host="0.0.0.0",

        port=8000,

        reload=False

    )