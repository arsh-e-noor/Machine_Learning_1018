# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 11  -  Home Task (RAG Activity)
# ============================================================================

import io
import uuid

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

app = FastAPI(title="RAG PDF Reader - ArsheNoor 23-NTU-CS-1018")

CHUNK_SIZE = 100      # words per chunk, same as the Streamlit lab
TOP_K = 3             # how many chunks to retrieve
GEMINI_MODEL = "gemini-3.1-flash-lite"

# ---------------------------------------------------------------------------
# The embedding model is loaded once when the server starts.
#
#  In Streamlit this was @st.cache_resource because the script reran on every
#  click. FastAPI does not rerun the file per request, so a plain module-level
#  variable does the same job: the 90 MB model is loaded once and every
#  request reuses it.
# ---------------------------------------------------------------------------
print("Loading the embedding model (first run downloads about 90 MB)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model ready.")

# Indexes for the PDFs uploaded so far, kept in memory.
# doc_id -> {"filename", "chunks", "embeddings"}
# This is cleared when the server restarts, which is fine for a lab.
INDEXES = {}


# ===========================================================================
#  ENDPOINT 1 : /upload
#
#  Takes the PDF, extracts its text, splits it into 100-word chunks, embeds
#  them, and keeps the result in memory under a new doc_id.
# ===========================================================================
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    # --- error handling: no file, or not a PDF ---
    if file is None or not file.filename:
        return JSONResponse(
            {"error": "No PDF uploaded. Please choose a file first."},
            status_code=400,
        )

    if not file.filename.lower().endswith(".pdf"):
        return JSONResponse(
            {"error": "That is not a PDF. Please upload a .pdf file."},
            status_code=400,
        )

    raw = await file.read()

    # --- read the text out of the PDF ---
    try:
        pdf = PdfReader(io.BytesIO(raw))
        text = " ".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as e:
        return JSONResponse(
            {"error": f"Could not read that PDF: {e}"},
            status_code=400,
        )

    # --- split into chunks of 100 words ---
    words = text.split()
    chunks = [" ".join(words[i:i + CHUNK_SIZE])
              for i in range(0, len(words), CHUNK_SIZE)]

    # --- error handling: a scanned PDF has no text layer ---
    if not chunks:
        return JSONResponse(
            {"error": "No readable text found. The PDF may be scanned images."},
            status_code=400,
        )

    # --- embed every chunk: one 384-number vector each ---
    embeddings = model.encode(chunks)

    doc_id = str(uuid.uuid4())
    INDEXES[doc_id] = {
        "filename": file.filename,
        "chunks": chunks,
        "embeddings": embeddings,
    }

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks": len(chunks),
        "words": len(words),
        "pages": len(pdf.pages),
    }


# ===========================================================================
#  ENDPOINT 2 : /ask
#
#  Embeds the question with the same model, finds the 3 closest chunks, and
#  sends them to Gemini as context.
# ===========================================================================
#  The three fields default to "" rather than being required. If they were
#  declared Form(...), FastAPI would reject an empty box with its own raw
#  validation error before any of the checks below could run, and the page
#  would show that instead of a readable message.
@app.post("/ask")
async def ask(doc_id: str = Form(""),
              question: str = Form(""),
              api_key: str = Form("")):

    # --- error handling: nothing uploaded yet ---
    if not doc_id or doc_id not in INDEXES:
        return JSONResponse(
            {"error": "No PDF uploaded yet. Upload a PDF before asking."},
            status_code=400,
        )

    # --- error handling: empty question ---
    if not question.strip():
        return JSONResponse(
            {"error": "Please type a question first."},
            status_code=400,
        )

    # --- error handling: missing key ---
    if not api_key.strip():
        return JSONResponse(
            {"error": "Please enter your Gemini API key."},
            status_code=400,
        )

    index = INDEXES[doc_id]
    chunks = index["chunks"]
    embeddings = index["embeddings"]

    # --- retrieve the TOP_K closest chunks ---
    q_vec = model.encode([question])
    distances = np.linalg.norm(embeddings - q_vec, axis=1)
    ids = np.argsort(distances)[:TOP_K]

    # The chunk number is sent along too, so the page can label each one.
    retrieved = [
        {
            "chunk_number": int(i) + 1,
            "distance": round(float(distances[i]), 4),
            "text": chunks[i],
        }
        for i in ids
    ]
    context = "\n\n".join(item["text"] for item in retrieved)

    # --- build the augmented prompt ---
    prompt = f"""Answer using only the context below.
If the answer is not there, say "Not found in PDF."

Context: {context}

Question: {question}"""

    # --- call Gemini ---
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        answer = response.text
    except Exception as e:
        # The context was retrieved successfully, so it is returned anyway.
        # That way a wrong key or a quota limit does not hide the retrieval.
        message = str(e)
        if "API key" in message or "API_KEY" in message or "401" in message:
            friendly = "That API key was not accepted. Check the key and try again."
        elif "429" in message or "quota" in message.lower():
            friendly = "Gemini rate limit reached. Wait a minute and try again."
        elif "NOT_FOUND" in message or "404" in message:
            friendly = f"The model '{GEMINI_MODEL}' was not found. Try another model name."
        else:
            friendly = f"Gemini error: {message}"

        return JSONResponse(
            {"error": friendly, "retrieved": retrieved},
            status_code=502,
        )

    return {
        "answer": answer,
        "retrieved": retrieved,
        "filename": index["filename"],
    }


# ===========================================================================
#  Serve the HTML, CSS and JavaScript interface
# ===========================================================================
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home():
    return FileResponse("static/index.html")
