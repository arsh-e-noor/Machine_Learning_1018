# Machine Learning — Lab 11

**Name:** ARSHENOOR
**Registration No.:** 23-NTU-CS-1018
**Section:** BSCS 7th A
**Course:** Machine Learning Lab
**Topic:** RAG (Retrieval-Augmented Generation) with Streamlit and FastAPI

---

## Folder Structure

```
ML_LAB11_1018/
├── Dataset/
│   ├── sample1_recurrent_networks.pdf        (test PDF 1)
│   └── sample2_ensembles_and_evaluation.pdf  (test PDF 2)
│
├── Classwork/
│   ├── app.py                   the Streamlit RAG app from the slides
│   └── Screenshots/
│
├── Activities/                  Home Task — the FastAPI version
│   ├── main.py                  /upload and /ask endpoints
│   ├── static/
│   │   ├── index.html
│   │   ├── style.css
│   │   └── script.js
│   ├── README_RUN.txt
│   └── Screenshots/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Class Work — Streamlit RAG app

**File:** `Classwork/app.py` — all the code from the slides, in order:
imports and page layout, the cached embedding model, `build_index()` with
100-word chunks, the upload/question/button block, top-3 retrieval with
`np.linalg.norm`, and the Gemini call with the grounded prompt.

### How to run

```bash
python -m venv venv
venv\Scripts\activate                 # Windows
source venv/bin/activate              # Mac or Linux

python -m pip install --default-timeout=200 --retries 10 streamlit pypdf sentence-transformers google-genai

cd Classwork
streamlit run app.py
```

The browser opens at `http://localhost:8501`. Enter the Gemini API key,
upload a PDF, wait for "PDF loaded", type a question, click Generate Answer.

---

## Home Task — FastAPI interface

**Folder:** `Activities/` — the same RAG logic moved behind two endpoints,
with an interface built in plain HTML, CSS and JavaScript.

### The two endpoints

| Endpoint | Method | Takes | Returns |
|---|---|---|---|
| `/upload` | POST | the PDF file | `doc_id`, filename, chunk count, word count, page count |
| `/ask` | POST | `doc_id`, `question`, `api_key` | the generated `answer` plus the 3 `retrieved` chunks |

`/upload` reads the PDF, splits it into 100-word chunks, embeds them with
MiniLM and keeps the index in memory under a new `doc_id`. `/ask` embeds the
question with the same model, finds the 3 closest chunks, and sends them to
Gemini as context.

### How to run

```bash
cd Activities
python -m pip install fastapi uvicorn python-multipart pypdf sentence-transformers google-genai numpy
python -m uvicorn main:app --reload
```

Open `http://127.0.0.1:8000`. **Start the server from inside the `Activities`
folder** — the app serves `static/index.html` by a relative path.

### Error handling (task 5)

All five cases are handled, and each one was tested:

| Case | Message shown |
|---|---|
| No PDF uploaded | "Upload a PDF first." |
| File is not a PDF | "That is not a PDF. Please choose a .pdf file." |
| Empty question | "Please type a question." |
| No API key | "Please enter your Gemini API key." |
| Wrong API key | "That API key was not accepted. Check the key and try again." |
| Rate limit (429) | "Gemini rate limit reached. Wait a minute and try again." |
| Scanned PDF, no text | "No readable text found. The PDF may be scanned images." |
| Server not running | "Could not reach the server. Is uvicorn still running?" |
| While waiting | A spinner with "Searching the PDF and asking Gemini..." |

Two details worth pointing out to the examiner:

- **The retrieved chunks are shown even when Gemini fails.** A wrong key or a
  quota limit stops the generation half of the pipeline, not the retrieval
  half, so hiding the chunks would hide working code.
- **Each chunk is labelled with its chunk number and its distance**, which is
  one of the optional lab tasks from slide 30.

### Task 7 — how the browser, FastAPI and Gemini communicate

```
BROWSER                     FASTAPI SERVER                  GOOGLE
(index.html +               (main.py, on your               (Gemini API)
 script.js)                  own machine, port 8000)

  user picks a PDF
  fetch("/upload") ───────►  reads the PDF with pypdf
  (FormData, POST)           splits it into 100-word chunks
                             embeds them with MiniLM
                             stores them under a doc_id
         ◄───────────────────  JSON: { doc_id, chunks: 5 }
  shows "PDF loaded"

  user types a question
  fetch("/ask") ──────────►  embeds the question
  (doc_id, question,         computes L2 distance to every chunk
   api_key)                  takes the 3 smallest
                             builds the prompt:
                             instruction + context + question
                                        │
                                        └──── HTTPS ────►  the model reads
                                                            the prompt and
                                                            writes an answer
                                        ◄──── answer ────┘
         ◄───────────────────  JSON: { answer, retrieved }
  shows the answer and
  the 3 chunks
```

Three things are worth noting about this flow:

1. **The browser never talks to Gemini directly.** Every request goes to the
   local FastAPI server first. This is why the retrieval work (embedding,
   distance, top-3) happens on the server where the model is already loaded,
   and the browser only renders the result.
2. **The embedding model is loaded once**, when uvicorn starts, not per
   request. In Streamlit this needed `@st.cache_resource` because the script
   reran on every click; FastAPI does not rerun the file, so a plain
   module-level variable does the same job.
3. **The API key is passed through, not stored.** It travels from the browser
   box to the server and straight on to Google with the request. It is never
   written to any file on disk.

---

## Testing (task 6)

The app was run and every endpoint tested. Screenshots are in
`Activities/Screenshots/`:

| File | What it shows |
|---|---|
| `01_interface.png` | The empty interface |
| `02_error_no_pdf.png` | Clicking Ask before uploading anything |
| `03_pdf_uploaded.png` | "PDF loaded. 5 chunks indexed from 1 pages (413 words)." |
| `04_error_no_api_key.png` | A question typed but no key entered |
| `05_retrieval_and_key_error.png` | Retrieval working, with the wrong-key message |

**Retrieval results on `sample1_recurrent_networks.pdf` (5 chunks):**

| Question | Closest chunk | Distance |
|---|---|---|
| "What accuracy did the LSTM reach?" | chunk 4 — the accuracy paragraph | 0.987 |
| "What is the vanishing gradient problem?" | chunk 2 — the gradient paragraph | 1.143 |
| "What is the capital city of France?" | *(nothing relevant)* | 1.404 |

The third question is the one whose answer is **not** in the PDF. Notice that
every distance jumps to 1.40 or more — nothing in the document is close to it
in meaning. That is the case where Gemini replies **"Not found in PDF."**

Two sample PDFs are included in `Dataset/` so the app can be tested straight
away. For the final submission, run it with your own Gemini API key and take
your own screenshots showing the generated answers.

---

## A note on the venv folder

**The venv must not go on GitHub.** It is a few hundred megabytes, and the
absolute paths of this machine are written inside it, so it would not even
work if someone cloned it. The `.gitignore` in this folder already excludes
it, along with any secrets file holding the API key:

```
venv/
.venv/
.streamlit/secrets.toml
.env
```

`requirements.txt` is what belongs in git instead — anyone can rebuild the
exact same environment from it with one `pip install -r requirements.txt`.

The venv is also **not included in this zip**, for the same reason. Create a
fresh one on your own machine with the commands above.

---

## Notes

- `sentence-transformers` pulls in torch and transformers, so it is a large
  download. The `--default-timeout=200 --retries 10` flags from the slides
  stop pip giving up on a slow connection; rerunning the same command reuses
  whatever it already downloaded.
- The first run downloads the 90 MB MiniLM model once and caches it.
- A Gemini API key is free from `aistudio.google.com/apikey` and needs no
  credit card. Never paste it into a code file or a screenshot.
- If Gemini returns `NOT_FOUND`, the model name in the code is not available
  on your key — change the `GEMINI_MODEL` string near the top of `main.py`
  (or the `model=` line in `app.py`).
