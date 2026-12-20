/* ==========================================================================
    Name             : ARSHENOOR
    Registration No. : 23-NTU-CS-1018
    Section          : BSCS 7th A
    Course           : Machine Learning Lab
    Lab              : Lab 11  -  Home Task (RAG Activity)
    File             : script.js  -  calls the FastAPI endpoints with fetch()
   ========================================================================== */

// The id FastAPI gives back after a successful upload. Every /ask call
// sends it so the server knows which PDF index to search.
let docId = null;

const pdfFile      = document.getElementById("pdfFile");
const uploadBtn    = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");

const apiKey    = document.getElementById("apiKey");
const question  = document.getElementById("question");
const askBtn    = document.getElementById("askBtn");
const askStatus = document.getElementById("askStatus");

const answerCard  = document.getElementById("answerCard");
const answerBox   = document.getElementById("answer");
const contextCard = document.getElementById("contextCard");
const contextBox  = document.getElementById("context");


/* Show a message under a section. kind = ok | error | warn | loading */
function setStatus(element, kind, message) {
  element.className = "status " + kind;
  element.innerHTML = (kind === "loading" ? '<span class="spinner"></span>' : "")
                      + escapeHtml(message);
}

/* Never drop server text straight into innerHTML. */
function escapeHtml(text) {
  const d = document.createElement("div");
  d.textContent = text;
  return d.innerHTML;
}


/* ==========================================================================
    UPLOAD  ->  POST /upload
   ========================================================================== */
uploadBtn.addEventListener("click", async () => {
  const file = pdfFile.files[0];

  // --- error: no PDF chosen ---
  if (!file) {
    setStatus(uploadStatus, "warn", "No PDF selected. Choose a file first.");
    return;
  }

  // --- error: wrong file type ---
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    setStatus(uploadStatus, "error", "That is not a PDF. Please choose a .pdf file.");
    return;
  }

  const form = new FormData();
  form.append("file", file);

  uploadBtn.disabled = true;
  setStatus(uploadStatus, "loading", "Reading the PDF and building the index. This can take a moment...");

  try {
    const response = await fetch("/upload", { method: "POST", body: form });
    const data = await response.json();

    if (!response.ok) {
      setStatus(uploadStatus, "error", data.error || "Upload failed.");
      docId = null;
      return;
    }

    docId = data.doc_id;
    setStatus(uploadStatus, "ok",
      `PDF loaded. ${data.chunks} chunks indexed from ${data.pages} pages (${data.words} words).`);

  } catch (err) {
    // fetch() itself failed, so the server is probably not running
    setStatus(uploadStatus, "error",
      "Could not reach the server. Is uvicorn still running? " + err.message);
  } finally {
    uploadBtn.disabled = false;
  }
});


/* ==========================================================================
    ASK  ->  POST /ask
   ========================================================================== */
askBtn.addEventListener("click", async () => {

  // --- error: nothing uploaded yet ---
  if (!docId) {
    setStatus(askStatus, "warn", "Upload a PDF first.");
    return;
  }

  // --- error: empty question ---
  if (!question.value.trim()) {
    setStatus(askStatus, "warn", "Please type a question.");
    return;
  }

  // --- error: no API key ---
  if (!apiKey.value.trim()) {
    setStatus(askStatus, "warn", "Please enter your Gemini API key.");
    return;
  }

  const form = new FormData();
  form.append("doc_id", docId);
  form.append("question", question.value);
  form.append("api_key", apiKey.value);

  askBtn.disabled = true;
  answerCard.hidden = true;
  contextCard.hidden = true;
  setStatus(askStatus, "loading", "Searching the PDF and asking Gemini...");

  try {
    const response = await fetch("/ask", { method: "POST", body: form });
    const data = await response.json();

    // The retrieved chunks are shown even when Gemini fails, so the
    // retrieval half of the pipeline can still be checked.
    if (data.retrieved) {
      showContext(data.retrieved);
    }

    if (!response.ok) {
      setStatus(askStatus, "error", data.error || "Something went wrong.");
      return;
    }

    answerBox.textContent = data.answer;
    answerCard.hidden = false;
    setStatus(askStatus, "ok", "Done.");

  } catch (err) {
    setStatus(askStatus, "error",
      "Could not reach the server. Is uvicorn still running? " + err.message);
  } finally {
    askBtn.disabled = false;
  }
});


/* Draw the retrieved chunks, each labelled with its chunk number. */
function showContext(retrieved) {
  contextBox.innerHTML = "";

  retrieved.forEach((item, position) => {
    const box = document.createElement("div");
    box.className = "chunk";

    const head = document.createElement("div");
    head.className = "chunk-head";
    head.textContent =
      `Match ${position + 1} — chunk #${item.chunk_number} (distance ${item.distance})`;

    const body = document.createElement("p");
    body.className = "chunk-text";
    body.textContent = item.text;

    box.appendChild(head);
    box.appendChild(body);
    contextBox.appendChild(box);
  });

  contextCard.hidden = false;
}


/* Pressing Enter in the question box is the same as clicking Ask. */
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter") askBtn.click();
});
