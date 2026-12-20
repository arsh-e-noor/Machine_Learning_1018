# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 11  -  Class Work
# ============================================================================

# ---------------------------------------------------------------------------
# 1. Imports and page layout
# ---------------------------------------------------------------------------
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

st.title("RAG-Based PDF Reader")
st.caption("ArsheNoor | 23-NTU-CS-1018 | BSCS 7th A")

api_key = st.text_input("Enter Gemini API Key", type="password")
file = st.file_uploader("Upload PDF", type=["pdf"])


# ---------------------------------------------------------------------------
# 2. Load the embedding model
---------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


# ---------------------------------------------------------------------------
# 3. Read the PDF and build the chunks
# ---------------------------------------------------------------------------
@st.cache_resource
def build_index(name_and_size, _file):
    pdf = PdfReader(_file)
    text = " ".join(page.extract_text() or "" for page in pdf.pages)

    # Split into chunks of 100 words
    words = text.split()
    chunks = [" ".join(words[i:i + 100]) for i in range(0, len(words), 100)]

    if not chunks:
        return [], None

    embeddings = model.encode(chunks)
    return chunks, embeddings


# ---------------------------------------------------------------------------
# 4. Upload, question and button
# ---------------------------------------------------------------------------
if file:
    chunks, embeddings = build_index(file.name + str(file.size), file)

    if not chunks:
        st.warning("No readable text found. The PDF may be scanned images.")
        st.stop()

    st.success(f"PDF loaded. {len(chunks)} chunks indexed.")
    question = st.text_input("Ask a question from the PDF:")

    if st.button("Generate Answer"):
        if not api_key or not question:
            st.warning("Please enter the API key and a question.")
            st.stop()

        # -------------------------------------------------------------------
        # 5. Retrieve the top 3 chunks
        # -------------------------------------------------------------------
        q_vec = model.encode([question])
        distances = np.linalg.norm(embeddings - q_vec, axis=1)
        ids = np.argsort(distances)[:3]
        context = "\n\n".join(chunks[i] for i in ids)

        st.subheader("Retrieved Context")
        st.write(context)

        # -------------------------------------------------------------------
        # 6. Ask Gemini with the context
        # -------------------------------------------------------------------
        prompt = f"""Answer using only the context below.
If the answer is not there, say "Not found in PDF."

Context: {context}

Question: {question}"""

        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=prompt,
            )
            st.subheader("Generated Answer")
            st.write(response.text)
        except Exception as e:
            st.error(f"Gemini error: {e}")
