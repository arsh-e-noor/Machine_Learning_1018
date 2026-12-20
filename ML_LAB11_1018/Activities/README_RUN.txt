Home Task - how to run
======================

1. Make a venv and activate it

   python -m venv venv
   venv\Scripts\activate          (Windows)
   source venv/bin/activate       (Mac or Linux)

2. Install the packages

   python -m pip install --default-timeout=200 --retries 10 fastapi uvicorn python-multipart pypdf sentence-transformers google-genai numpy

3. Start the server FROM INSIDE this Activities folder
   (the app serves static/index.html using a relative path)

   python -m uvicorn main:app --reload

4. Open http://127.0.0.1:8000 in the browser

5. Upload a PDF, paste your Gemini API key, type a question, click Ask

Stop the server with Ctrl + C.
The first run downloads the 90 MB embedding model once, then caches it.
