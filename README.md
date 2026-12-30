# AI Lost Object Recovery System

A beginner-friendly portfolio project built with Python and Streamlit.

## What it does
The app helps search for a lost object in video footage that you are authorized to review. It analyzes video frames, detects objects, and shows possible matches for a person to check.

**Important:** It finds visual similarities. It cannot prove that a result is the exact lost item. Use only video footage you have permission to review.

## Main technologies
- Python
- Streamlit
- OpenCV
- YOLO object detection
- CLIP image embeddings
- FAISS similarity search
- SQLite

## Project files
- `app.py` — starts the Streamlit application.
- `config.py` — project settings.
- `requirements.txt` — Python libraries needed.
- `src/` — detection, video processing, matching, and result-handling code.
- `.gitignore` — prevents temporary/private files from being uploaded.

## Run locally
1. Install Python 3.11 or newer.
2. Open a terminal in this project folder.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open the local address shown in the terminal (usually `http://localhost:8501`).

The first run may download AI model files and can take time. Performance depends on your computer.

## Current status and limitations
This is a working prototype, not a production security system. Some AI model downloads and real-world video cases may need additional testing. Small objects, poor lighting, and camera angles can affect results.

## Future improvements
- Add sample demo footage.
- Improve matching accuracy.
- Add more automated tests.
- Deploy a public demo using safe sample data only.
