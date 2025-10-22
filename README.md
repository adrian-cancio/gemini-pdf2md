# pdf-to-markdown

Script that extracts text from a PDF and converts it to Markdown using the Google Generative AI SDK.

Current status
- The main script is `procesar_pdf.py`.
- Requirements: an active virtual environment, dependencies installed from `requirements.txt`, and a `.env` file containing `GOOGLE_API_KEY`.

Installation and usage (PowerShell on Windows)

1) Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3) Create a `.env` file in the project root (do not commit this file):

```
GOOGLE_API_KEY=your_api_key_here
```

4) Run the script by passing the PDF file as an argument. The script only accepts `.pdf` files. Output will be saved in the `out/` folder with the name `<input_stem>_YYYYMMDD_HHMMSS.md`:

```powershell
python procesar_pdf.py path\to\your_file.pdf
```

Notes and recommendations
- This project currently uses the `google-generativeai` library (legacy SDK exposing `google.generativeai`).
- Google provides a newer SDK (`google-genai`) with a different API; if you want to migrate, I can help update the script.
- Make sure to select the `.venv` interpreter in VS Code so Pylance detects installed dependencies.

Important files
- `procesar_pdf.py` — main script.
- `requirements.txt` — project dependencies.
- `.gitignore` — ignores `.venv` and `.env` among other files.

Security
- Do not share your `GOOGLE_API_KEY`. `.env` is included in `.gitignore` by default.

Would you like me to run the script now (if you have the PDF available) or migrate the code to the new `google-genai` SDK?