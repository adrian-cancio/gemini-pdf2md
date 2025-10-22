# -*- coding: utf--8 -*-

import os
import google.generativeai as genai
from dotenv import load_dotenv
import PyPDF2
from tqdm import tqdm
from typing import List

# --- CONFIGURACIÓN INICIAL ---
# -*- coding: utf-8 -*-

import os
import google.generativeai as genai
from dotenv import load_dotenv
import PyPDF2
from tqdm import tqdm
from typing import List, Optional


# --- INITIAL CONFIG ---

# Load API key from .env file
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Make sure you have a .env file with the key.")

# Configure Google SDK
genai.configure(api_key=API_KEY)

# Model parameters (adjust as needed)
generation_config = {
    "temperature": 0.1,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}
safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]

model = genai.GenerativeModel(
    model_name="gemini-2.5-flash-lite",
    generation_config=generation_config,
    safety_settings=safety_settings,
)


# --- HELPER FUNCTIONS ---


def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    """Extract all text from a PDF file.

    Returns the extracted text, or None on error.
    """
    print(f"📄 Extracting text from '{pdf_path}'...")
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text_parts: List[str] = []
            for page in tqdm(pdf_reader.pages, desc="Reading pages"):
                text_parts.append(page.extract_text() or "")
        full_text = "".join(text_parts)
        print("✅ Text extraction completed.")
        return full_text
    except FileNotFoundError:
        print(f"❌ Error: File not found at '{pdf_path}'")
        return None
    except Exception as e:
        print(f"❌ An error occurred while reading the PDF: {e}")
        return None


def split_text_into_chunks(text: str, chunk_size_chars: int = 15000) -> List[str]:
    """Split a long text into smaller chunks based on character count."""
    print(f"✂️  Splitting text into chunks of ~{chunk_size_chars} characters...")
    if not text:
        return []
    chunks = [text[i:i + chunk_size_chars] for i in range(0, len(text), chunk_size_chars)]
    print(f"✅ Text split into {len(chunks)} chunks.")
    return chunks


# --- MAIN LOGIC ---


def main() -> None:
    """Main workflow: parse CLI args, extract PDF text, convert chunks to Markdown via the model, and save output to out/ with timestamp."""
    import argparse
    from datetime import datetime
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Convert a PDF to Markdown using Google Generative AI.")
    parser.add_argument("input", help="Path to the PDF file to convert (.pdf only)")
    args = parser.parse_args()

    pdf_path = Path(args.input)
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        print("❌ Please provide a valid existing PDF file (.pdf).")
        return

    # Prepare output path
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = f"{pdf_path.stem}_{timestamp}.md"
    output_path = out_dir / output_name

    # 1. Extract text from PDF
    full_text = extract_text_from_pdf(str(pdf_path))
    if not full_text:
        return  # Exit if text couldn't be read

    # 2. Split the text into chunks
    text_chunks = split_text_into_chunks(full_text, chunk_size_chars=15000)

    # 3. Start a chat/session with the model using an initial prompt
    print("\n🚀 Starting conversion session with the Gemini model...")
    chat_session = model.start_chat()

    initial_prompt = """
    **Role:** You are an AI assistant specialized in converting text to Markdown format. We'll work interactively. Your sole task is to process the text chunks I provide one by one.

    **Working Rules:**
    1.  **Standby mode:** Wait for me to provide a chunk of text.
    2.  **Chunk processing:** When I give you a chunk, convert it to Markdown following these rules:
        *   **Exact text:** The text must be identical to the input I provide.
        *   **Markdown formatting:** Use headings (`#`, `##`), lists, bold (`**text**`) and italics (`*text*`).
        *   **Figure placeholders:** Insert `[INSERT FIGURE HERE: Title if available]` where appropriate.
    3.  **Confirmation and pause:** After processing each chunk, YOU MUST end your response ALWAYS with the exact phrase and add nothing else: `Chunk processing completed. I am ready for the next one.`

    **Immediate task:** Confirm you understood these instructions by replying only: "Understood. I am ready to process the first chunk."
    """

    response = chat_session.send_message(initial_prompt)
    print(f"🤖 Model says: {response.text.strip()}")

    # 4. Process each chunk in a loop
    print("\n🔄 Processing document chunks...")
    markdown_results: List[str] = []
    for chunk in tqdm(text_chunks, desc="Converting to Markdown"):
        response = chat_session.send_message(chunk)
        # Clean the response to keep only the Markdown
        cleaned_response = response.text.replace(
            "Chunk processing completed. I am ready for the next one.", ""
        ).strip()
        markdown_results.append(cleaned_response)

    # 5. Save final result
    print(f"\n💾 Saving the combined result to '{output_path}'...")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(markdown_results))

    print("\n✨ Process completed successfully! ✨")


if __name__ == "__main__":
    main()