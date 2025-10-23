# -*- coding: utf-8 -*-

import os
import re
import json
import google.generativeai as genai
from dotenv import load_dotenv
import fitz  # PyMuPDF
from PIL import Image
from tqdm import tqdm
from typing import List, Optional, Dict, Tuple
from pathlib import Path
import io
import numpy as np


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

# Text model for markdown conversion
model = genai.GenerativeModel(
    model_name="gemini-2.5-flash-lite",
    generation_config=generation_config,
    safety_settings=safety_settings,
)

# Vision model for diagram detection
vision_config = {
    "temperature": 0.1,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 2048,
    "response_mime_type": "application/json",
}

vision_model = genai.GenerativeModel(
    model_name="gemini-2.5-flash",  # Supports vision
    generation_config=vision_config,
    safety_settings=safety_settings,
)


# --- HELPER FUNCTIONS ---


def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    """Extract all text from a PDF file using PyMuPDF.

    Returns the extracted text, or None on error.
    """
    print(f"📄 Extracting text from '{pdf_path}'...")
    try:
        pdf_document = fitz.open(pdf_path)
        text_parts: List[str] = []
        for page_num in tqdm(range(len(pdf_document)), desc="Reading pages"):
            page = pdf_document[page_num]
            text_parts.append(page.get_text() or "")
        pdf_document.close()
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


def parse_figure_references(markdown_text: str) -> List[dict]:
    """Parse markdown to find all figure references.

    Args:
        markdown_text: The markdown text with image references

    Returns:
        List of dicts with 'number', 'description', and 'text_context'
    """
    # Pattern to match image references like ![alt text](img/figure_XXXX.ext)
    pattern = r'!\[([^\]]*)\]\(img/figure_(\d{4})\.\w+\)'

    figures = []
    matches = re.finditer(pattern, markdown_text)

    for match in matches:
        description = match.group(1)
        fig_number = int(match.group(2))

        # Get surrounding text for context (100 chars before and after)
        start = max(0, match.start() - 100)
        end = min(len(markdown_text), match.end() + 100)
        context = markdown_text[start:end]

        figures.append({
            'number': fig_number,
            'description': description,
            'context': context,
            'match_pos': match.start()
        })

    return figures


def estimate_page_for_figure(markdown_text: str, figure_match_pos: int, total_pages: int) -> int:
    """Estimate which page a figure is on based on its position in the markdown.

    Args:
        markdown_text: Full markdown text
        figure_match_pos: Position of the figure reference in the text
        total_pages: Total number of pages in the PDF

    Returns:
        Estimated page number (0-indexed)
    """
    # Simple heuristic: figure position / total text length * total pages
    text_ratio = figure_match_pos / len(markdown_text) if len(markdown_text) > 0 else 0
    estimated_page = int(text_ratio * total_pages)
    return min(estimated_page, total_pages - 1)


def detect_diagram_with_vision(page_image: Image.Image, figure_description: str,
                                page_num: int, debug: bool = True) -> Optional[Dict]:
    """Use Gemini Vision to detect and locate a diagram in a page image.

    Args:
        page_image: PIL Image of the page
        figure_description: Description of the figure to find
        page_num: Page number for debugging
        debug: Print debug info

    Returns:
        Dict with 'found', 'type', 'bbox_percent' or None if error
    """
    try:
        # Resize image if too large (to save tokens)
        max_size = 1024
        if max(page_image.size) > max_size:
            ratio = max_size / max(page_image.size)
            new_size = (int(page_image.width * ratio), int(page_image.height * ratio))
            page_image = page_image.resize(new_size, Image.Resampling.LANCZOS)

        prompt = f"""Analyze this image of an academic PDF page.

I'm looking for a diagram or figure that matches this description: "{figure_description}"

IMPORTANT:
- Look ONLY for diagrams, charts, technical figures, or significant illustrations
- COMPLETELY EXCLUDE: institutional logos, headers, footers, pure text blocks, decorative elements
- If there are multiple diagrams, choose the one that best matches the description

If you find the relevant diagram, respond in JSON format:
{{
    "found": true,
    "type": "brief description of type (e.g.: triangle, box diagram, concentric circles, flow chart)",
    "confidence": "high/medium/low",
    "bbox_percent": {{
        "x": percentage_from_left (0-100),
        "y": percentage_from_top (0-100),
        "width": percentage_width (0-100),
        "height": percentage_height (0-100)
    }}
}}

If you DON'T find any relevant diagram (only text, logos, or decorations):
{{
    "found": false,
    "reason": "brief explanation"
}}

Respond ONLY with valid JSON, no additional text."""

        # Send to Gemini Vision
        response = vision_model.generate_content([prompt, page_image])
        result_text = response.text.strip()

        # Parse JSON response
        # Remove markdown code blocks if present
        if result_text.startswith("```"):
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
            result_text = result_text.strip()

        result = json.loads(result_text)

        if debug:
            if result.get("found"):
                tqdm.write(f"         Page {page_num + 1}: ✓ Found: {result.get('type', 'unknown')}")
            else:
                tqdm.write(f"         Page {page_num + 1}: ✗ Not found")

        return result

    except Exception as e:
        if debug:
            tqdm.write(f"         ✗ Error: {str(e)[:50]}")
        return None


def find_and_extract_figure(pdf_document, page_num: int, figure_num: int,
                            figure_description: str, output_img_dir: Path,
                            search_radius: int = 2, debug: bool = True) -> Optional[str]:
    """Find and extract a figure using Gemini Vision AI.

    Args:
        pdf_document: PyMuPDF document
        page_num: Estimated page number (0-indexed)
        figure_num: Figure number for filename
        figure_description: Description of the figure to find
        output_img_dir: Directory to save images
        search_radius: Number of pages to search before/after
        debug: Print debug information

    Returns:
        File extension of saved image, or None if not found
    """
    # Search in page_num and nearby pages
    start_page = max(0, page_num - search_radius)
    end_page = min(len(pdf_document), page_num + search_radius + 1)

    best_match = None
    best_score = 0

    for page_idx in range(start_page, end_page):
        page = pdf_document[page_idx]

        # Render page as image for vision analysis
        mat = fitz.Matrix(2.0, 2.0)  # 2x resolution for better detection
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        page_image = Image.open(io.BytesIO(img_data))

        # Use Gemini Vision to detect diagram
        vision_result = detect_diagram_with_vision(page_image, figure_description, page_idx, debug)

        if not vision_result or not vision_result.get("found"):
            continue

        # Calculate score based on confidence and page proximity
        confidence_scores = {"high": 100, "medium": 50, "low": 25}
        confidence = vision_result.get("confidence", "medium")
        page_distance = abs(page_idx - page_num)

        score = confidence_scores.get(confidence, 50) - (page_distance * 10)

        if score > best_score:
            best_score = score
            best_match = {
                'page_idx': page_idx,
                'page_image': page_image,
                'vision_result': vision_result,
                'page': page
            }

    if not best_match:
        if debug:
            tqdm.write(f"      ⚠️  No diagram found with Vision AI")
        return None

    # Extract the diagram based on Vision AI bounding box
    bbox_percent = best_match['vision_result'].get('bbox_percent', {})
    page_image = best_match['page_image']

    if bbox_percent:
        # Convert percentage to pixels
        img_width, img_height = page_image.size
        x = int(bbox_percent['x'] * img_width / 100)
        y = int(bbox_percent['y'] * img_height / 100)
        width = int(bbox_percent['width'] * img_width / 100)
        height = int(bbox_percent['height'] * img_height / 100)

        # Add margin (10% on each side)
        margin = int(min(width, height) * 0.10)
        x = max(0, x - margin)
        y = max(0, y - margin)
        width = min(img_width - x, width + 2 * margin)
        height = min(img_height - y, height + 2 * margin)

        # Crop the image
        cropped = page_image.crop((x, y, x + width, y + height))
    else:
        # Use full page if no bbox provided
        cropped = page_image

    # Save the diagram
    image_filename = f"figure_{figure_num:04d}.png"
    image_path = output_img_dir / image_filename
    cropped.save(str(image_path), "PNG")

    if debug:
        diagram_type = best_match['vision_result'].get('type', 'unknown')
        tqdm.write(f"      ✓ Extracted from page {best_match['page_idx'] + 1}: {diagram_type}")
        if bbox_percent:
            tqdm.write(f"         Crop: {width}x{height} at ({x}, {y})")

    return "png"


def detect_diagram_regions(page) -> List[tuple]:
    """Detect regions in a page that likely contain diagrams/figures.

    This function analyzes vector graphics to find complex diagrams,
    filtering out simple decorative elements and text boxes.

    Args:
        page: PyMuPDF page object

    Returns:
        List of rectangles (x0, y0, x1, y1) containing diagram regions
    """
    diagram_regions = []

    # Get all drawings (vector graphics) on the page
    drawings = page.get_drawings()

    if not drawings:
        return diagram_regions

    page_rect = page.rect
    page_area = page_rect.width * page_rect.height

    # Strategy: group nearby drawings and analyze complexity
    margin = 20  # Margin around detected regions

    # Collect all drawing bboxes with their properties
    drawing_elements = []
    for drawing in drawings:
        if "rect" in drawing:
            rect = drawing["rect"]
            area = (rect[2] - rect[0]) * (rect[3] - rect[1])
            # Only consider elements with some substance
            if area > 50:
                drawing_elements.append({
                    'rect': rect,
                    'area': area,
                    'type': drawing.get('type', 'unknown')
                })

    if not drawing_elements:
        return diagram_regions

    # Cluster drawings that are close together
    def cluster_drawings(elements, distance_threshold=50):
        """Group drawings that are spatially close."""
        if not elements:
            return []

        clusters = []
        used = set()

        for i, elem1 in enumerate(elements):
            if i in used:
                continue

            cluster = [i]
            used.add(i)
            rect1 = elem1['rect']

            # Find all nearby elements
            changed = True
            while changed:
                changed = False
                current_bbox = list(rect1)

                # Expand bbox to include all current cluster members
                for idx in cluster:
                    r = elements[idx]['rect']
                    current_bbox[0] = min(current_bbox[0], r[0])
                    current_bbox[1] = min(current_bbox[1], r[1])
                    current_bbox[2] = max(current_bbox[2], r[2])
                    current_bbox[3] = max(current_bbox[3], r[3])

                # Look for elements near the current cluster
                for j, elem2 in enumerate(elements):
                    if j in used:
                        continue

                    rect2 = elem2['rect']

                    # Check if rect2 is close to current cluster bbox
                    horizontal_gap = max(0, rect2[0] - current_bbox[2], current_bbox[0] - rect2[2])
                    vertical_gap = max(0, rect2[1] - current_bbox[3], current_bbox[1] - rect2[3])

                    if horizontal_gap < distance_threshold and vertical_gap < distance_threshold:
                        cluster.append(j)
                        used.add(j)
                        changed = True

            clusters.append(cluster)

        return clusters

    clusters = cluster_drawings(drawing_elements)

    # Analyze each cluster to determine if it's a significant diagram
    for cluster_indices in clusters:
        # Very relaxed: accept even single elements if they're substantial
        if len(cluster_indices) < 1:
            continue

        # Calculate bounding box for cluster
        cluster_rects = [drawing_elements[i]['rect'] for i in cluster_indices]
        bbox = [
            min(r[0] for r in cluster_rects),
            min(r[1] for r in cluster_rects),
            max(r[2] for r in cluster_rects),
            max(r[3] for r in cluster_rects)
        ]

        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height

        # Very relaxed criteria
        # 1. Minimum area: at least 0.3% of page (very small threshold)
        min_area = page_area * 0.003
        if area < min_area:
            continue

        # 2. Not the entire page
        if area > page_area * 0.8:
            continue

        # 3. Very relaxed aspect ratio
        aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 0
        if aspect_ratio > 20:  # Only reject extreme lines
            continue

        # 4. Minimum size - smaller threshold
        if width < 60 or height < 60:
            continue

        # Add margin and clip to page bounds
        x0 = max(0, bbox[0] - margin)
        y0 = max(0, bbox[1] - margin)
        x1 = min(page_rect.width, bbox[2] + margin)
        y1 = min(page_rect.height, bbox[3] + margin)

        diagram_regions.append((x0, y0, x1, y1))

    return diagram_regions


def update_markdown_extensions(markdown_text: str, figure_extensions: dict) -> str:
    """Update figure extensions in markdown based on actually extracted files.

    Args:
        markdown_text: Markdown with figure references
        figure_extensions: Dict mapping figure number to actual extension

    Returns:
        Updated markdown text
    """
    def replacer(match):
        alt_text = match.group(1)
        fig_num = int(match.group(2))
        # Use actual extension or default to png
        ext = figure_extensions.get(fig_num, 'png')
        return f'![{alt_text}](img/figure_{fig_num:04d}.{ext})'

    pattern = r'!\[([^\]]*)\]\(img/figure_(\d{4})\.\w+\)'
    return re.sub(pattern, replacer, markdown_text)


# --- MAIN LOGIC ---


def main() -> None:
    """Main workflow: parse CLI args, extract PDF text, convert chunks to Markdown via the model, and save output to out/ with timestamp."""
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(description="Convert a PDF to Markdown using Google Generative AI.")
    parser.add_argument("input", help="Path to the PDF file to convert (.pdf only)")
    args = parser.parse_args()

    pdf_path = Path(args.input)
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        print("❌ Please provide a valid existing PDF file (.pdf).")
        return

    # Prepare output directory structure
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conversion_folder_name = f"{pdf_path.stem}_{timestamp}"
    conversion_dir = out_dir / conversion_folder_name
    conversion_dir.mkdir(exist_ok=True)

    # Create img subdirectory
    img_dir = conversion_dir / "img"

    # Output markdown file path
    output_name = f"{conversion_folder_name}.md"
    output_path = conversion_dir / output_name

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
        *   **Figure placeholders:** When you encounter a figure, chart, image, or diagram reference, insert a placeholder in the format: `![descriptive alt text](img/figure_XXXX.png)` where:
            - XXXX is a sequential number with 4 digits starting from 0001 (0001, 0002, 0003, etc.)
            - The alt text MUST be a meaningful description in the SAME LANGUAGE as the document text, describing what the figure shows (e.g., if the document is in Spanish and shows a network diagram, use "Diagrama de arquitectura de red" not "Network architecture diagram")
            - Use the figure's caption/title if available, or create a brief descriptive text based on the context
            - Increment the number for each new figure throughout the entire document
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

    # 5. Combine all markdown chunks
    combined_markdown = "\n\n".join(markdown_results)

    # 6. Parse figure references from the generated markdown
    print("\n🔍 Searching for figure references in the markdown...")
    figures = parse_figure_references(combined_markdown)
    print(f"   Found {len(figures)} figure reference(s)")

    # 7. Extract each referenced figure from the PDF
    if figures:
        print("\n🖼️  Extracting figures from PDF...")
        img_dir.mkdir(parents=True, exist_ok=True)

        # Open PDF for figure extraction
        pdf_document = fitz.open(str(pdf_path))
        total_pages = len(pdf_document)
        figure_extensions = {}

        for fig in tqdm(figures, desc="Extracting figures", unit="fig"):
            fig_num = fig['number']
            description = fig['description']

            # Estimate which page this figure is on
            estimated_page = estimate_page_for_figure(combined_markdown, fig['match_pos'], total_pages)

            tqdm.write(f"\n   Figure {fig_num}: '{description}'")
            tqdm.write(f"      Estimated page: {estimated_page + 1}")

            # Try to find and extract the figure
            ext = find_and_extract_figure(pdf_document, estimated_page, fig_num, description, img_dir, debug=True)

            if ext:
                figure_extensions[fig_num] = ext
                tqdm.write(f"      ✅ Saved as figure_{fig_num:04d}.{ext}")
            else:
                tqdm.write(f"      ❌ Could not extract figure")

        pdf_document.close()

        # 8. Update markdown with actual extensions
        print("\n🔧 Updating figure extensions in markdown...")
        combined_markdown = update_markdown_extensions(combined_markdown, figure_extensions)

    # 9. Save final result
    print(f"\n💾 Saving the result to '{output_path}'...")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(combined_markdown)

    print("\n✨ Process completed successfully! ✨")
    if figures:
        print(f"   📊 Processed {len(figures)} figure(s)")
        print(f"   ✅ Successfully extracted {len(figure_extensions)} figure(s)")


if __name__ == "__main__":
    main()