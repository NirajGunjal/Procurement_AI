import os
import json
import re
import base64
import requests
import time
from io import BytesIO
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import fitz  # PyMuPDF
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi.middleware.cors import CORSMiddleware

# Load environment variables
load_dotenv()

# =============================
# Configuration
# =============================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "192.168.1.97")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen2.5vl:latest")

# Use stable model for analysis
LLAMA_MODEL_NAME = os.getenv("LLAMA_MODEL_NAME", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")

app = FastAPI(title="AI Procurement Assistant API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Use specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database configuration
DB_HOST = os.getenv("DB_HOST", "192.168.1.14")
DB_PORT = int(os.getenv("DB_PORT", 5432))
DB_NAME = "Vendor_managment_System"
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "root")

DEFAULT_TIMEOUT = 240



# =============================
# Utilities
# =============================
def ensure_png_rgb(img: Image.Image) -> Image.Image:
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    return img

def image_to_base64(pil_image: Image.Image) -> str:
    pil_image = ensure_png_rgb(pil_image)
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def http_post_json(url: str, payload: dict, label: str, timeout: int = DEFAULT_TIMEOUT, max_retries=3) -> tuple:
    is_groq = "groq.com" in url
    headers = {"Content-Type": "application/json"}
    if is_groq and GROQ_API_KEY:
        headers["Authorization"] = f"Bearer {GROQ_API_KEY}"

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "") if is_groq else \
                     data.get("message", {}).get("content", "") if "message" in data else ""
            return content.strip(), resp.text, True
        except requests.exceptions.HTTPError as e:
            status_code = resp.status_code
            if is_groq:
                if status_code == 429:
                    retry_after = 10
                    error_data = resp.json().get("error", {})
                    message = error_data.get("message", "")
                    if "Please try again in" in message:
                        try:
                            retry_after = float(message.split("again in ")[1].split("s")[0]) + 1
                        except: pass
                    if attempt < max_retries:
                        time.sleep(retry_after)
                        continue
                elif status_code == 500 and attempt < max_retries:
                    time.sleep(5 + attempt * 3)
                    continue
            raise HTTPException(status_code=500, detail=f"{label} failed: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"{label} error: {str(e)}")
    raise HTTPException(status_code=500, detail=f"{label} failed after retries")

def try_parse_json(text: str) -> Optional[dict]:
    if not text: return None
    candidates = [text.strip()]
    fenced = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend([blk.strip() for blk in fenced])
    if "{" in text and "}" in text:
        start, end = text.find("{"), text.rfind("}")
        if start < end: candidates.append(text[start:end+1].strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict): return obj
        except: continue
    return None

# =============================
# PDF → PIL pages
# =============================
def pdf_bytes_to_pil_pages(pdf_bytes: bytes, dpi: int = 300) -> List[Image.Image]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages.append(img)
    return pages

# =============================
# OCR with Qwen-VL (Local)
# =============================
def extract_text_with_qwen_vl(image: Image.Image) -> str:
    """Use local Qwen-VL model via Ollama for OCR."""
    image_b64 = image_to_base64(image)
    prompt = "Transcribe all text in this image exactly as it appears. Include tables, numbers, formatting. Output only raw text."

    payload = {
        "model": QWEN_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64]
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 2048
        }
    }

    try:
        resp = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Empty response from Qwen-VL")
        return content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qwen-VL OCR failed: {str(e)}")

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    mime = filename.lower()
    text = ""
    if mime.endswith(".pdf"):
        pages = pdf_bytes_to_pil_pages(file_bytes, dpi=300)
        ocr_texts = []
        for p in pages:
            t = extract_text_with_qwen_vl(p)
            if t: ocr_texts.append(t)
        text = "\n".join(ocr_texts).strip()
    else:
        img = Image.open(BytesIO(file_bytes))
        text = extract_text_with_qwen_vl(img).strip()
    return text

# =============================
# Database Functions
# =============================
def get_valid_categories() -> List[str]:
    """Fetch the list of valid categories from the database."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASS
        )
        cur = conn.cursor(cursor_factory=RealDictCursor)
        query = "SELECT name FROM categories"
        cur.execute(query)
        results = cur.fetchall()
        cur.close()
        return [row['name'] for row in results]
    except Exception as e:
        print(f"DB error fetching categories: {e}")
        return [
            "Painter", "Electrician", "Furniture", "Air Conditioning (AC)", "Plumber",
            "Landscaping", "Interior Designer", "Carpenter", "Cleaning Services", "Roofing",
            "Security Systems", "Tiling", "Masonry", "Moving Services", "Window & Door Installations",
            "Pest Control", "Glass & Mirror Services", "General Contractors",
            "HVAC (Heating, Ventilation, Air Conditioning)", "Pool Services"
        ]  # Fallback
    finally:
        if conn:
            conn.close()

def get_vendors_by_category(category: str) -> List[Dict[str, Any]]:
    """Fetch vendors for a given category from the database."""
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASS
        )
        cur = conn.cursor(cursor_factory=RealDictCursor)
        query = """
        SELECT 
            vc.vendor_id,
            vc.contact_name AS vendor_name,
            vc.email,
            vc.phone,
            vc.score,
            vc.vendor_grade AS grade,
            vc.scorecard_notes AS notes
        FROM vendor_contact_view vc
        WHERE LOWER(vc.category_name) = LOWER(%s) AND vc.is_primary = TRUE
        LIMIT 10
        """
        cur.execute(query, (category,))
        results = cur.fetchall()
        cur.close()
        return results
    except Exception as e:
        print(f"DB error fetching vendors: {e}")
        return []
    finally:
        if conn:
            conn.close()

# =============================
# Generate RFQ in Key-Value Format with Category and Vendors from DB
# =============================
def generate_rfq(requirements_text: str) -> Dict[str, Any]:
    # List of valid categories from the database
    valid_categories = get_valid_categories()
    
    prompt = f"""
Generate a professional Request for Quotation (RFQ) based on requirements in key-value format.

### REQUIREMENTS:
{requirements_text}

### INSTRUCTIONS:
- Determine the main category of the procurement from the following list only: {', '.join(valid_categories)}.
- If no clear match is found, select the most relevant category or default to '{valid_categories[0]}'.
- For the RFQ, extract and structure key details into a dictionary with these keys: introduction, product_specs, delivery, payment_terms, deadline, evaluation_criteria.
- Use formal business language for the values.
- Output STRICTLY as JSON:
{{
  "category": "string",
  "rfq_data": {{
    "introduction": "text",
    "product_specs": "text",
    "delivery": "text",
    "payment_terms": "text",
    "deadline": "text",
    "evaluation_criteria": "text"
  }}
}}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0.3,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "RFQ Generation")
    if not ok:
        raise HTTPException(status_code=500, detail="RFQ generation failed")

    obj = try_parse_json(content)
    if not obj or "category" not in obj or "rfq_data" not in obj:
        raise HTTPException(status_code=500, detail=f"JSON parsing failed. Raw: {content[:500]}...")

    # Ensure the category is one of the valid categories
    selected_category = obj["category"]
    if selected_category not in valid_categories:
        selected_category = valid_categories[0]  # Default to first category (Painter)
        print(f"Warning: AI selected invalid category '{obj['category']}'. Defaulting to '{selected_category}'.")

    # Fetch vendors from DB based on the selected category
    vendors = get_vendors_by_category(selected_category)
    obj["category"] = selected_category
    obj["vendors"] = vendors  # List of dicts with vendor_id, vendor_name, email, phone, score, grade, notes

    return obj

# =============================
# Pydantic Models
# =============================
class FileUrlRequest(BaseModel):
    file_url: str

# =============================
# Helper: Download file from URL
# =============================
def download_file_from_url(url: str) -> bytes:
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download file from URL: {url}. Error: {str(e)}")

# =============================
# API Endpoint
# =============================
@app.post("/generate-rfq-from-document")
async def generate_rfq_from_document(request: FileUrlRequest):
    """
    Upload a document URL, extract text using OCR, generate RFQ in key-value format, determine category, and fetch vendors from DB.
    """
    try:
        file_bytes = download_file_from_url(request.file_url)
        filename = request.file_url.split("/")[-1] if "/" in request.file_url else "requirements.pdf"
        extracted_text = extract_text_from_file(file_bytes, filename)
        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="Failed to extract text from file")
        
        rfq_result = generate_rfq(extracted_text)
        return rfq_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Process failed: {str(e)}")

@app.get("/")
def root():
    return {"message": "AI Procurement Assistant API is running. Visit /docs for interactive documentation."}