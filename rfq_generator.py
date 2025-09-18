import os
import json
import re
import base64
import requests
import time
from io import BytesIO
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from PIL import Image
from typing import List
import fitz  # PyMuPDF
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================
# Configuration
# =============================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "192.168.1.97")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen2.5vl:latest")

PRIMARY_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
FALLBACK_MODEL = "llama-3.3-70b-versatile"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")

DEFAULT_TIMEOUT = 60

app = FastAPI(title="RFQ Generator API", version="1.0")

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

def http_post_json_with_fallback(url: str, payload: dict, label: str, timeout: int = DEFAULT_TIMEOUT, max_retries=3) -> tuple:
    headers = {"Content-Type": "application/json"}
    if GROQ_API_KEY:
        headers["Authorization"] = f"Bearer {GROQ_API_KEY}"

    for attempt in range(max_retries + 1):
        try:
            payload["model"] = PRIMARY_MODEL
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            return content.strip(), resp.text, True
        except Exception as e:
            if attempt < max_retries:
                time.sleep(5 + attempt * 3)
                continue
            else:
                payload["model"] = FALLBACK_MODEL
                resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return content.strip(), resp.text, True
    raise HTTPException(status_code=500, detail=f"{label} failed after retries")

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
# Categorize Procurement Item
# =============================
def categorize_procurement_item(requirements_text: str) -> str:
    prompt = f"""
Categorize this procurement: {requirements_text[:500]}
Categories: Electronics, Furniture, HVAC, IT Hardware, Office Supplies, Machinery, Vehicles, Services, Construction, Medical.
Output ONLY category name.
"""
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.1,
    }
    content, raw, ok = http_post_json_with_fallback(GROQ_URL, payload, "Categorize Item")
    if ok and content.strip():
        return content.strip()
    return "Uncategorized"

# =============================
# Generate Professional RFQ PDF
# =============================
def generate_professional_rfq_pdf(requirements_text: str, category: str) -> BytesIO:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=18, spaceAfter=12, alignment=TA_CENTER)
    heading_style = ParagraphStyle('Heading', parent=styles['Heading2'], fontSize=14, spaceBefore=18, spaceAfter=6)
    normal_style = ParagraphStyle('Normal', parent=styles['Normal'], fontSize=11, spaceBefore=6, spaceAfter=6, alignment=TA_JUSTIFY)

    story.append(Paragraph("COMPANY NAME", title_style))
    story.append(Paragraph("Company Address", normal_style))
    story.append(Paragraph("Contact: Procurement Manager", normal_style))
    story.append(Spacer(1, 24))

    story.append(Paragraph("REQUEST FOR QUOTATION (RFQ)", title_style))
    story.append(Paragraph(f"RFQ Reference: RFQ-{int(time.time())}", heading_style))
    story.append(Paragraph(f"Issue Date: {time.strftime('%d %B %Y')}", heading_style))
    story.append(Paragraph(f"Category: {category}", heading_style))
    story.append(Spacer(1, 24))

    story.append(Paragraph("1. INTRODUCTION", heading_style))
    intro = "We invite qualified vendors to submit competitive quotations..."
    story.append(Paragraph(intro, normal_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph("2. REQUIREMENTS", heading_style))
    lines = requirements_text.split('\n')
    for line in lines[:10]:
        story.append(Paragraph(line.strip(), normal_style))

    story.append(Spacer(1, 24))
    story.append(Paragraph("Thank you for your interest.", normal_style))
    story.append(Paragraph("Sincerely,", normal_style))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Procurement Manager", normal_style))

    doc.build(story)
    buffer.seek(0)
    return buffer

# =============================
# Helper: Download file from URL
# =============================
def download_file_from_url(url: str) -> bytes:
    url = url.strip()
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download file from URL: {url}. Error: {str(e)}")

# =============================
# Pydantic Models
# =============================
class FileUrlRequest(BaseModel):
    file_url: str

# =============================
# API Endpoints
# =============================
@app.post("/generate-rfq")
async def generate_rfq_endpoint(request: FileUrlRequest):
    """
    Generate RFQ PDF from requirements document URL.
    """
    try:
        file_bytes = download_file_from_url(request.file_url)
        filename = request.file_url.split("/")[-1] if "/" in request.file_url else "requirements.pdf"
        requirements_text = extract_text_from_file(file_bytes, filename)
        category = categorize_procurement_item(requirements_text)
        rfq_pdf = generate_professional_rfq_pdf(requirements_text, category)
        
        return StreamingResponse(
            rfq_pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=RFQ_Procurement_Assistant.pdf"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RFQ generation failed: {str(e)}")

@app.get("/")
def root():
    return {"message": "RFQ Generator API is running. Visit /docs for interactive documentation."}