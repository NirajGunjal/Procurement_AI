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

app = FastAPI(title="Quotation Analyzer API", version="1.0")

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
# Analyze Quotations & Recommend TOP 2 (WITH WEIGHTED CRITERIA)
# =============================
def analyze_quotations_top2(requirements_text: str, quotations: Dict[str, str]) -> Dict[str, Any]:
    # Define weighted criteria
    criteria_weights = {
        "price_cost": 25,
        "specifications_quality": 20,
        "delivery_time_performance": 15,
        "warranty_after_sales_support": 10,
        "payment_terms_flexibility": 10,
        "vendor_reputation_performance": 5,
        "service_responsiveness_support": 5,
        "compliance_certifications": 5,
        "overall_value_money": 5
    }
    
    prompt = f"""
You are an expert procurement AI assistant. Analyze vendor quotations against buyer requirements using the following weighted criteria:

CRITERIA & WEIGHTS:
- Price / Cost (25%)
- Specifications / Quality (20%)
- Delivery Time / On-time Performance (15%)
- Warranty / After-sales Support (10%)
- Payment Terms / Financial Flexibility (10%)
- Vendor Reputation / Past Performance (5%)
- Service & Responsiveness / Support (5%)
- Compliance & Certifications (5%)
- Value (Overall Value for Money) (5%)

### BUYER REQUIREMENTS:
{requirements_text[:1000]}

### VENDOR QUOTATIONS:
"""
    for vendor_name, quotation_text in quotations.items():
        prompt += f"\n--- {vendor_name} ---\n{quotation_text[:1000]}...\n"

    prompt += """
### ANALYSIS INSTRUCTIONS:
1. Extract: product specifications, unit price, total price, delivery time, warranty, payment terms, vendor reputation, service responsiveness, compliance certifications.
2. Compare each quotation against the buyer's requirements.
3. Score each quotation on a scale of 1-10 for EACH of the 9 criteria above.
4. Calculate weighted_score = sum(score * weight / 100) for each vendor (max 10.0).
5. Detect EXCEPTIONS (flag if):
   - Price is >20% above average or market expectation
   - Missing critical spec (e.g., warranty, delivery date)
   - Delivery timeline exceeds requirement by >30%
   - Payment terms are unfavorable (e.g., 100% advance)
   - Specifications do not match requirements
6. Recommend the TOP 2 vendors based on weighted_score.
7. For each recommended vendor, provide key advantages.

### REQUIRED OUTPUT FORMAT (STRICT JSON):
{
  "analysis": {
    "Vendor 1": {
      "price_cost": {"score": 8, "explanation": "string"},
      "specifications_quality": {"score": 9, "explanation": "string"},
      "delivery_time_performance": {"score": 7, "explanation": "string"},
      "warranty_after_sales_support": {"score": 8, "explanation": "string"},
      "payment_terms_flexibility": {"score": 6, "explanation": "string"},
      "vendor_reputation_performance": {"score": 7, "explanation": "string"},
      "service_responsiveness_support": {"score": 8, "explanation": "string"},
      "compliance_certifications": {"score": 9, "explanation": "string"},
      "overall_value_money": {"score": 8, "explanation": "string"},
      "weighted_score": 7.85,
      "summary": "string",
      "exceptions": [
        {"type": "High Price", "reason": "string", "severity": "High"}
      ]
    }
  },
  "top_2_recommendations": [
    {
      "vendor": "Vendor 1",
      "reason": "string",
      "key_advantages": ["advantage 1", "advantage 2"],
      "weighted_score": 8.2
    },
    {
      "vendor": "Vendor 2",
      "reason": "string",
      "key_advantages": ["advantage 1", "advantage 2"],
      "weighted_score": 7.9
    }
  ],
  "exception_summary": "string"
}
"""

    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 0.2,
    }
    
    content, raw, ok = http_post_json_with_fallback(GROQ_URL, payload, "Quotation Analysis")
    if not ok:
        return {"error": "API call failed", "raw_response": raw}

    obj = try_parse_json(content)
    if not obj or not isinstance(obj, dict):
        return {
            "error": "JSON parsing failed",
            "raw_llm_output": content
        }
    
    return obj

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

class MultiFileUrlRequest(BaseModel):
    files: List[FileUrlRequest]

class AnalyzeQuotationsRequest(BaseModel):
    requirements_url: str
    files: List[FileUrlRequest]

# =============================
# API Endpoints
# =============================
@app.post("/analyze-quotations")
async def analyze_quotations_endpoint(request: AnalyzeQuotationsRequest):
    """
    Analyze vendor quotations against requirements URL using weighted criteria.
    """
    try:
        # Extract requirements text
        req_bytes = download_file_from_url(request.requirements_url)
        req_filename = request.requirements_url.split("/")[-1] if "/" in request.requirements_url else "requirements.pdf"
        requirements_text = extract_text_from_file(req_bytes, req_filename)
        
        # Extract vendor quotations
        quotations = {}
        for i, file_req in enumerate(request.files):
            file_bytes = download_file_from_url(file_req.file_url)
            filename = file_req.file_url.split("/")[-1] if "/" in file_req.file_url else f"vendor{i+1}.pdf"
            vendor_name = f"Vendor {i+1}"
            extracted_text = extract_text_from_file(file_bytes, filename)
            if extracted_text.strip():
                quotations[vendor_name] = extracted_text
        
        if not quotations:
            raise HTTPException(status_code=400, detail="No quotations could be extracted")
        
        # Analyze and recommend TOP 2
        analysis_result = analyze_quotations_top2(requirements_text, quotations)
        
        if "error" in analysis_result:
            raise HTTPException(status_code=500, detail=analysis_result["error"])
        
        return analysis_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/")
def root():
    return {"message": "Quotation Analyzer API is running. Visit /docs for interactive documentation."}