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
LLAMA_MODEL_NAME = os.getenv("LLAMA_MODEL_NAME", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")
DEFAULT_TIMEOUT = 60

app = FastAPI(title="AI Procurement Assistant API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Use specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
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
# OCR with Qwen-VL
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
# Analyze Quotations
# =============================
def analyze_quotations_with_exceptions(requirements_text: str, quotations: Dict[str, str]) -> Dict[str, Any]:
    prompt = f"""
You are an expert procurement AI assistant. Analyze vendor quotations against buyer requirements.

### BUYER REQUIREMENTS:
{requirements_text}

### VENDOR QUOTATIONS:
"""
    for vendor_name, quotation_text in quotations.items():
        prompt += f"\n--- {vendor_name} ---\n{quotation_text[:2500]}...\n"

    prompt += """
### ANALYSIS INSTRUCTIONS:
1. Extract: product specifications, unit price, total price, delivery time, warranty, payment terms.
2. Compare each quotation against the buyer's requirements.
3. Score each quotation on a scale of 1-10 based on: 
   - Price competitiveness
   - Specification match with requirements
   - Delivery timeline
   - Warranty and after-sales service
   - Payment terms favorability
   - Overall value for money
4. Calculate total_score (sum of above, max 60).
5. Detect EXCEPTIONS (flag if):
   - Price is >20% above average or market expectation
   - Missing critical spec (e.g., warranty, delivery date)
   - Delivery timeline exceeds requirement by >30%
   - Payment terms are unfavorable (e.g., 100% advance)
   - Specifications do not match requirements
6. For each exception, provide reason and severity (High/Medium/Low).

### CRITICAL:
- DO NOT TRUNCATE OUTPUT.
- COMPLETE THE ENTIRE JSON OBJECT.

### REQUIRED OUTPUT FORMAT (STRICT JSON ONLY):
{
  "analysis": {
    "Vendor 1": {
      "price_competitiveness": {"score": 8, "explanation": "string"},
      "specification_match": {"score": 9, "explanation": "string"},
      "delivery_timeline": {"score": 7, "explanation": "string"},
      "warranty_service": {"score": 8, "explanation": "string"},
      "payment_terms": {"score": 6, "explanation": "string"},
      "overall_value": {"score": 8, "explanation": "string"},
      "total_score": 46,
      "summary": "string",
      "exceptions": [
        {"type": "High Price", "reason": "Price 25% above average", "severity": "High"}
      ]
    }
  },
  "recommendation": {
    "vendor": "Vendor 1",
    "reason": "string",
    "key_advantages": ["advantage 1"]
  },
  "exception_summary": "string"
}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8192,
        "temperature": 0.2,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "Quotation Analysis")
    if not ok:
        raise HTTPException(status_code=500, detail="Analysis API call failed")

    obj = try_parse_json(content)
    if not obj:
        raise HTTPException(status_code=500, detail=f"JSON parsing failed. Raw: {content[:500]}...")
    return obj

# =============================
# Pydantic Models
# =============================
class AnalyzeFromUrlsRequest(BaseModel):
    requirements_url: str
    quotation_urls: List[str]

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
# API Endpoints
# =============================
@app.post("/analyze-from-urls")
async def analyze_from_urls_endpoint(request: AnalyzeFromUrlsRequest):
    """
    Single endpoint to handle requirements and multiple quotations from URLs.
    Performs OCR on all files, analyzes quotations against requirements,
    and returns enhanced JSON report with best vendor, vendor URLs, scores, exceptions, and recommendation.
    """
    try:
        # Download and OCR requirements
        requirements_bytes = download_file_from_url(request.requirements_url)
        requirements_filename = request.requirements_url.split("/")[-1] if "/" in request.requirements_url else "requirements.pdf"
        requirements_text = extract_text_from_file(requirements_bytes, requirements_filename)
        if not requirements_text.strip():
            raise HTTPException(status_code=400, detail="Failed to extract text from requirements file")

        # Download and OCR quotations
        quotations = {}
        vendor_urls = {}
        for i, quote_url in enumerate(request.quotation_urls):
            quote_bytes = download_file_from_url(quote_url)
            quote_filename = quote_url.split("/")[-1] if "/" in quote_url else f"vendor{i+1}.pdf"
            vendor_name = f"Vendor {i+1}"
            extracted_text = extract_text_from_file(quote_bytes, quote_filename)
            if not extracted_text.strip():
                continue  # Skip if extraction failed
            quotations[vendor_name] = extracted_text
            vendor_urls[vendor_name] = quote_url

        if not quotations:
            raise HTTPException(status_code=400, detail="No quotations could be extracted")

        # Perform analysis
        analysis_result = analyze_quotations_with_exceptions(requirements_text, quotations)

        # Determine best vendor from recommendation
        best_vendor_name = analysis_result.get("recommendation", {}).get("vendor", "")
        best_vendor_url = vendor_urls.get(best_vendor_name, "")

        # Enhance response with best vendor and vendor URLs
        enhanced_response = {
            "best_vendor": {
                "name": best_vendor_name,
                "url": best_vendor_url
            },
            "vendor_urls": vendor_urls,
            **analysis_result
        }

        return JSONResponse(content=enhanced_response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis from URLs failed: {str(e)}")

@app.get("/")
def root():
    return {"message": "AI Procurement Assistant API is running. Visit /docs for interactive documentation."}