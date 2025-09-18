import os
import json
import re
import base64
import requests
import time
from io import BytesIO
from typing import Tuple, Optional, Dict, Any, List
from dotenv import load_dotenv
import streamlit as st 
from PIL import Image
import fitz  # PyMuPDF
from reportlab.lib.pagesizes import letter, A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.units import inch

# Load environment variables from .env file
load_dotenv()

# =============================
# Server / Models (env-overridable)
# =============================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "192.168.1.97")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))
OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/v1/chat/completions"
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen2.5vl:latest")

# Groq for Analysis
LLAMA_MODEL_NAME = os.getenv("LLAMA_MODEL_NAME", "meta-llama/llama-4-scout-17b-16e-instruct")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")
DEFAULT_TIMEOUT = 60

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

# =============================
# Robust API Caller with Retry for 429 & 500 (Groq Only)
# =============================
def http_post_json(url: str, payload: dict, label: str, timeout: int = DEFAULT_TIMEOUT, max_retries=3) -> Tuple[str, str, bool]:
    # Determine if this is a Groq call (for auth & retry logic)
    is_groq = "groq.com" in url
    
    headers = {"Content-Type": "application/json"}
    if is_groq and GROQ_API_KEY:
        headers["Authorization"] = f"Bearer {GROQ_API_KEY}"
    
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            raw = resp.text 
            resp.raise_for_status()
            data = resp.json()
            
            # Extract content based on API
            if is_groq:
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            else:
                # Assume Ollama format
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            
            st.info(f"✅ {label} completed.")
            return content or "", raw, True
            
        except requests.exceptions.HTTPError as e:
            status_code = resp.status_code
            
            if is_groq:
                if status_code == 429:  # Rate limit
                    retry_after = 10
                    error_data = resp.json().get("error", {})
                    message = error_data.get("message", "")
                    if "Please try again in" in message:
                        try:
                            retry_after = float(message.split("again in ")[1].split("s")[0]) + 1
                        except:
                            pass
                    if attempt < max_retries:
                        st.warning(f"⚠️ Rate limited. Retrying {label} in {retry_after:.1f} seconds... (Attempt {attempt + 1}/{max_retries})")
                        time.sleep(retry_after)
                        continue
                    else:
                        st.error(f"❌ Rate limit exhausted after {max_retries} retries for {label}.")
                        
                elif status_code == 500:  # Internal Server Error
                    if attempt < max_retries:
                        wait_time = 5 + attempt * 3  # 5s, 8s, 11s
                        st.warning(f"⚠️ Server error (500). Retrying {label} in {wait_time} seconds... (Attempt {attempt + 1}/{max_retries})")
                        time.sleep(wait_time)
                        continue
                    else:
                        st.error(f"❌ Server error persisted after {max_retries} retries for {label}.")
            
            st.error(f"❌ HTTP Error {status_code} for {label}: {e}")
            if 'resp' in locals():
                st.error(f"Raw response: {resp.text[:500]}...")
            return "", (resp.text if 'resp' in locals() else ""), False
            
        except Exception as e:
            st.error(f"❌ {label} error: {str(e)}")
            if 'resp' in locals():
                st.error(f"Raw response: {resp.text[:500]}...")
            return "", (resp.text if 'resp' in locals() else ""), False
    
    return "", "", False

def try_parse_json(text: str) -> Tuple[Optional[dict], Optional[str], str]:
    if not text:
        return None, "Empty text", text
    candidates = []
    s = text.strip()
    
    # Look for JSON fenced blocks
    fenced = re.findall(r"```json\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend([blk.strip() for blk in fenced])
    
    # Look for any fenced blocks
    fenced_any = re.findall(r"```\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend([blk.strip() for blk in fenced_any])
    
    # Look for first { to last }
    if "{" in s and "}" in s:
        start = s.find("{")
        end = s.rfind("}")
        if start < end:
            candidates.append(s[start:end + 1].strip())
    
    # Also try the full string
    candidates.append(s)

    def attempts(c: str) -> List[str]:
        out = [c]
        # Escape unescaped backslashes
        out.append(re.sub(r"\\(?![\"\\/bfnrtu])", r"\\\\", c))
        # Replace problematic whitespace
        out.append(c.replace("\r", "").replace("\t", "\\t"))
        # Try adding missing } at end
        if c.strip().endswith(',') or c.strip().endswith('{') or c.strip().endswith('['):
            out.append(c.rstrip() + "}" * 10 + "]" * 10)  # Overkill closing
        return out

    for cand in candidates:
        for trial in attempts(cand):
            try:
                obj = json.loads(trial)
                if isinstance(obj, dict):
                    return obj, None, trial
            except json.JSONDecodeError as je:
                # Try to fix common truncation: missing closing braces
                if "Expecting ',' delimiter" in str(je) or "Expecting property name enclosed in double quotes" in str(je):
                    # Add closing braces and retry
                    fixed = trial.rstrip() + "}" * 5 + "]" * 5
                    try:
                        obj = json.loads(fixed)
                        if isinstance(obj, dict):
                            return obj, None, fixed
                    except:
                        continue
                continue
            except Exception:
                continue
    return None, "JSON decode failed", text

# =============================
# PDF → PIL pages (via PyMuPDF)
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
# LOCAL OCR USING QWEN-VL VIA OLLAMA
# =============================
def extract_text_with_qwen_vl(image: Image.Image, retries=3) -> str:
    """Use local Qwen-VL model via Ollama for OCR."""
    image_b64 = image_to_base64(image)
    prompt = "Transcribe all text in this image exactly as it appears. Include tables, numbers, and formatting. Output only the raw text with no commentary."
    
    payload = {
        "model": QWEN_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 2048,
        "temperature": 0.0
    }
    
    for attempt in range(retries):
        content, raw, ok = http_post_json(OLLAMA_URL, payload, f"Qwen-VL OCR Attempt {attempt+1}")
        if ok and content.strip():
            return content.strip()
        st.warning(f"⚠️ Qwen-VL OCR attempt {attempt+1} failed. Retrying...")
        time.sleep(2)
    
    st.error("❌ Qwen-VL OCR failed after retries.")
    return ""

def extract_text_from_file(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    mime = uploaded_file.type or ""
    text = ""
    if mime == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
        pdf_bytes = uploaded_file.read()
        pages = pdf_bytes_to_pil_pages(pdf_bytes, dpi=300)
        ocr_texts = []
        for i, p in enumerate(pages):
            with st.spinner(f"📄 Qwen-VL OCR Page {i+1} of {uploaded_file.name}..."):
                t = extract_text_with_qwen_vl(p)
                if t:
                    ocr_texts.append(t)
        text = "\n".join(ocr_texts).strip()
    else:
        img = Image.open(uploaded_file)
        with st.spinner(f"📄 Qwen-VL OCR {uploaded_file.name}..."):
            text = extract_text_with_qwen_vl(img).strip()
    return text

# =============================
# Categorize Procurement Item (NEW FUNCTION)
# =============================
def categorize_procurement_item(requirements_text: str) -> str:
    prompt = f"""
You are a procurement category specialist. Based on the requirements text below, assign the most appropriate procurement category.

Common categories include:
- Electronics (e.g., AC, TV, laptops, projectors)
- Furniture (e.g., chairs, tables, cabinets)
- HVAC Equipment (e.g., air conditioners, chillers, ventilation systems)
- IT Hardware (e.g., servers, routers, switches)
- Office Supplies (e.g., stationery, printers, toner)
- Machinery (e.g., industrial machines, tools)
- Vehicles (e.g., cars, trucks, forklifts)
- Services (e.g., maintenance, consulting, training)
- Construction (e.g., building materials, cement, steel)
- Medical Equipment (e.g., MRI, X-ray, hospital beds)

If uncertain, choose the closest match.

Output ONLY the category name (e.g., "Electronics"), nothing else.

Requirements Text:
{requirements_text}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.1,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "Categorize Item")
    if ok and content.strip():
        return content.strip()
    return "Uncategorized"

# =============================
# Generate RFQ with Category (Updated)
# =============================
def generate_rfq_with_category(requirements_text: str) -> Dict[str, Any]:
    prompt = f"""
Generate a professional Request for Quotation (RFQ) based on requirements.

### REQUIREMENTS:
{requirements_text}

### INSTRUCTIONS:
- Include: Introduction, Product Specs, Delivery, Payment Terms, Deadline, Evaluation Criteria.
- Use formal business language.
- Output in plain text.
- Include a section for "Category" with the product category (e.g., Electronics, Furniture).
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0.3,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "RFQ Generation")
    if ok and content.strip():
        return {"rfq_text": content.strip(), "category": categorize_procurement_item(requirements_text)}
    return {"rfq_text": "Failed to generate RFQ.", "category": "Uncategorized"}

# =============================
# Generate Professional RFQ PDF (NEW FUNCTION)
# =============================
def generate_professional_rfq_pdf(rfq_text: str, category: str) -> BytesIO:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    styles = getSampleStyleSheet()
    story = []

    # Custom Styles
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#2E5AAC")
    )
    heading_style = ParagraphStyle(
        'Heading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceBefore=18,
        spaceAfter=6,
        textColor=colors.HexColor("#2E5AAC")
    )
    subheading_style = ParagraphStyle(
        'SubHeading',
        parent=styles['Heading3'],
        fontSize=12,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#333333")
    )
    normal_style = ParagraphStyle(
        'Normal',
        parent=styles['Normal'],
        fontSize=11,
        spaceBefore=6,
        spaceAfter=6,
        alignment=TA_JUSTIFY
    )
    bold_style = ParagraphStyle(
        'Bold',
        parent=styles['Normal'],
        fontSize=11,
        fontName='Helvetica-Bold'
    )

    # Header - Company Info (placeholder)
    story.append(Paragraph("COMPANY NAME", title_style))
    story.append(Paragraph("Company Address", normal_style))
    story.append(Paragraph("Contact: Procurement Manager | Phone: +91-XXXXXXXXXX | Email: procurement@company.com", normal_style))
    story.append(Spacer(1, 24))

    # RFQ Title
    story.append(Paragraph("REQUEST FOR QUOTATION (RFQ)", title_style))
    story.append(Paragraph(f"RFQ Reference: RFQ-{int(time.time())}", subheading_style))
    story.append(Paragraph(f"Issue Date: {time.strftime('%d %B %Y')}", subheading_style))
    story.append(Paragraph(f"Category: <b>{category}</b>", subheading_style))  # ← ADDED CATEGORY
    story.append(Spacer(1, 24))

    # Introduction
    story.append(Paragraph("1. INTRODUCTION", heading_style))
    intro = "We invite qualified vendors to submit competitive quotations for the supply and installation of required items as per specifications below."
    story.append(Paragraph(intro, normal_style))
    story.append(Spacer(1, 12))

    # Specifications
    story.append(Paragraph("2. ITEM SPECIFICATIONS", heading_style))
    # This will be filled dynamically from parsed RFQ text
    lines = rfq_text.split('\n')
    current_section = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.isupper() and len(line) > 5 and ':' not in line:
            story.append(Paragraph(line, heading_style))
            current_section = line
        else:
            story.append(Paragraph(line, normal_style))

    # Footer
    story.append(Spacer(1, 24))
    story.append(Paragraph("Thank you for your interest in our procurement opportunity.", normal_style))
    story.append(Paragraph("Sincerely,", normal_style))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Procurement Manager", bold_style))
    story.append(Paragraph("COMPANY NAME", normal_style))

    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer

# =============================
# Analyze Quotations with Exceptions (Using Llama Scout)
# =============================
def analyze_quotations_with_exceptions(requirements_text: str, quotations: Dict[str, str]) -> Dict[str, Any]:
    if not requirements_text.strip():
        return {"error": "Requirements text is empty."}
    if not quotations:
        return {"error": "No quotations provided."}

    prompt = f"""
You are an expert procurement AI assistant. Analyze vendor quotations against buyer requirements.

### BUYER REQUIREMENTS:
{requirements_text}

### VENDOR QUOTATIONS:
"""
    for vendor_name, quotation_text in quotations.items():
        # Truncate less aggressively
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
- DO NOT ADD MARKDOWN FORMATTING OR COMMENTS AFTER JSON.

### REQUIRED OUTPUT FORMAT (STRICT JSON ONLY — NO EXTRA TEXT BEFORE OR AFTER):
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
        {"type": "High Price", "reason": "Price 25% above average", "severity": "High"},
        {"type": "Missing Warranty", "reason": "No warranty period specified", "severity": "Medium"}
      ]
    }
  },
  "recommendation": {
    "vendor": "Vendor 1",
    "reason": "string",
    "key_advantages": ["advantage 1", "advantage 2"]
  },
  "exception_summary": "Total exceptions detected: 3 (2 High, 1 Medium)"
}
"""

    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8192,  # ← INCREASED FROM 2048
        "temperature": 0.2,
    }
    
    content, raw, ok = http_post_json(GROQ_URL, payload, "Quotation Analysis")
    if not ok:
        return {"error": "API call failed", "raw_response": raw}

    obj, err, used = try_parse_json(content)
    if not obj or not isinstance(obj, dict):
        # Return raw content for debugging if JSON fails
        return {
            "error": f"JSON parsing failed: {err}",
            "raw_llm_output": content  # ← Return FULL output, not truncated
        }
    
    return obj

# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="AI Procurement Assistant", layout="wide")
st.title("🛒 AI Procurement Assistant")
st.markdown("End-to-end AI-powered procurement: Upload specs, generate RFQ, analyze bids, detect exceptions.")

with st.sidebar:
    st.header("⚙️ Configuration")
    st.caption(f"OCR Model (Local): {QWEN_MODEL_NAME} @ {OLLAMA_HOST}:{OLLAMA_PORT}")
    st.caption(f"Analysis Model (Cloud): {LLAMA_MODEL_NAME}")
    if not GROQ_API_KEY:
        st.error("⚠️ GROQ_API_KEY not found in .env")

# =============================
# Step 1: Requirements Input (Text or PDF)
# =============================
st.header("📋 Step 1: Upload or Enter Requirements")
requirements_input_method = st.radio("How would you like to provide requirements?", ["Text Input", "Upload PDF/Image"], index=0)

requirements_text = ""

if requirements_input_method == "Text Input":
    requirements_text = st.text_area(
        "Describe your procurement requirements in detail:", 
        height=150,
        placeholder="Example: Need 10 ACs, 1.5 ton, 5-star, inverter. Budget ₹40k/unit. Delivery in 2 weeks. 5-year compressor warranty."
    )
else:
    uploaded_requirements = st.file_uploader("Upload Requirements Document (PDF, JPG, PNG)", type=["pdf", "png", "jpg", "jpeg"])
    if uploaded_requirements:
        with st.spinner("Extracting requirements using Qwen-VL OCR..."):
            requirements_text = extract_text_from_file(uploaded_requirements)
            st.success("✅ Requirements extracted successfully!")
        st.text_area("Extracted Requirements (Editable):", value=requirements_text, height=150)

# =============================
# Step 2: Generate & Download RFQ (Text + PDF)
# =============================
if requirements_text.strip():
    st.header("📄 Step 2: Generate Request for Quotation (RFQ)")
    if st.button("📝 Generate RFQ"):
        with st.spinner("Generating RFQ using Llama Scout..."):
            rfq_result = generate_rfq_with_category(requirements_text)
            st.session_state.rfq_text = rfq_result["rfq_text"]
            st.session_state.category = rfq_result["category"]
            st.success("✅ RFQ Generated!")

    if 'rfq_text' in st.session_state and st.session_state.rfq_text:
        st.text_area("Generated RFQ", st.session_state.rfq_text, height=300)
        
        # PDF Download Button
        pdf_buffer = generate_professional_rfq_pdf(st.session_state.rfq_text, st.session_state.category)
        st.download_button(
            "⬇️ Download RFQ (PDF)",
            pdf_buffer,
            file_name="RFQ_Procurement_Assistant.pdf",
            mime="application/pdf"
        )
        
        # TXT Download Button
        st.download_button(
            "⬇️ Download RFQ (TXT)",
            st.session_state.rfq_text,
            file_name="rfq.txt",
            mime="text/plain"
        )

# =============================
# Step 3: Upload Vendor Quotations
# =============================
st.header("📬 Step 3: Upload Vendor Quotations")
st.markdown("Upload **multiple** vendor response files (PDF, JPG, PNG):")

uploaded_files = st.file_uploader(
    "Choose quotation files", 
    type=["pdf", "png", "jpg", "jpeg"], 
    accept_multiple_files=True,
    key="multi_quotations"
)

if 'quotations' not in st.session_state:
    st.session_state.quotations = {}

if uploaded_files:
    st.session_state.quotations = {}
    for i, uploaded_file in enumerate(uploaded_files):
        vendor_name = f"Vendor {i+1}"
        with st.spinner(f"Processing {uploaded_file.name} with Qwen-VL OCR..."):
            quotation_text = extract_text_from_file(uploaded_file)
            if quotation_text.strip():
                st.session_state.quotations[vendor_name] = quotation_text
                st.success(f"✅ {vendor_name} ({uploaded_file.name}) processed successfully.")
            else:
                st.error(f"❌ Failed to extract text from {uploaded_file.name}.")

# Display current quotations
if st.session_state.quotations:
    st.subheader("📑 Extracted Quotations")
    for vendor_name, quotation_text in st.session_state.quotations.items():
        with st.expander(f"📄 {vendor_name} (Preview)"):
            st.text_area(f"Text - {vendor_name}", quotation_text[:1000] + "...", height=150, disabled=True)

# =============================
# Step 4: Analyze & Detect Exceptions
# =============================
st.header("🔍 Step 4: Analyze Bids & Detect Exceptions")
if st.button("🚀 Analyze All Quotations", disabled=not (requirements_text.strip() and st.session_state.quotations)):
    with st.spinner("🧠 AI is analyzing bids and detecting exceptions using Llama Scout... This may take 60-90 seconds."):
        analysis_result = analyze_quotations_with_exceptions(requirements_text, st.session_state.quotations)
        
        if "error" in analysis_result:
            st.error("❌ Analysis Failed")
            st.json(analysis_result)
        else:
            st.session_state.analysis_result = analysis_result
            st.success("✅ Analysis Complete!")

# Display Results (if available)
if 'analysis_result' in st.session_state and 'error' not in st.session_state.analysis_result:
    analysis_result = st.session_state.analysis_result
    
    # Recommendation
    recommendation = analysis_result.get("recommendation", {})
    st.success(f"🏆 **Recommended Vendor: {recommendation.get('vendor', 'N/A')}**")
    st.write(f"**Reason:** {recommendation.get('reason', 'No reason provided')}")
    
    if recommendation.get("key_advantages"):
        st.write("**Key Advantages:**")
        for advantage in recommendation.get("key_advantages", []):
            st.write(f"- {advantage}")
    
    # Exception Summary
    if analysis_result.get("exception_summary"):
        st.warning(f"⚠️ **{analysis_result['exception_summary']}**")
    
    # Detailed Analysis per Vendor
    analysis = analysis_result.get("analysis", {})
    for vendor_name, vendor_data in analysis.items():
        with st.expander(f"📈 {vendor_name} - Total Score: {vendor_data.get('total_score', 0)}/60"):
            col1, col2, col3 = st.columns(3)
            
            # Scores
            with col1:
                st.markdown("**Scores (out of 10):**")
                categories = [
                    ("Price", "price_competitiveness"),
                    ("Spec Match", "specification_match"),
                    ("Delivery", "delivery_timeline"),
                    ("Warranty", "warranty_service"),
                    ("Payment", "payment_terms"),
                    ("Value", "overall_value")
                ]
                for display_name, key in categories:
                    score = vendor_data.get(key, {}).get("score", 0)
                    st.write(f"{display_name}: **{score}**")
            
            # Explanations
            with col2:
                st.markdown("**Explanations:**")
                for display_name, key in categories:
                    explanation = vendor_data.get(key, {}).get("explanation", "N/A")
                    st.write(f"**{display_name}:** {explanation}")
            
            # Exceptions
            with col3:
                st.markdown("**🚨 Exceptions:**")
                exceptions = vendor_data.get("exceptions", [])
                if exceptions:
                    for exc in exceptions:
                        severity = exc.get("severity", "Low")
                        emoji = "🔴" if severity == "High" else "🟡" if severity == "Medium" else "🟢"
                        st.markdown(f"{emoji} **{exc.get('type', 'Unknown')}**")
                        st.caption(f"{exc.get('reason', 'No reason')}")
                else:
                    st.write("✅ No exceptions")
            
            st.markdown("**Summary:**")
            st.write(vendor_data.get("summary", "No summary provided"))
    
    # Download Reports
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download Full Analysis (JSON)", 
            data=json.dumps(analysis_result, indent=2, ensure_ascii=False),
            file_name="procurement_analysis.json",
            mime="application/json"
        )
    with col2:
        # Generate exception report
        exception_report = "PROCUREMENT EXCEPTION REPORT\n" + "="*40 + "\n\n"
        for vendor_name, vendor_data in analysis.items():
            exceptions = vendor_data.get("exceptions", [])
            if exceptions:
                exception_report += f"\n{vendor_name}:\n"
                for exc in exceptions:
                    exception_report += f"  - {exc.get('type')}: {exc.get('reason')} (Severity: {exc.get('severity')})\n"
        
        st.download_button(
            "⬇️ Download Exception Report (TXT)",
            exception_report,
            file_name="exceptions_report.txt",
            mime="text/plain"
        )

# Help section
with st.expander("ℹ️ How to Use This Procurement Assistant"):
    st.markdown("""
    ### End-to-End Workflow:
    1. **Upload or Enter Requirements** — Provide specs via text or PDF/image (extracted locally with Qwen-VL).
    2. **Generate RFQ** — AI creates a professional Request for Quotation (using Llama Scout), including **product category**.
    3. **Download RFQ** — Get both **PDF** and **TXT** versions of the RFQ.
    4. **Upload Vendor Responses** — Submit multiple vendor quotations (PDF/JPG/PNG) — extracted locally.
    5. **Analyze & Detect Exceptions** — AI scores bids and flags issues (using Llama Scout).
    6. **Review & Download** — See recommendation, exceptions, and download reports.

    ### Exception Detection Includes:
    - Prices significantly above market
    - Missing warranty or delivery dates
    - Non-compliant specifications
    - Unfavorable payment terms
    - Late delivery commitments

    Use this to streamline procurement, reduce risk, and make data-driven vendor selections.
    """)