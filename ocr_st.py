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
OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/chat"
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen2.5vl:latest")

# Use stable model for analysis
LLAMA_MODEL_NAME = os.getenv("LLAMA_MODEL_NAME", "llama-3.3-70b-versatile")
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

def http_post_json(url: str, payload: dict, label: str, timeout: int = DEFAULT_TIMEOUT, max_retries=3) -> Tuple[str, str, bool]:
    is_groq = "groq.com" in url
    headers = {"Content-Type": "application/json"}
    if is_groq and GROQ_API_KEY:
        headers["Authorization"] = f"Bearer {GROQ_API_KEY}"

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if is_groq:
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            else:
                content = data.get("message", {}).get("content", "") if "message" in data else ""
            st.info(f"✅ {label} completed.")
            return content or "", resp.text, True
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
                        st.warning(f"⚠️ Rate limited. Retrying {label} in {retry_after:.1f} seconds...")
                        time.sleep(retry_after)
                        continue
                elif status_code == 500 and attempt < max_retries:
                    wait_time = 5 + attempt * 3
                    st.warning(f"⚠️ Server error. Retrying {label} in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
            st.error(f"❌ {label} HTTP Error {status_code}: {e}")
            return "", (resp.text if 'resp' in locals() else ""), False
        except Exception as e:
            st.error(f"❌ {label} error: {str(e)}")
            return "", "", False
    return "", "", False

def try_parse_json(text: str) -> Tuple[Optional[dict], Optional[str], str]:
    if not text:
        return None, "Empty text", text
    candidates = []
    s = text.strip()
    candidates.append(s)
    fenced = re.findall(r"```json\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend([blk.strip() for blk in fenced])
    if "{" in s and "}" in s:
        start, end = s.find("{"), s.rfind("}")
        if start < end:
            candidates.append(s[start:end + 1].strip())
    
    def attempts(c: str) -> List[str]:
        out = [c]
        out.append(re.sub(r"\\(?![\"\\/bfnrtu])", r"\\\\", c))
        out.append(c.replace("\r", "").replace("\t", "\\t"))
        return out
    
    for cand in candidates:
        for trial in attempts(cand):
            try:
                obj = json.loads(trial)
                if isinstance(obj, dict):
                    return obj, None, trial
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
    content, raw, ok = http_post_json(OLLAMA_URL, payload, "Qwen-VL OCR")
    return content.strip() if ok else ""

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
            with st.spinner(f"📄 OCR Page {i+1} of {uploaded_file.name}..."):
                t = extract_text_with_qwen_vl(p)
                if t:
                    ocr_texts.append(t)
        text = "\n".join(ocr_texts).strip()
    else:
        img = Image.open(uploaded_file)
        with st.spinner(f"📄 OCR {uploaded_file.name}..."):
            text = extract_text_with_qwen_vl(img).strip()
    return text

# =============================
# Extract Deadline from Requirements
# =============================
def extract_deadline(requirements_text: str) -> str:
    prompt = f"""
Extract the deadline or due date for quotation submission from the text below.
If no date is found, return "30 days from today".
Output ONLY the date in DD Month YYYY format (e.g., "15 June 2025").

Text:
{requirements_text}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "temperature": 0.1,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "Extract Deadline")
    if ok and content.strip():
        return content.strip()
    return "30 days from today"

# =============================
# Extract Company Info from Requirements
# =============================
def extract_company_info(requirements_text: str) -> Dict[str, str]:
    prompt = f"""
You are an expert data extractor. Extract company/organization information from the text below.
Be flexible with terminology — e.g., "Company", "Organization", "Institution", "Firm" are all valid.
For phone numbers, accept "Phone", "Mobile", "Contact Number", "Tel", "Telephone", etc.
Return as JSON with keys:
- company_name (string — look for any company/organization/firm name)
- address (string — look for physical location, office address, etc.)
- contact_person (string — look for contact name, representative, manager, officer)
- phone (string — extract any phone/mobile/contact number)
- email (string — extract any email address)
- website (string — if any)

If any field is missing, use empty string.

Text:
{requirements_text}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.1,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "Extract Company Info")
    if ok:
        obj, err, used = try_parse_json(content)
        if obj and isinstance(obj, dict):
            return obj
    return {
        "company_name": "",
        "address": "",
        "contact_person": "",
        "phone": "",
        "email": "",
        "website": ""
    }

# =============================
# Categorize Procurement Item (NEW FUNCTION)
# =============================
def categorize_procurement_item(requirements_text: str) -> str:
    prompt = f"""
You are a procurement category specialist. Based on the requirements text below, assign the most appropriate procurement category.

Common categories include:
- Electronics (e.g., AC, TV, laptops, projectors)
- Furniture (e.g., chairs, tables, cabinets)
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
# Structure Requirements (Updated with Category)
# =============================
def structure_requirements(requirements_text: str) -> Dict[str, Any]:
    prompt = f"""
You are a procurement specialist. Extract structured data from the requirements text below.
Be flexible with terminology:
- "Items", "Products", "Materials", "Equipment", "Goods" are all valid for items.
- "Quantity", "Qty", "Nos.", "Number" are all valid.
- "Specifications", "Specs", "Details", "Description" are all valid.
- "Delivery Date", "Due Date", "Timeline", "Schedule" are all valid for deadline.
- "Payment Terms", "Payment Conditions", "Settlement Terms" are all valid.
- "Evaluation Criteria", "Selection Criteria", "Scoring Parameters" are all valid.

Extract and return ONLY a JSON object with these keys:
- company_name (string)
- address (string)
- contact_person (string)
- phone (string)
- email (string)
- items: array of objects with: description, quantity, unit, specs, remarks
- delivery_deadline (string, DD Month YYYY format)
- payment_terms (string)
- evaluation_criteria (string)

If any field is missing, use empty string or empty array.

Requirements Text:
{requirements_text}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 0.1,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "Structure Requirements")
    if ok:
        obj, err, used = try_parse_json(content)
        if obj and isinstance(obj, dict):
            return obj
    return {
        "company_name": "",
        "address": "",
        "contact_person": "",
        "phone": "",
        "email": "",
        "items": [],
        "delivery_deadline": "30 days from today",
        "payment_terms": "",
        "evaluation_criteria": ""
    }

# =============================
# Generate Professional RFQ PDF (Updated with Category)
# =============================
def generate_professional_rfq_pdf(structured_data: Dict[str, Any], category: str) -> BytesIO:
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

    # Header - Company Info
    story.append(Paragraph(structured_data.get('company_name', 'COMPANY NAME'), title_style))
    if structured_data.get('address'):
        story.append(Paragraph(structured_data.get('address', ''), normal_style))
    contact_line = ""
    if structured_data.get('contact_person'):
        contact_line += f"Contact: {structured_data.get('contact_person')}"
    if structured_data.get('phone'):
        contact_line += f" | Phone: {structured_data.get('phone')}" if contact_line else f"Phone: {structured_data.get('phone')}"
    if structured_data.get('email'):
        contact_line += f" | Email: {structured_data.get('email')}" if contact_line else f"Email: {structured_data.get('email')}"
    if contact_line:
        story.append(Paragraph(contact_line, normal_style))
    story.append(Spacer(1, 24))

    # RFQ Title
    story.append(Paragraph("REQUEST FOR QUOTATION (RFQ)", title_style))
    story.append(Paragraph(f"RFQ Reference: RFQ-{int(time.time())}", subheading_style))
    story.append(Paragraph(f"Issue Date: {time.strftime('%d %B %Y')}", subheading_style))
    story.append(Paragraph(f"Submission Deadline: <b>{structured_data.get('delivery_deadline', '30 days from today')}</b>", subheading_style))
    story.append(Paragraph(f"Category: <b>{category}</b>", subheading_style))
    story.append(Spacer(1, 24))

    # Introduction
    story.append(Paragraph("1. INTRODUCTION", heading_style))
    intro = "We invite qualified vendors to submit competitive quotations for the supply and installation of required items as per specifications below."
    story.append(Paragraph(intro, normal_style))
    story.append(Spacer(1, 12))

    # Specifications Table (Fixed Layout)
    story.append(Paragraph("2. ITEM SPECIFICATIONS", heading_style))
    items = structured_data.get('items', [])
    if items:
        # Define column widths (in inches) — adjust based on content
        col_widths = [0.5*inch, 3.0*inch, 0.8*inch, 0.7*inch, 1.5*inch]  # Item, Description, Qty, Unit, Remarks
        
        # Create table data
        table_data = [["Item", "Description & Specifications", "Quantity", "Unit", "Remarks"]]
        for i, item in enumerate(items):
            desc = f"{item.get('description', '')} {item.get('specs', '')}".strip()
            table_data.append([
                str(i+1),
                desc,
                str(item.get('quantity', '')),
                item.get('unit', ''),
                item.get('remarks', '')
            ])
        
        # Create table with proper styling
        table = Table(table_data, colWidths=col_widths)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2E5AAC")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#F5F5F5")),
            ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
            ('ALIGN', (0, 1), (2, -1), 'CENTER'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('WORDWRAP', (1, 1), (-1, -1), True),  # Wrap text in description cell
            ('SPLITBYROW', (1, 1), (-1, -1), True),  # Split rows if needed
        ]))
        story.append(table)
    else:
        story.append(Paragraph("Detailed specifications to be provided upon request.", normal_style))
    story.append(Spacer(1, 12))

    # Delivery Requirements
    story.append(Paragraph("3. DELIVERY REQUIREMENTS", heading_style))
    story.append(Paragraph(f"Delivery must be completed by {structured_data.get('delivery_deadline', 'specified deadline')}.", normal_style))
    story.append(Spacer(1, 12))

    # Payment Terms
    story.append(Paragraph("4. PAYMENT TERMS", heading_style))
    story.append(Paragraph(structured_data.get('payment_terms', 'To be negotiated'), normal_style))
    story.append(Spacer(1, 12))

    # Evaluation Criteria
    story.append(Paragraph("5. EVALUATION CRITERIA", heading_style))
    story.append(Paragraph(structured_data.get('evaluation_criteria', 'Best overall value considering price, delivery, and quality'), normal_style))
    story.append(Spacer(1, 24))

    # Footer
    story.append(Paragraph("Thank you for your interest in our procurement opportunity.", normal_style))
    story.append(Paragraph("Sincerely,", normal_style))
    story.append(Spacer(1, 12))
    if structured_data.get('contact_person'):
        story.append(Paragraph(structured_data.get('contact_person'), bold_style))
    story.append(Paragraph(structured_data.get('company_name', ''), normal_style))

    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer
# =============================
# Analyze Quotations & Recommend TOP 2
# =============================
def analyze_quotations_top2(requirements_text: str, quotations: Dict[str, str]) -> Dict[str, Any]:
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
6. Recommend the TOP 2 vendors (not just 1) based on total_score and value.
7. For each recommended vendor, provide key advantages.

### REQUIRED OUTPUT FORMAT (STRICT JSON):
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
        {"type": "High Price", "reason": "string", "severity": "High"}
      ]
    }
  },
  "top_2_recommendations": [
    {
      "vendor": "Vendor 1",
      "reason": "string",
      "key_advantages": ["advantage 1", "advantage 2"],
      "total_score": 54
    },
    {
      "vendor": "Vendor 2",
      "reason": "string",
      "key_advantages": ["advantage 1", "advantage 2"],
      "total_score": 52
    }
  ],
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
        return {"error": "API call failed", "raw_response": raw}

    obj, err, used = try_parse_json(content)
    if not obj or not isinstance(obj, dict):
        return {
            "error": f"JSON parsing failed: {err}",
            "raw_llm_output": content[:2000]
        }
    
    return obj

# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="AI Procurement Assistant", layout="wide")
st.title("🛒 AI Procurement Assistant")
st.markdown("Upload requirements → Auto-generate Professional RFQ → Upload vendor quotes → Auto-analyze & get TOP 2 recommendations.")

with st.sidebar:
    st.header("⚙️ Configuration")
    st.caption(f"OCR Model: {QWEN_MODEL_NAME}")
    st.caption(f"Analysis Model: {LLAMA_MODEL_NAME}")

# Step 1: Upload Requirements → Auto-Generate RFQ
st.header("📋 Step 1: Upload Requirements Document")
uploaded_requirements = st.file_uploader("Upload Requirements PDF", type=["pdf"], key="requirements")

if uploaded_requirements and 'rfq_generated' not in st.session_state:
    with st.spinner("🔄 Extracting requirements, categorizing, and generating professional RFQ PDF..."):
        requirements_text = extract_text_from_file(uploaded_requirements)
        if requirements_text.strip():
            # Extract all data
            deadline = extract_deadline(requirements_text)
            company_info = extract_company_info(requirements_text)
            structured_data = structure_requirements(requirements_text)
            category = categorize_procurement_item(requirements_text)  # ← NEW: Categorize
            
            # Generate RFQ PDF with category
            rfq_pdf = generate_professional_rfq_pdf(structured_data, category)
            
            # Store in session state
            st.session_state.requirements_text = requirements_text
            st.session_state.deadline = deadline
            st.session_state.company_info = company_info
            st.session_state.structured_data = structured_data
            st.session_state.category = category  # ← Store category
            st.session_state.rfq_pdf = rfq_pdf
            st.session_state.rfq_generated = True
            
            st.success(f"✅ Professional RFQ PDF Generated Automatically! (Category: {category})")

# Display RFQ Download if generated
if 'rfq_pdf' in st.session_state:
    st.download_button(
        "⬇️ Download Professional RFQ PDF",
        st.session_state.rfq_pdf,
        file_name="RFQ_Procurement_Assistant.pdf",
        mime="application/pdf"
    )

# Step 2: Upload Vendor Quotations → Auto-Analyze
st.header("📬 Step 2: Upload Vendor Quotations")
uploaded_files = st.file_uploader(
    "Upload Vendor Quotation PDFs", 
    type=["pdf"], 
    accept_multiple_files=True,
    key="vendor_quotes"
)

if uploaded_files and 'analysis_done' not in st.session_state:
    st.session_state.quotations = {}
    for i, uploaded_file in enumerate(uploaded_files):
        vendor_name = f"Vendor {i+1}"
        with st.spinner(f"🔄 Processing {uploaded_file.name}..."):
            quotation_text = extract_text_from_file(uploaded_file)
            if quotation_text.strip():
                st.session_state.quotations[vendor_name] = quotation_text
                st.success(f"✅ {vendor_name} ({uploaded_file.name}) processed successfully.")
            else:
                st.error(f"❌ Failed to extract text from {uploaded_file.name}.")
    
    # Auto-start analysis if requirements exist
    if 'requirements_text' in st.session_state and st.session_state.quotations:
        with st.spinner("🚀 Auto-analyzing quotations and selecting TOP 2 vendors..."):
            analysis_result = analyze_quotations_top2(
                st.session_state.requirements_text,
                st.session_state.quotations
            )
            
            if "error" in analysis_result:
                st.error("❌ Analysis Failed")
                st.json(analysis_result)
            else:
                st.session_state.analysis_result = analysis_result
                st.session_state.analysis_done = True
                st.success("✅ Analysis Complete!")

# Display Results if available
if 'analysis_result' in st.session_state and 'error' not in st.session_state.analysis_result:
    analysis_result = st.session_state.analysis_result
    
    # Display TOP 2 Recommendations
    st.subheader("🥇 TOP 2 Recommended Vendors")
    top2 = analysis_result.get("top_2_recommendations", [])
    for i, rec in enumerate(top2):
        medal = "🥇" if i == 0 else "🥈"
        st.success(f"{medal} **{rec.get('vendor', 'N/A')}** (Score: {rec.get('total_score', 0)}/60)")
        st.write(f"**Reason:** {rec.get('reason', 'No reason provided')}")
        if rec.get("key_advantages"):
            st.write("**Key Advantages:**")
            for advantage in rec.get("key_advantages", []):
                st.write(f"- {advantage}")
    
    # Exception Summary
    if analysis_result.get("exception_summary"):
        st.warning(f"⚠️ **{analysis_result['exception_summary']}**")
    
    # Detailed Analysis per Vendor
    analysis = analysis_result.get("analysis", {})
    for vendor_name, vendor_data in analysis.items():
        with st.expander(f"📈 {vendor_name} - Total Score: {vendor_data.get('total_score', 0)}/60"):
            col1, col2, col3 = st.columns(3)
            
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
            
            with col2:
                st.markdown("**Explanations:**")
                for display_name, key in categories:
                    explanation = vendor_data.get(key, {}).get("explanation", "N/A")
                    st.write(f"**{display_name}:** {explanation}")
            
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
    1. **Upload Requirements PDF** → System auto-extracts info, categorizes item, and generates a professional RFQ PDF.
    2. **Download & Send RFQ** → Send to vendors to collect quotations.
    3. **Upload Vendor Quotations** → System auto-extracts text and starts analysis immediately.
    4. **Get TOP 2 Recommendations** → AI analyzes and recommends best 2 vendors with scores and exceptions.

    Use this to streamline procurement, reduce risk, and make data-driven vendor selections.
    """)