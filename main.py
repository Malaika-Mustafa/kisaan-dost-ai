# main.py
"""
Farmer Visual Question Answering System
Using Google Gemini 2.0 Flash for Image + Text Analysis
"""


import os
from dotenv import load_dotenv
import google.generativeai as genai
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from typing import Optional
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize FastAPI
app = FastAPI(title="Kisaan Dost AI")

# CORS for frontend (tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to your frontend origin in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini API from env var (do NOT hardcode your key)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable not set. Please set it before starting the app.")
genai.configure(api_key=GEMINI_API_KEY)

# If you have a database, use DATABASE_URL env var
# Example usage for SQLAlchemy (use in your DB module):
# DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./local.db")
# engine = create_engine(DATABASE_URL)
# SessionLocal = sessionmaker(...)

FARMING_CONTEXT = """You are an expert agricultural advisor for Pakistani farmers. 
You analyze farm images and answer questions with:
1. Disease/Pest Identification: Identify issues from visual symptoms
2. Treatment Recommendations: Provide organic and chemical solutions
3. Preventive Measures: Suggest prevention strategies
4. Local Context: Consider Pakistan's climate, seasons, and available resources
5. Bilingual Support: Respond in Urdu
6. Actionable Advice: Give specific, practical steps farmers can take

Always structure answers as:
- مسئلہ کی شناخت
- وجہ
- حل (مرحلہ وار)
- بچاؤ کے طریقے
- اضافی مشورے
"""

def analyze_farm_image(image: Image.Image, question: str) -> dict:
    """
    Analyze farm image with question using Gemini Vision
    Returns dict with answer in Urdu
    """
    try:
        # Initialize Gemini Vision model
        model = genai.GenerativeModel('gemini-2.0-flash-exp')

        # Ensure image is transformed to a format Gemini accepts (PIL image is ok)
        # Prepare the prompt (force Urdu)
        enhanced_prompt = f"""{FARMING_CONTEXT}

**Image Context**: پاکستانی کسان کی فراہم کردہ زرعی تصویر
**Farmer's Question (in Urdu or English)**: {question}

براہ کرم تصویر کا تفصیلی تجزیہ کریں اور مکمل جواب اردو میں دیں۔
جواب درج ذیل ترتیب میں ہو:
- مسئلہ کی شناخت
- وجہ
- حل (مرحلہ وار)
- بچاؤ کے طریقے
- اضافی مشورے
"""

        # Generate response with image and text
        response = model.generate_content([enhanced_prompt, image])
        text = getattr(response, "text", None) or response.get("text", "")

        return {
            "success": True,
            "answer": text,
            "model": "gemini-2.0-flash",
            "confidence": "high"
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "answer": "معاف کریں، میں تصویر کا تجزیہ نہیں کر سکا۔ دوبارہ کوشش کریں۔"
        }

def detect_language(text: str) -> str:
    """Simple language detection"""
    urdu_chars = set('ابتثجحخدذرزسشصضطظعغفقکگلمنوہیےآأإئؤ')
    text_chars = set(text)
    if len(urdu_chars & text_chars) > 0:
        return "urdu"
    return "english"

@app.post("/api/analyze-crop")
async def analyze_crop_image(
    image: UploadFile = File(...),
    question: str = Form(...),
    language: Optional[str] = Form("auto")
):
    """
    Main endpoint for visual Q&A
    """
    try:
        # Read and process image
        image_data = await image.read()
        pil_image = Image.open(io.BytesIO(image_data)).convert("RGB")

        # We force Urdu for all outputs, but still detect language for metadata if needed
        if language == "auto":
            language = detect_language(question)

        # Analyze with Gemini - note we no longer pass language param because responses are forced to Urdu
        result = analyze_farm_image(pil_image, question)

        # Add metadata
        result["metadata"] = {
            "image_size": pil_image.size,
            "image_format": pil_image.format,
            "question_language": language,
            "question": question
        }

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/quick-diagnosis")
async def quick_crop_diagnosis(image: UploadFile = File(...)):
    """
    Quick disease/health diagnosis without specific question
    """
    try:
        image_data = await image.read()
        pil_image = Image.open(io.BytesIO(image_data)).convert("RGB")

        auto_question = """اس فصل کی تصویر کا جائزہ لیں اور فراہم کریں:
1. فصل کی شناخت (یہ کون سی فصل ہے؟)
2. صحت کی حالت (صحت مند، بیمار، کیٹلی، غذائی کمی)
3. مخصوص مسائل جو دکھائی دے رہے ہیں
4. سفارش کردہ اقدامات
5. ہنگامی درجے (کم، درمیانہ، زیادہ)

براہ کرم اردو میں واضح، منظم انداز میں جواب دیں۔"""

        result = analyze_farm_image(pil_image, auto_question)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {
        "service": "KisanAI Visual Q&A API",
        "version": "1.0",
        "endpoints": {
            "/api/analyze-crop": "Upload image + ask question",
            "/api/quick-diagnosis": "Upload image for automatic diagnosis"
        },
        "supported_languages": ["Urdu", "English"],
        "model": "Google Gemini 2.0 Flash"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=True)
