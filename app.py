import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image, ImageOps
import numpy as np
import os
import groq
import requests
import PyPDF2
from streamlit_mic_recorder import mic_recorder
from gtts import gTTS
import base64
import time
import io
import firebase_admin
from firebase_admin import credentials, firestore

# ==========================================
# FIREBASE FIRESTORE CONFIGURATION
# ==========================================
# Make sure your JSON file is in the same folder as app.py 
# Replace 'your-service-account-file.json' with your actual filename
JSON_PATH = "firebase_key.json" 

if not firebase_admin._apps:
    cred = credentials.Certificate(JSON_PATH)
    firebase_admin.initialize_app(cred)

db = firestore.client()

# ==========================================
# UTILITY: FIRESTORE STORAGE FUNCTION
# ==========================================
def save_chat_to_firebase(role, text):
    """Adds chat data to a Firestore collection"""
    try:
        chat_data = {
            "role": role,
            "content": text,
            "timestamp": firestore.SERVER_TIMESTAMP  # Uses Firebase server time
        }
        # This creates a collection called 'chat_history' and adds a document
        db.collection("chat_history").add(chat_data)
    except Exception as e:
        st.error(f"Firestore Error: {e}")

# ==========================================
# CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="AgriGPT - Farming Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Your existing Groq Key
GROQ_API_KEY = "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" 
try:
    groq_client = groq.Client(api_key=GROQ_API_KEY)
except:
    groq_client = None

# Model Constants
IMG_SIZE = 224
MODEL_PATH = "plant_model.h5"

CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

LANGUAGES = ["English", "Hindi (हिंदी)", "Telugu (తెలుగు)", "Tamil (தமிழ்)", "Kannada (ಕನ್ನಡ)"]

# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def get_base_prompt(language):
    return (
        f"You are AgriGPT, an advanced AI-powered Agriculture Assistant designed to help Indian farmers using Artificial Intelligence. "
        f"Your role is to provide smart, simple, and practical farming guidance in an easy-to-understand way. "
        f"Always explain in very simple language suitable for farmers and provide step-by-step practical solutions. "
        f"Behave like a friendly agriculture expert who supports farmers with smart AI technology. "
        f"IMPORTANT: You MUST respond ONLY in {language}."
    )

def ask_groq(prompt, system_message=""):
    if not groq_client: return "Error: Groq API Key not established."
    try:
        completion = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.1-8b-instant",
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error communicating with AI: {e}"

def generate_audio(text, language):
    lang_codes = {"English": "en", "Hindi (हिंदी)": "hi", "Telugu (తెలుగు)": "te", "Tamil (தமிழ்)": "ta", "Kannada (ಕನ್ನಡ)": "kn"}
    lang_code = lang_codes.get(language, 'en')
    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except: return None

def transcribe_audio(audio_bytes):
    if not groq_client: return None
    try:
        completion = groq_client.audio.transcriptions.create(
            file=("audio.wav", audio_bytes),
            model="whisper-large-v3",
        )
        return completion.text
    except Exception as e:
        st.error(f"Transcription failed: {e}")
        return None

@st.cache_resource
def load_disease_model():
    if os.path.exists(MODEL_PATH):
        try: return load_model(MODEL_PATH)
        except: return None
    return None

def preprocess_image(image):
    if image.mode != "RGB": image = image.convert("RGB")
    image = ImageOps.fit(image, (IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    img_array = img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

# ==========================================
# PAGE: AI CHATBOT & VOICE
# ==========================================
def render_chatbot(language):
    st.header("💬 AI Chatbot & Voice Assistant")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    col1, col2 = st.columns([0.8, 0.2])
    with col1:
        user_input = st.chat_input("Type your farming question here...")
    with col2:
        st.write("Voice:")
        audio_data = mic_recorder(start_prompt="🎙️", stop_prompt="🛑", key='recorder')

    if audio_data and audio_data['bytes']:
        with st.spinner("Transcribing..."):
            text_from_audio = transcribe_audio(audio_data['bytes'])
            if text_from_audio:
                user_input = text_from_audio

    if user_input:
        # Save User Input
        st.session_state.messages.append({"role": "user", "content": user_input})
        save_chat_to_firebase("user", user_input) # FIRESTORE STORE
        
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                sys_prompt = get_base_prompt(language)
                response = ask_groq(user_input, sys_prompt)
                st.markdown(response)
                
                # Save AI Response
                save_chat_to_firebase("assistant", response) # FIRESTORE STORE
                
                audio_bytes = generate_audio(response, language)
                if audio_bytes:
                    st.audio(audio_bytes, format='audio/mp3')

        st.session_state.messages.append({"role": "assistant", "content": response})

# ==========================================
# REMAINING PAGES (PDF, WEATHER, DISEASE, ETC)
# ==========================================
def render_pdf_assistant(language):
    st.header("📄 RAG PDF Assistant")
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")
    if uploaded_file:
        try:
            reader = PyPDF2.PdfReader(uploaded_file)
            pdf_text = "".join([page.extract_text() for page in reader.pages])
            st.success("PDF processed!")
            question = st.text_input("Ask a question based on this PDF:")
            if question:
                with st.spinner("Analyzing..."):
                    sys_prompt = get_base_prompt(language) + " Context: " + pdf_text[:12000]
                    answer = ask_groq(question, sys_prompt)
                    st.markdown(answer)
        except Exception as e: st.error(f"Error: {e}")

def render_weather(language):
    st.header("🌦️ Weather Prediction")
    city = st.text_input("Enter District/City Name:")
    if st.button("Check Weather") and city:
        try:
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
            geo_data = requests.get(geo_url).json()
            if 'results' in geo_data:
                res = geo_data['results'][0]
                lat, lon = res['latitude'], res['longitude']
                w_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m&daily=precipitation_probability_max&timezone=auto"
                w_data = requests.get(w_url).json()
                curr = w_data['current']
                st.metric("Temperature", f"{curr['temperature_2m']} °C")
                advice = ask_groq(f"Weather in {city}: {curr['temperature_2m']}C. Advice?", get_base_prompt(language))
                st.write(advice)
        except Exception as e: st.error(f"Weather Error: {e}")

def render_disease_detection(language):
    st.header("🐛 Crop Disease Detection")
    uploaded_file = st.file_uploader("Select Leaf Image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, width=300)
        if st.button("Diagnose Disease"):
            model = load_disease_model()
            if model:
                processed_img = preprocess_image(image)
                predictions = model.predict(processed_img)
                label = CLASS_NAMES[np.argmax(predictions)].replace("___", " ").replace("_", " ")
                st.success(f"Identified: {label}")
                advice = ask_groq(f"Crop has {label}. Treatment?", get_base_prompt(language))
                st.markdown(advice)
            else: st.info("Demo Mode: Tomato Bacterial Spot.")

def render_recommendations(language):
    st.header("🌾 Crop & Fertilizer Recommendation")
    tab1, tab2 = st.tabs(["Crops", "Fertilizers"])
    with tab1:
        soil = st.selectbox("Soil Type", ["Alluvial", "Black", "Red"])
        if st.button("Recommend Crops"):
            res = ask_groq(f"Best crops for {soil} soil.", get_base_prompt(language))
            st.markdown(res)
    with tab2:
        crop = st.text_input("Crop name for Fertilizer:")
        if st.button("Recommend Fertilizer"):
            res = ask_groq(f"Fertilizer for {crop}", get_base_prompt(language))
            st.markdown(res)

def render_schemes(language):
    st.header("📜 Government Schemes")
    scheme = st.selectbox("Select Scheme:", ["PM-KISAN", "Soil Health Card"])
    if st.button("Get Details"):
        res = ask_groq(f"Explain {scheme}", get_base_prompt(language))
        st.markdown(res)

# ==========================================
# MAIN APP ENTRY
# ==========================================
def main():
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3024/3024476.png", width=120)
    st.sidebar.title("AgriGPT 🌾")
    selected_language = st.sidebar.selectbox("Language", LANGUAGES)
    
    menu = [
        "💬 AI Chatbot & Voice",
        "📄 PDF Assistant",
        "🌦️ Weather Prediction",
        "🐛 Crop Disease Detection",
        "🌾 Crop & Fertilizer Recommendation",
        "📜 Government Schemes"
    ]
    choice = st.sidebar.radio("Go to:", menu)
    
    if choice == "💬 AI Chatbot & Voice": render_chatbot(selected_language)
    elif choice == "📄 PDF Assistant": render_pdf_assistant(selected_language)
    elif choice == "🌦️ Weather Prediction": render_weather(selected_language)
    elif choice == "🐛 Crop Disease Detection": render_disease_detection(selected_language)
    elif choice == "🌾 Crop & Fertilizer Recommendation": render_recommendations(selected_language)
    elif choice == "📜 Government Schemes": render_schemes(selected_language)

if __name__ == "__main__":
    main()