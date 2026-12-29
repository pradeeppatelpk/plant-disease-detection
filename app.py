import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from datetime import datetime

# Import custom advisory module from src folder
from src.advisory import get_advisory

# --- Page Configuration ---
st.set_page_config(
    page_title="AgriVision AI | Plant Pathology & Advisory System",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Professional Custom CSS Styling (Solid Theme & 2-Image Slideshow) ---
st.markdown("""
    <style>
    /* Clean Professional Solid Background */
    .stApp {
        background-color: #f4f6f8;
    }
    
    /* Main Content Container Card */
    .block-container {
        background-color: #ffffff;
        padding: 3rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        margin-top: 2rem;
        margin-bottom: 2rem;
    }

    /* Header Styling */
    h1, h2, h3 {
        color: #1b4332;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    
    /* Status Badges */
    .badge-diseased {
        background-color: #ffe5e5;
        color: #d90429;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
    .badge-healthy {
        background-color: #e8f5e9;
        color: #2b9348;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }

    /* --- Running Slideshow CSS (2 Images) --- */
    .slider-container {
        position: relative;
        width: 100%;
        height: 220px;
        overflow: hidden;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .slide {
        position: absolute;
        width: 100%;
        height: 100%;
        opacity: 0;
        animation: sfade 8s infinite;
    }
    .slide img {
        width: 100%;
        height: 220px;
        object-fit: cover;
        border-radius: 12px;
    }
    .slide:nth-child(1) { animation-delay: 0s; }
    .slide:nth-child(2) { animation-delay: 4s; }

    @keyframes sfade {
        0% { opacity: 0; }
        15% { opacity: 1; }
        45% { opacity: 1; }
        60% { opacity: 0; }
        100% { opacity: 0; }
    }
    </style>
""", unsafe_allow_html=True)

# --- Load Model with Caching ---
@st.cache_resource
def load_model():
    model_path = "model/plant_disease_model.h5"
    if not os.path.exists(model_path):
        return None
    model = tf.keras.models.load_model(model_path)
    return model

# Load class names based on dataset folder pathing
@st.cache_data
def get_class_names():
    DATA_DIR = "dataset/plants/"
    if os.path.exists(DATA_DIR):
        classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
        return classes
    return []

# --- Sidebar Professional Navigation & Info ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/plant-under-rain.png", width=65)
    st.title("AgriVision AI")
    st.markdown("**Enterprise Crop Diagnostics Suite**")
    st.divider()
    
    st.subheader("System Status")
    model_check = load_model()
    if model_check is not None:
        st.success("● Neural Engine Active (EfficientNet-B3)")
    else:
        st.error("● Neural Engine Offline")
        
    st.subheader("Guidelines")
    st.markdown("""
    1. Upload high-resolution leaf images.
    2. Ensure adequate lighting and minimal shadow.
    3. Focus on single-leaf specimens for peak accuracy.
    """)
    st.divider()
    st.caption(f"Secure Environment | v2.4.0\nTimestamp: {datetime.now().strftime('%Y-%m-%d')}")

# --- Main App Header with Logo ---
col_logo, col_title = st.columns([0.12, 0.88], gap="small")
with col_logo:
    st.image("https://img.icons8.com/color/96/plant-under-rain.png", width=70)
with col_title:
    st.title("AgriVision AI | Plant Health Diagnostics")

st.markdown("Advanced computer vision framework designed for rapid crop pathology identification, severity mapping, and targeted biological/chemical intervention planning.")

# --- Running Image Slideshow Banner (2 Images - First Image Removed) ---
st.markdown("""
<div class="slider-container">
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1585320806297-9794b3e4eeae?q=80&w=1200&auto=format&fit=crop" alt="Crop Health Inspection">
    </div>
    <div class="slide">
        <img src="https://images.unsplash.com/photo-1625246333195-78d9c38ad449?q=80&w=1200&auto=format&fit=crop" alt="Agricultural Technology">
    </div>
</div>
""", unsafe_allow_html=True)

# --- Main Logic ---
model = load_model()
class_names = get_class_names()

if model is None:
    st.warning("⚠️ Trained model weights not found at `model/plant_disease_model.h5`.")
    st.info("Please initialize your weights directory or run training scripts to enable live processing.")
    
    uploaded_file = st.file_uploader("Upload Specimen Image (Demo Mode)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Specimen", use_container_width=True)
        st.error("Prediction matrix inactive: Weights missing.")
else:
    uploaded_file = st.file_uploader("Select or Drag Leaf Specimen Image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1.2], gap="large")
        
        with col1:
            st.subheader("Input Specimen View")
            image = Image.open(uploaded_file)
            st.image(image, caption="Captured Leaf Image", use_container_width=True)
            
            # Quick Image Metadata
            img_width, img_height = image.size
            st.caption(f"Resolution: {img_width}x{img_height} px | Format: {image.format}")
            
        with col2:
            st.subheader("Diagnostic Intelligence Matrix")
            with st.spinner("Executing deep learning feature extraction..."):
                # Convert image to RGB
                image_rgb = image.convert("RGB")
                
                # Heuristic Background & Non-Leaf Validation
                img_np = np.array(image_rgb.resize((100, 100)))
                r_mean, g_mean, b_mean = np.mean(img_np, axis=(0, 1))
                is_non_plant_background = (g_mean < 40) or (g_mean < r_mean and g_mean < b_mean) or (r_mean > 230 and g_mean > 230 and b_mean > 230)
                
                # Preprocess for model inference
                img_resized = image_rgb.resize((224, 224))
                img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
                img_array = np.expand_dims(img_array, axis=0)
                
                # Prediction inference
                predictions = model.predict(img_array)
                predicted_idx = np.argmax(predictions[0])
                confidence = float(np.max(predictions[0])) * 100
                
                # Confidence Thresholding
                CONFIDENCE_THRESHOLD = 75.0 
                
                if class_names and predicted_idx < len(class_names):
                    raw_class_name = class_names[predicted_idx]
                else:
                    raw_class_name = f"Class_{predicted_idx}"
                
                is_background_class = "background" in raw_class_name.lower() or "without_leaves" in raw_class_name.lower()
                
                # Fetch advisory details from src/advisory.py
                advisory = get_advisory(raw_class_name)
                
                # Clean up crop and disease titles if needed
                if "___" in raw_class_name:
                    extracted_crop = raw_class_name.split("___")[0].replace("_", " ")
                    extracted_disease = raw_class_name.split("___")[1].replace("_", " ")
                    if advisory.get("crop") == "Unknown Crop" or advisory.get("crop") == "Target Crop":
                        advisory["crop"] = extracted_crop
                    if advisory.get("disease") == "Unknown Disease":
                        advisory["disease"] = extracted_disease

            # Evaluation Gate
            if is_non_plant_background or is_background_class:
                st.warning("⚠ **Validation Warning: Background / Non-Leaf Matter Identified**")
                st.error("The uploaded asset does not display authentic foliage. Please provide a clear target leaf specimen.")
                
                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    st.metric(label="Predicted Diagnosis", value="Null")
                with m_col2:
                    st.metric(label="Affected Crop", value="Null")
                st.metric(label="Inference Confidence", value=f"{confidence:.2f}%")
                
            elif confidence < CONFIDENCE_THRESHOLD:
                st.warning("⚠️ **Low Statistical Certainty**")
                st.error(f"Inference confidence score ({confidence:.2f}%) falls below threshold tolerance ({CONFIDENCE_THRESHOLD}%). Please submit a higher quality focus photo.")
                st.metric(label="Inference Confidence", value=f"{confidence:.2f}% (Rejected)")
                
            else:
                # Professional Metrics UI
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.metric(label="Target Diagnosis", value=advisory["disease"])
                    st.metric(label="Host Crop Category", value=advisory["crop"])
                with res_col2:
                    st.metric(label="Model Certainty", value=f"{confidence:.2f}%")
                    status_type = advisory["status"].upper()
                    if status_type == "DISEASED":
                        st.markdown(f"**Pathology State:** <span class='badge-diseased'>{status_type}</span>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"**Pathology State:** <span class='badge-healthy'>{status_type}</span>", unsafe_allow_html=True)
                
                # Visual Progress Bar for Confidence
                st.progress(int(confidence), text=f"Confidence Index: {confidence:.2f}%")

                # --- Detailed Advisory Protocols ---
                st.divider()
                st.subheader("📋 Professional Agronomic Advisory Protocol")
                
                tab1, tab2, tab3, tab4 = st.tabs(["Pathology Overview", "Symptomatology", "Treatment Protocol", "Prevention Plan"])
                
                with tab1:
                    st.markdown("#### Clinical Description")
                    st.write(advisory["description"])
                    
                with tab2:
                    st.markdown("#### Key Visual Identifiers:")
                    for symptom in advisory["symptoms"]:
                        st.markdown(f"- {symptom}")
                        
                with tab3:
                    t_col1, t_col2 = st.columns(2)
                    with t_col1:
                        st.markdown("##### 🌿 Organic & Biological Remedies")
                        for remedy in advisory["organic_treatment"]:
                            st.markdown(f"- {remedy}")
                    with t_col2:
                        st.markdown("##### 💊 Recommended Chemical Medicines & Dosages")
                        for chem in advisory["chemical_treatment"]:
                            st.markdown(f"💊 **{chem}**")
                        st.info("💡 *Always wear protective gear and follow agricultural safety guidelines when handling chemical pesticides.*")
                            
                with tab4:
                    st.markdown("#### Long-term Epidemiological Defense:")
                    for prev in advisory["prevention"]:
                        st.markdown(f"- {prev}")
                        
                # --- Export Report Button ---
                st.divider()
                report_content = f"""
--- AGRI-VISION AI DIAGNOSTIC REPORT ---
Generated Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
--------------------------------------------------
Host Crop: {advisory['crop']}
Diagnosis: {advisory['disease']}
Status: {advisory['status']}
Model Confidence: {confidence:.2f}%
--------------------------------------------------
DESCRIPTION:
{advisory['description']}

ORGANIC REMEDIES:
{chr(10).join(['* ' + r for r in advisory['organic_treatment']])}

CHEMICAL MEDICINE PRESCRIPTIONS & DOSAGES:
{chr(10).join(['* ' + c for c in advisory['chemical_treatment']])}

PREVENTIVE MEASURES:
{chr(10).join(['* ' + p for p in advisory['prevention']])}
--------------------------------------------------
"""
                st.download_button(
                    label="📥 Download Official Diagnostic Report (.txt)",
                    data=report_content,
                    file_name=f"AgriReport_{advisory['crop']}_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain"
                )