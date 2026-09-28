from pathlib import Path
import time
import streamlit as st
from loguru import logger

from config.logging_setup import setup_logging
from services.pv_analysis_service import PVAnalysisService
from services.whisper_service import WhisperService
from config import settings

setup_logging()
logger.info("Streamlit app module loaded")

# Page configuration
st.set_page_config(
    page_title="Zydus PV AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Professional Enterprise Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header styling */
    .brand-header {
        background: linear-gradient(90deg, #1E3A8A 0%, #3B82F6 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .brand-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .brand-subtitle {
        font-size: 1.1rem;
        font-weight: 400;
        opacity: 0.9;
        margin-top: 0.5rem;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .status-badge.high { background-color: #FEE2E2; color: #991B1B; border: 1px solid #F87171; }
    .status-badge.medium { background-color: #FEF3C7; color: #92400E; border: 1px solid #FBBF24; }
    .status-badge.low { background-color: #D1FAE5; color: #065F46; border: 1px solid #34D399; }
    
    /* Custom container padding */
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1F2937;
        margin-bottom: 1rem;
        border-bottom: 2px solid #E5E7EB;
        padding-bottom: 0.5rem;
    }
    
    /* Override Streamlit Metric styling to be readable and allow wrapping */
    div[data-testid="stMetricValue"] {
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# UI: Sidebar (System Config & Status)
# ---------------------------------------------------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1b/Zydus_Lifesciences_logo.svg/512px-Zydus_Lifesciences_logo.svg.png", width=150)
    st.markdown("### System Architecture")
    
    st.markdown("**(1) Audio Intake**")
    st.caption("Secure File Upload")
    
    st.markdown("**(2) Transcription Engine**")
    st.caption(f"Backend: {settings.WHISPER_BACKEND}")
    st.caption(f"Model: {settings.HF_WHISPER_MODEL}")
    
    st.markdown("**(3) Medical AI (Databricks)**")
    st.caption(f"LLM: {settings.DATABRICKS_LLM_MODEL}")
    
    st.divider()
    if st.button("🔄 Reset Environment", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ---------------------------------------------------------
# UI: Header
# ---------------------------------------------------------
st.markdown("""
<div class="brand-header">
    <div class="brand-title">🧬 Pharmacovigilance AI Engine</div>
    <div class="brand-subtitle">Automated Voice-to-Insight pipeline for Adverse Event Detection</div>
</div>
""", unsafe_allow_html=True)

# Initialize Session State
if "processing_started" not in st.session_state:
    st.session_state.processing_started = False
if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "pv_result" not in st.session_state:
    st.session_state.pv_result = None

# ---------------------------------------------------------
# UI: Input Section
# ---------------------------------------------------------
if not st.session_state.processing_started and not st.session_state.analysis_complete:
    with st.container(border=True):
        st.markdown('<div class="section-title">Case Intake</div>', unsafe_allow_html=True)
        st.markdown("Upload a patient call recording to process the conversation and generate an automated adverse event report.")
        
        uploaded_file = st.file_uploader("Upload Patient Call (Audio)", type=["wav", "mp3", "m4a"])
        if uploaded_file and st.button("Process Uploaded Call", type="primary"):
            st.session_state.audio_bytes = uploaded_file.getvalue()
            st.session_state.audio_name = uploaded_file.name
            st.session_state.processing_started = True
            st.rerun()

# ---------------------------------------------------------
# UI: Pipeline Execution
# ---------------------------------------------------------
if st.session_state.processing_started and not st.session_state.analysis_complete:
    st.markdown('<div class="section-title">Live Processing Pipeline</div>', unsafe_allow_html=True)
    
    with st.status("Initializing AI Pipeline...", expanded=True) as status:
        try:
            # Step 1: Transcription
            st.write("🎧 Transcribing audio with Whisper Engine...")
            whisper_service = WhisperService(
                host=settings.DATABRICKS_HOST,
                profile=settings.DATABRICKS_PROFILE,
                endpoint=settings.DATABRICKS_WHISPER_ENDPOINT,
                timeout=settings.DATABRICKS_REQUEST_TIMEOUT,
                backend=settings.WHISPER_BACKEND,
                hf_model_id=settings.HF_WHISPER_MODEL,
                hf_device=settings.HF_WHISPER_DEVICE,
            )
            transcript = whisper_service.transcribe(
                audio_bytes=st.session_state.audio_bytes,
                file_name=st.session_state.audio_name,
            )
            st.session_state.transcript = transcript
            st.write("✅ Transcription Complete.")
            
            status.update(label="Pipeline Execution Complete!", state="complete", expanded=False)
            time.sleep(1) # Brief pause before showing results
            st.session_state.analysis_complete = True
            st.rerun()
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            status.update(label=f"Pipeline Error: {str(e)}", state="error", expanded=True)

# ---------------------------------------------------------
# UI: Dashboard Results
# ---------------------------------------------------------
if st.session_state.analysis_complete:
    
    st.markdown('<div class="section-title">Transcription Results</div>', unsafe_allow_html=True)
    
    # Transcript evidence
    with st.container(border=True):
        st.markdown(f"> *{st.session_state.transcript}*")
        if st.session_state.get("audio_bytes"):
            st.audio(st.session_state.audio_bytes)
