from pathlib import Path

import streamlit as st
from loguru import logger

from config.logging_setup import setup_logging
from services.pv_analysis_service import PVAnalysisService  # noqa: F401 — reserved for Phase 3
from services.whisper_service import WhisperService

setup_logging()
logger.info("Streamlit app module loaded")

# Page configuration
st.set_page_config(
    page_title="Zydus Pharmacovigilance AI",
    page_icon="💊",
    layout="wide",
)

# Main Title and Subtitle
st.title("💊 Zydus Pharmacovigilance AI")
st.subheader("Voice-to-Insight Adverse Event Detection Demo")

# Sidebar
with st.sidebar:
    st.header("Pipeline")
    st.write("✓ Audio Upload")
    st.write("✓ Whisper Transcription — local HF / Databricks")
    st.write("○ PV AI Analysis — Phase 3")
    st.write("○ Case Summary & Triage — Phase 4")
    from config import settings as _settings

    st.caption(f"Backend: {_settings.WHISPER_BACKEND}")
    st.caption(f"HF model: {_settings.HF_WHISPER_MODEL}")

st.divider()

# Audio Upload
st.header("Upload Medical-Information Call")
uploaded_file = st.file_uploader("Upload medical-information call", type=["wav", "mp3", "m4a"])

AUDIO_DIR = Path("data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

if uploaded_file is not None:
    file_path = AUDIO_DIR / uploaded_file.name
    try:
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        logger.info(
            "Audio saved | path={} | name={} | type={} | size_bytes={}",
            file_path.resolve(),
            uploaded_file.name,
            uploaded_file.type,
            uploaded_file.size,
        )
    except OSError as exc:
        logger.opt(exception=True).error(
            "Failed to save uploaded audio | path={} | name={} | error={}",
            file_path,
            uploaded_file.name,
            exc,
        )
        st.error(f"Failed to save uploaded file: {exc}")

    st.write(f"**Filename:** {uploaded_file.name}")
    st.write(f"**Type:** {uploaded_file.type}")
    file_size_kb = uploaded_file.size / 1024
    st.write(f"**Size:** {file_size_kb:.2f} KB")
    st.audio(uploaded_file)

# Initialize Session State
if "transcript" not in st.session_state:
    st.session_state["transcript"] = None
if "transcription_error" not in st.session_state:
    st.session_state["transcription_error"] = None

# Process Button
if st.button("🚀 Process Call"):
    if uploaded_file is None:
        logger.warning("Process Call clicked with no audio uploaded")
        st.warning("Please upload an audio file first.")
    else:
        st.session_state["transcription_error"] = None
        st.session_state["transcript"] = None
        logger.info(
            "Process Call started | file={} | size_bytes={}",
            uploaded_file.name,
            uploaded_file.size,
        )

        with st.spinner("Transcribing audio..."):
            try:
                from config import settings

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
                    audio_bytes=uploaded_file.getvalue(),
                    file_name=uploaded_file.name,
                )
                st.session_state["transcript"] = transcript
                logger.info(
                    "UI transcription success | file={} | transcript_chars={} | backend={}",
                    uploaded_file.name,
                    len(transcript),
                    settings.WHISPER_BACKEND,
                )

            except Exception as exc:
                # Full stack + locals to error log / console (diagnose=True)
                logger.opt(exception=True).error(
                    "UI transcription failed end-to-end | file={} | size_bytes={} | "
                    "error_type={} | error={}",
                    uploaded_file.name,
                    uploaded_file.size,
                    type(exc).__name__,
                    exc,
                )
                st.session_state["transcription_error"] = str(exc)
                st.error("❌ Transcription failed")

st.divider()

# Placeholder Results
st.header("🎙️ TRANSCRIPT")
if st.session_state["transcription_error"]:
    st.error(st.session_state["transcription_error"])
elif st.session_state["transcript"]:
    st.success("✓ Transcription completed")
    st.text_area("Transcript Output", st.session_state["transcript"], height=200)
else:
    st.write("Waiting for Whisper transcription...")

st.divider()

st.header("🔎 PV CLASSIFICATION")
st.write("Waiting for AI classification...")

st.divider()

st.header("📋 EXTRACTED INFORMATION")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.write("**Drug**")
    st.write("—")
with col2:
    st.write("**Reported Symptom**")
    st.write("—")
with col3:
    st.write("**Severity**")
    st.write("—")
with col4:
    st.write("**Patient Age**")
    st.write("—")

st.divider()

st.header("📝 CASE SUMMARY")
st.write("Waiting for case summarization...")

st.divider()

st.header("🚨 PV PRIORITY")
st.write("Waiting for PV triage...")
