import os
import pytest
from pathlib import Path
from config import settings
from services.whisper_service import WhisperService

RUN_DATABRICKS_INTEGRATION_TEST = os.getenv("RUN_DATABRICKS_INTEGRATION_TEST", "false").lower() == "true"

@pytest.mark.skipif(not RUN_DATABRICKS_INTEGRATION_TEST, reason="RUN_DATABRICKS_INTEGRATION_TEST is not true")
def test_whisper_databricks_integration():
    """
    Optional integration test that calls the real Databricks endpoint.
    To run:
    RUN_DATABRICKS_INTEGRATION_TEST=true pytest tests/test_whisper_integration.py -s
    """
    
    # Check that settings are actually loaded
    assert settings.DATABRICKS_HOST, "DATABRICKS_HOST is not set"
    assert settings.DATABRICKS_PROFILE, "DATABRICKS_PROFILE is not set"
    assert settings.DATABRICKS_WHISPER_ENDPOINT, "DATABRICKS_WHISPER_ENDPOINT is not set"
    
    audio_path = Path("data/audio/zydus_pv_call_04_demo.wav")
    assert audio_path.exists(), f"Sample audio file {audio_path} not found"
    
    audio_bytes = audio_path.read_bytes()
    
    service = WhisperService(
        host=settings.DATABRICKS_HOST,
        profile=settings.DATABRICKS_PROFILE,
        endpoint=settings.DATABRICKS_WHISPER_ENDPOINT,
        timeout=settings.DATABRICKS_REQUEST_TIMEOUT
    )
    
    print("\n--- Starting Databricks Whisper Integration Test ---")
    print(f"Endpoint: {settings.DATABRICKS_WHISPER_ENDPOINT}")
    
    transcript = service.transcribe(audio_bytes, audio_path.name)
    
    print("\n--- Transcription Result ---")
    print(transcript)
    print("----------------------------\n")
    
    assert transcript, "Transcript should not be empty"
    # Basic check to see if we got some relevant medical text
    transcript_lower = transcript.lower()
    assert "neurozid" in transcript_lower or "severe rash" in transcript_lower or "facial swelling" in transcript_lower or "hospital" in transcript_lower or "54" in transcript_lower, "Transcript does not seem to contain expected key phrases."
