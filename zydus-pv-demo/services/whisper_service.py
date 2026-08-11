import time
import logging
from typing import Optional
from databricks.sdk import WorkspaceClient
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WhisperService:
    def __init__(
        self,
        host: Optional[str] = None,
        profile: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout: int = 120
    ):
        self.host = host
        self.profile = profile
        self.endpoint = endpoint
        self.timeout = timeout
        
        # We don't initialize the WorkspaceClient here to prevent failures during import
        # or when the Streamlit app starts before the environment is fully configured.
        # It's better to instantiate it in the transcribe method or lazily.

    def _validate_config(self):
        if not self.endpoint:
            raise ValueError("DATABRICKS_WHISPER_ENDPOINT is not configured.")

    def _validate_audio(self, audio_bytes: bytes, file_name: str):
        if not audio_bytes:
            raise ValueError("Audio file is empty.")
        
        valid_extensions = {".wav", ".mp3", ".m4a"}
        ext = ""
        if "." in file_name:
            ext = "." + file_name.split(".")[-1].lower()
            
        if ext not in valid_extensions:
            raise ValueError(f"Unsupported file extension '{ext}'. Supported extensions are .wav, .mp3, .m4a.")

    def transcribe(self, audio_bytes: bytes, file_name: str) -> str:
        self._validate_config()
        self._validate_audio(audio_bytes, file_name)
        
        logger.info(f"Authenticating with Databricks (Profile: {self.profile or 'default'})")
        
        try:
            kwargs = {}
            if self.profile:
                kwargs['profile'] = self.profile
            if self.host:
                kwargs['host'] = self.host
                
            w = WorkspaceClient(**kwargs)
            
            token = w.config.token
            if not token:
                auth_headers = w.config.authenticate()
                if "Authorization" in auth_headers:
                    token = auth_headers["Authorization"].split(" ")[1]
            
            if not token:
                raise RuntimeError("Could not obtain Databricks authentication token.")
                
            host = w.config.host
        except Exception as e:
            raise RuntimeError(f"Databricks authentication failed. Error: {str(e)}")

        client = OpenAI(
            api_key=token,
            base_url=f"{host}/serving-endpoints",
            timeout=self.timeout
        )
        
        logger.info(f"Starting transcription for {file_name}")
        start_time = time.time()
        
        try:
            response = client.audio.transcriptions.create(
                model=self.endpoint,
                file=(file_name, audio_bytes)
            )
            
            transcript = response.text
            
            duration = time.time() - start_time
            logger.info(f"Transcription completed for {file_name} in {duration:.2f}s")
            
            return transcript
            
        except Exception as e:
            logger.error(f"Transcription error for {file_name}: {e}")
            raise RuntimeError(f"Databricks Whisper endpoint failed: {e}")
