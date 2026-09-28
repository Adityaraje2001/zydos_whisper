"""Whisper transcription via Databricks Model Serving and/or local Hugging Face."""

from __future__ import annotations

import base64
import os
import time
import requests
from typing import Any, Optional

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError, NotFound, PermissionDenied
from loguru import logger

from config.logging_setup import setup_logging
from services.local_whisper import transcribe_local

setup_logging()

VALID_BACKENDS = {"auto", "databricks", "local", "groq"}


class WhisperService:
    def __init__(
        self,
        host: Optional[str] = None,
        profile: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout: int = 120,
        backend: str = "auto",
        hf_model_id: str = "openai/whisper-large-v3-turbo",
        hf_device: str = "auto",
    ):
        if host:
            from urllib.parse import urlparse
            parsed = urlparse(host.strip().strip('"').strip("'"))
            if parsed.scheme and parsed.netloc:
                self.host = f"{parsed.scheme}://{parsed.netloc}"
            else:
                self.host = host.rstrip("/")
        else:
            self.host = None
        self.profile = profile
        self.endpoint = endpoint
        self.timeout = timeout
        self.backend = (backend or "auto").strip().lower()
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid WHISPER_BACKEND={backend!r}. Use one of: {sorted(VALID_BACKENDS)}"
            )
        self.hf_model_id = hf_model_id
        self.hf_device = hf_device
        logger.debug(
            "WhisperService created | backend={} | host={} | profile={} | endpoint={} | "
            "hf_model={} | hf_device={} | timeout={}s",
            self.backend,
            self.host,
            profile,
            endpoint,
            hf_model_id,
            hf_device,
            timeout,
        )

    def _validate_databricks_config(self) -> None:
        if not self.endpoint:
            logger.error("Whisper config invalid: DATABRICKS_WHISPER_ENDPOINT is not set")
            raise ValueError("DATABRICKS_WHISPER_ENDPOINT is not configured.")

    def _validate_audio(self, audio_bytes: bytes, file_name: str) -> None:
        if not audio_bytes:
            logger.error("Audio validation failed: empty payload | file={}", file_name)
            raise ValueError("Audio file is empty.")

        valid_extensions = {".wav", ".mp3", ".m4a"}
        ext = ""
        if "." in file_name:
            ext = "." + file_name.split(".")[-1].lower()

        if ext not in valid_extensions:
            logger.error(
                "Audio validation failed: unsupported extension={!r} | file={} | allowed={}",
                ext,
                file_name,
                sorted(valid_extensions),
            )
            raise ValueError(
                f"Unsupported file extension '{ext}'. Supported extensions are .wav, .mp3, .m4a."
            )

        logger.debug(
            "Audio validated | file={} | size_bytes={} | ext={}",
            file_name,
            len(audio_bytes),
            ext,
        )

    def _client(self) -> WorkspaceClient:
        from databricks.sdk.config import Config
        kwargs: dict[str, Any] = {
            "http_timeout_seconds": self.timeout,
            "retry_timeout_seconds": self.timeout,
        }
        if self.profile:
            kwargs["profile"] = self.profile
        if self.host:
            kwargs["host"] = self.host
        return WorkspaceClient(config=Config(**kwargs))

    def _get_auth_token(self) -> str:
        """Resolve a bearer token via Databricks unified auth (profile / OAuth)."""
        logger.info(
            "Authenticating with Databricks | profile={} | host={}",
            self.profile or "default",
            self.host or "(from profile)",
        )
        try:
            w = self._client()
            token = w.config.token
            if not token:
                auth_headers = w.config.authenticate()
                logger.debug("Auth headers keys: {}", list(auth_headers.keys()))
                if "Authorization" in auth_headers:
                    token = auth_headers["Authorization"].split(" ")[1]

            if not token:
                raise RuntimeError("Could not obtain Databricks authentication token.")

            logger.info("Databricks authentication succeeded | host={}", w.config.host)
            return token
        except Exception as exc:
            logger.opt(exception=True).error(
                "Databricks authentication failed | profile={} | host={} | error_type={} | error={}",
                self.profile,
                self.host,
                type(exc).__name__,
                exc,
            )
            hint = ""
            err_text = str(exc)
            if "has no" in err_text and "profile configured" in err_text:
                hint = (
                    " DATABRICKS_PROFILE must match a section name in ~/.databrickscfg "
                    "(e.g. adb-7488500312027058) — not the full workspace host."
                )
            raise RuntimeError(
                f"Databricks authentication failed. Error: {exc}.{hint}"
            ) from exc

    def _build_request(
        self, audio_bytes: bytes, file_name: str, token: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Build Marketplace Whisper invocations request (JSON + base64 audio)."""
        if not self.host:
            raise ValueError("DATABRICKS_HOST is not configured.")

        url = f"{self.host}/serving-endpoints/{self.endpoint}/invocations"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
        payload = {"dataframe_records": [audio_b64]}
        logger.debug(
            "Built Whisper request | url={} | file={} | b64_chars={}",
            url,
            file_name,
            len(audio_b64),
        )
        return url, headers, payload

    def _parse_response(self, body: Any) -> str:
        """Parse Marketplace Whisper response: predictions / text / transcript."""
        if hasattr(body, "predictions"):
            predictions = body.predictions
            if isinstance(predictions, list) and predictions:
                return str(predictions[0])
            if predictions is not None:
                return str(predictions)

        if isinstance(body, dict):
            if "predictions" in body:
                predictions = body["predictions"]
                if isinstance(predictions, list) and predictions:
                    return str(predictions[0])
                return str(predictions)
            if "text" in body:
                return str(body["text"])
            if "transcript" in body:
                return str(body["transcript"])

        logger.error("Unexpected Whisper response shape | body={!r}", body)
        raise ValueError(f"Unexpected response from Whisper endpoint: {body!r}")

    def _map_http_error(self, status_code: int, response_text: str) -> RuntimeError:
        if status_code == 401:
            return RuntimeError(
                f"Databricks authentication failed (HTTP 401): {response_text}"
            )
        if status_code == 403:
            return RuntimeError(
                f"Access denied to Whisper endpoint (HTTP 403): {response_text}"
            )
        if status_code == 404:
            return RuntimeError(
                "Whisper serving endpoint was not found (HTTP 404). "
                f"Endpoint '{self.endpoint}' is not deployed. Details: {response_text}"
            )
        if status_code == 429:
            return RuntimeError(
                f"Whisper endpoint rate limit reached (HTTP 429): {response_text}"
            )
        if status_code >= 500:
            return RuntimeError(
                f"Whisper endpoint server error (HTTP {status_code}): {response_text}"
            )
        return RuntimeError(
            f"Whisper endpoint failed (HTTP {status_code}): {response_text}"
        )

    def _transcribe_databricks(self, audio_bytes: bytes, file_name: str) -> str:
        self._validate_databricks_config()
        self._get_auth_token()

        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
        logger.info(
            "Calling Databricks Whisper endpoint | endpoint={} | file={} | b64_chars={}",
            self.endpoint,
            file_name,
            len(audio_b64),
        )
        start_time = time.perf_counter()

        w = self._client()
        try:
            # Validate endpoint status to fail fast if not deployed or access is denied
            w.serving_endpoints.get(name=self.endpoint)
            response = w.serving_endpoints.query(
                name=self.endpoint,
                dataframe_records=[audio_b64],
            )
        except NotFound as exc:
            logger.opt(exception=True).error(
                "Whisper endpoint not found | endpoint={}", self.endpoint
            )
            raise self._map_http_error(404, str(exc)) from exc
        except PermissionDenied as exc:
            logger.opt(exception=True).error(
                "Whisper endpoint access denied | endpoint={}", self.endpoint
            )
            raise self._map_http_error(403, str(exc)) from exc
        except DatabricksError as exc:
            status = getattr(exc, "error_code", None) or getattr(exc, "status", None)
            logger.opt(exception=True).error(
                "Whisper query DatabricksError | endpoint={} | status={} | error={}",
                self.endpoint,
                status,
                exc,
            )
            message = str(exc)
            lower = message.lower()
            if "401" in lower or "unauthor" in lower:
                raise self._map_http_error(401, message) from exc
            if "429" in lower or "rate" in lower:
                raise self._map_http_error(429, message) from exc
            if "500" in lower or "503" in lower or "internal" in lower:
                raise self._map_http_error(500, message) from exc
            raise RuntimeError(f"Databricks Whisper endpoint failed: {exc}") from exc

        transcript = self._parse_response(response)
        logger.info(
            "Databricks transcription completed | file={} | duration_s={:.2f} | transcript_chars={}",
            file_name,
            time.perf_counter() - start_time,
            len(transcript),
        )
        return transcript

    def _transcribe_groq(self, audio_bytes: bytes, file_name: str) -> str:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set")
            
        logger.info("Calling Groq Whisper API | file={}", file_name)
        start_time = time.perf_counter()
        
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (file_name, audio_bytes)},
            data={"model": "whisper-large-v3", "response_format": "text"},
            timeout=self.timeout
        )
        
        if response.status_code != 200:
            logger.error("Groq API error: {}", response.text)
            response.raise_for_status()
            
        logger.info(
            "Groq transcription completed | duration_s={:.2f}",
            time.perf_counter() - start_time
        )
        return response.text

    def _transcribe_local(self, audio_bytes: bytes, file_name: str) -> str:
        return transcribe_local(
            audio_bytes=audio_bytes,
            file_name=file_name,
            model_id=self.hf_model_id,
            device=self.hf_device,
        )

    def transcribe(self, audio_bytes: bytes, file_name: str) -> str:
        logger.info(
            "Transcription requested | backend={} | file={} | size_bytes={} | "
            "endpoint={} | hf_model={}",
            self.backend,
            file_name,
            len(audio_bytes) if audio_bytes else 0,
            self.endpoint,
            self.hf_model_id,
        )

        try:
            self._validate_audio(audio_bytes, file_name)

            if self.backend == "local":
                return self._transcribe_local(audio_bytes, file_name)

            if self.backend == "databricks":
                return self._transcribe_databricks(audio_bytes, file_name)

            if self.backend == "groq":
                return self._transcribe_groq(audio_bytes, file_name)

            # auto: Databricks first, then local HF fallback
            try:
                return self._transcribe_databricks(audio_bytes, file_name)
            except Exception as databricks_exc:
                logger.opt(exception=True).warning(
                    "Databricks Whisper unavailable; falling back to local Hugging Face | "
                    "error_type={} | error={} | hf_model={}",
                    type(databricks_exc).__name__,
                    databricks_exc,
                    self.hf_model_id,
                )
                return self._transcribe_local(audio_bytes, file_name)

        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            logger.opt(exception=True).error(
                "Transcription failed end-to-end | backend={} | file={} | "
                "size_bytes={} | error_type={} | error={}",
                self.backend,
                file_name,
                len(audio_bytes) if audio_bytes else 0,
                type(exc).__name__,
                exc,
            )
            raise RuntimeError(f"Whisper transcription failed: {exc}") from exc
