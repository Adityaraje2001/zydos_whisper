import os

from dotenv import load_dotenv
from loguru import logger

from config.logging_setup import setup_logging

load_dotenv()
setup_logging()

from urllib.parse import urlparse

DATABRICKS_PROFILE = os.getenv("DATABRICKS_PROFILE")
_raw_host = os.getenv("DATABRICKS_HOST")
if _raw_host:
    _parsed = urlparse(_raw_host.strip().strip('"').strip("'"))
    if _parsed.scheme and _parsed.netloc:
        DATABRICKS_HOST = f"{_parsed.scheme}://{_parsed.netloc}"
    else:
        DATABRICKS_HOST = _raw_host.rstrip("/")
else:
    DATABRICKS_HOST = None

DATABRICKS_WHISPER_ENDPOINT = os.getenv("DATABRICKS_WHISPER_ENDPOINT")
DATABRICKS_LLM_MODEL = os.getenv("DATABRICKS_LLM_MODEL", "databricks-qwen3-next-80b-a3b-instruct")

_raw_timeout = os.getenv("DATABRICKS_REQUEST_TIMEOUT", "120")
try:
    DATABRICKS_REQUEST_TIMEOUT = int(_raw_timeout)
except ValueError:
    logger.opt(exception=True).error(
        "Invalid DATABRICKS_REQUEST_TIMEOUT={!r}; using default 120",
        _raw_timeout,
    )
    DATABRICKS_REQUEST_TIMEOUT = 120

# auto = try Databricks then local HF; local = HF only; databricks = remote only
WHISPER_BACKEND = os.getenv("WHISPER_BACKEND", "auto").strip().lower()
HF_WHISPER_MODEL = os.getenv("HF_WHISPER_MODEL", "openai/whisper-large-v3-turbo")
HF_WHISPER_DEVICE = os.getenv("HF_WHISPER_DEVICE", "auto")

_missing = [
    name
    for name, value in (
        ("DATABRICKS_PROFILE", DATABRICKS_PROFILE),
        ("DATABRICKS_HOST", DATABRICKS_HOST),
        ("DATABRICKS_WHISPER_ENDPOINT", DATABRICKS_WHISPER_ENDPOINT),
    )
    if not value
]

if WHISPER_BACKEND in {"databricks", "auto"} and _missing:
    logger.warning(
        "Databricks settings incomplete — missing: {}. "
        "auto mode will fall back to local Hugging Face Whisper.",
        ", ".join(_missing),
    )
elif WHISPER_BACKEND == "databricks":
    logger.info(
        "Databricks settings loaded | profile={} | host={} | endpoint={} | timeout={}s",
        DATABRICKS_PROFILE,
        DATABRICKS_HOST,
        DATABRICKS_WHISPER_ENDPOINT,
        DATABRICKS_REQUEST_TIMEOUT,
    )

logger.info(
    "Whisper backend={} | hf_model={} | hf_device={}",
    WHISPER_BACKEND,
    HF_WHISPER_MODEL,
    HF_WHISPER_DEVICE,
)
