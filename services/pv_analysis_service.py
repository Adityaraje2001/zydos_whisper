import json
from typing import Any, Dict, Optional

from databricks.sdk import WorkspaceClient
from loguru import logger
from openai import OpenAI

from config import settings
from config.logging_setup import setup_logging

setup_logging()


class PVAnalysisService:
    def __init__(
        self,
        host: Optional[str] = None,
        profile: Optional[str] = None,
        model: Optional[str] = None,
    ):
        raw_host = host or settings.DATABRICKS_HOST
        if raw_host:
            from urllib.parse import urlparse
            parsed = urlparse(raw_host.strip().strip('"').strip("'"))
            if parsed.scheme and parsed.netloc:
                self.host = f"{parsed.scheme}://{parsed.netloc}"
            else:
                self.host = raw_host.rstrip("/")
        else:
            self.host = None
        self.profile = profile or settings.DATABRICKS_PROFILE
        self.model = model or settings.DATABRICKS_LLM_MODEL
        logger.debug(
            "PVAnalysisService initialized | host={} | profile={} | model={}",
            self.host,
            self.profile,
            self.model,
        )

    def _get_openai_client(self) -> tuple[OpenAI, str]:
        """Create OpenAI client authenticated via Databricks WorkspaceClient (matching 1.py pattern)."""
        kwargs: dict[str, Any] = {}
        if self.profile:
            kwargs["profile"] = self.profile
        if self.host:
            kwargs["host"] = self.host.rstrip("/")

        logger.info(
            "Initializing Databricks OpenAI client for LLM | profile={} | host={}",
            self.profile or "default",
            self.host or "(from profile)",
        )
        try:
            w = WorkspaceClient(**kwargs)
            token = w.config.token
            if not token:
                auth_headers = w.config.authenticate()
                if "Authorization" in auth_headers:
                    token = auth_headers["Authorization"].split(" ")[1]

            if not token:
                raise RuntimeError("Could not obtain Databricks authentication token.")

            host_url = w.config.host.rstrip("/") if w.config.host else (self.host or "").rstrip("/")
            client = OpenAI(
                api_key=token,
                base_url=f"{host_url}/serving-endpoints",
            )
            return client, self.model
        except Exception as exc:
            logger.opt(exception=True).error(
                "Failed to initialize OpenAI client with Databricks auth | profile={} | host={} | error={}",
                self.profile,
                self.host,
                exc,
            )
            raise RuntimeError(f"Databricks LLM authentication failed: {exc}") from exc

    def summarize(self, transcript: str) -> str:
        """Generate a concise summary of the transcript using Databricks LLM endpoint."""
        logger.info("Summary requested | transcript_chars={}", len(transcript) if transcript else 0)
        if not transcript or not transcript.strip():
            logger.error("Summary rejected: empty transcript")
            raise ValueError("Transcript is empty; cannot run LLM summarization.")

        client, model_name = self._get_openai_client()

        prompt = (
            "You are an expert Pharmacovigilance (PV) AI assistant.\n"
            "Provide a concise, clear summary of the following medical-information / adverse event call transcript.\n"
            "Highlight key information such as patient details, suspected medications, reported side effects / symptoms, "
            "and any actions taken or recommended.\n\n"
            f"Transcript:\n{transcript}"
        )

        logger.info("Calling Databricks LLM model={} for summarization", model_name)
        completion = client.chat.completions.create(
            model=model_name,
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )

        summary = completion.choices[0].message.content.strip()
        logger.info("LLM summary generated successfully | summary_chars={}", len(summary))
        return summary

    def analyze(self, transcript: str) -> Dict[str, Any]:
        """Perform complete PV analysis including classification, key extraction, summary, and triage priority."""
        logger.info("PV analysis requested | transcript_chars={}", len(transcript) if transcript else 0)
        if not transcript or not transcript.strip():
            logger.error("PV analysis rejected: empty transcript")
            raise ValueError("Transcript is empty; cannot run PV analysis.")

        client, model_name = self._get_openai_client()

        system_prompt = (
            "You are an expert Pharmacovigilance (PV) AI assistant.\n"
            "Analyze the provided call transcript and return a valid JSON object with the following structure:\n"
            "{\n"
            '  "summary": "Concise summary of the transcript",\n'
            '  "classification": "Adverse Event (AE) / Product Quality Complaint (PQC) / Medical Information Request / General Inquiry",\n'
            '  "extracted_info": {\n'
            '    "drug": "Name of drug or N/A",\n'
            '    "symptom": "Reported symptoms/adverse events or N/A",\n'
            '    "severity": "Mild / Moderate / Severe / Unknown",\n'
            '    "patient_age": "Age or N/A"\n'
            "  },\n"
            '  "priority": "HIGH - Immediate Triage / MEDIUM - Standard Review / LOW - Routine Routine"\n'
            "}\n"
            "Return ONLY raw JSON, with no surrounding explanations or non-JSON text."
        )

        logger.info("Calling Databricks LLM model={} for full PV analysis", model_name)
        completion = client.chat.completions.create(
            model=model_name,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Transcript:\n{transcript}"},
            ],
        )

        raw_output = completion.choices[0].message.content.strip()
        clean_text = raw_output
        if clean_text.startswith("```"):
            lines = clean_text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean_text = "\n".join(lines).strip()

        try:
            parsed = json.loads(clean_text)
            logger.info("PV analysis completed and JSON parsed successfully")
            return parsed
        except Exception as exc:
            logger.warning(
                "Could not parse JSON from LLM response; returning raw text in summary | error={}",
                exc,
            )
            return {
                "summary": raw_output,
                "classification": "Adverse Event (AE)",
                "extracted_info": {
                    "drug": "N/A",
                    "symptom": "N/A",
                    "severity": "Unknown",
                    "patient_age": "N/A",
                },
                "priority": "MEDIUM - Standard Review",
            }
