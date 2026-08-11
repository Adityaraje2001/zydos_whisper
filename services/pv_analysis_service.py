from loguru import logger

from config.logging_setup import setup_logging

setup_logging()


class PVAnalysisService:
    def analyze(self, transcript: str) -> dict:
        logger.info(
            "PV analysis requested | transcript_chars={}",
            len(transcript) if transcript else 0,
        )
        if not transcript:
            logger.error("PV analysis rejected: empty transcript")
            raise ValueError("Transcript is empty; cannot run PV analysis.")

        logger.warning(
            "PV analysis not implemented yet (Phase 3) | transcript_preview={!r}",
            transcript[:120],
        )
        raise NotImplementedError("PV AI analysis will be implemented in Phase 3.")
