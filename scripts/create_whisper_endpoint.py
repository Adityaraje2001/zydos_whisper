"""
Deploy system.ai.whisper_large_v3 (or Marketplace Whisper) as a Model Serving endpoint.

Required privileges on the workspace identity:
  - USE CATALOG on `system`
  - USE SCHEMA on `system.ai`
  - EXECUTE on `system.ai.whisper_large_v3`

Ask a metastore/workspace admin if create fails with USE SCHEMA.

Usage:
  python scripts/create_whisper_endpoint.py
"""

from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.logging_setup import setup_logging  # noqa: E402

load_dotenv()
setup_logging()


def main() -> int:
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointCoreConfigInput

    profile = os.getenv("DATABRICKS_PROFILE")
    # Prefer profile host; unset env host avoids SDK auth/DNS quirks with quoted .env values
    host = os.getenv("DATABRICKS_HOST")
    endpoint_name = os.getenv("DATABRICKS_WHISPER_ENDPOINT", "whisper_large_v3")
    model_uc_path = os.getenv("WHISPER_MODEL_UC_PATH", "system.ai.whisper_large_v3")
    version = os.getenv("WHISPER_MODEL_VERSION", "1")
    workload_type = os.getenv("WHISPER_WORKLOAD_TYPE", "GPU_LARGE")
    workload_size = os.getenv("WHISPER_WORKLOAD_SIZE", "Small")
    wait_minutes = int(os.getenv("WHISPER_DEPLOY_TIMEOUT_MINUTES", "30"))

    kwargs = {}
    if profile:
        kwargs["profile"] = profile
    if host:
        kwargs["host"] = host.strip().strip('"').strip("'")

    logger.info(
        "Creating Whisper serving endpoint | name={} | model={} | version={} | "
        "workload_type={} | workload_size={} | profile={}",
        endpoint_name,
        model_uc_path,
        version,
        workload_type,
        workload_size,
        profile,
    )

    try:
        w = WorkspaceClient(**kwargs)
        existing = {ep.name for ep in w.serving_endpoints.list()}
        if endpoint_name in existing:
            logger.warning("Endpoint '{}' already exists — skipping create.", endpoint_name)
            return 0

        config = EndpointCoreConfigInput.from_dict(
            {
                "served_entities": [
                    {
                        "name": endpoint_name,
                        "entity_name": model_uc_path,
                        "entity_version": version,
                        "workload_type": workload_type,
                        "workload_size": workload_size,
                        "scale_to_zero_enabled": False,
                    }
                ]
            }
        )
        model_details = w.serving_endpoints.create(name=endpoint_name, config=config)
        logger.info("Create submitted; waiting up to {} minutes...", wait_minutes)
        model_details.result(timeout=datetime.timedelta(minutes=wait_minutes))
        logger.info("Whisper endpoint READY | name={}", endpoint_name)
        return 0
    except Exception as exc:
        logger.opt(exception=True).error(
            "Failed to create/wait for Whisper endpoint | name={} | model={} | error={}",
            endpoint_name,
            model_uc_path,
            exc,
        )
        err = str(exc)
        if "USE SCHEMA" in err or "system.ai" in err:
            logger.error(
                "Missing Unity Catalog privilege on system.ai. Ask an admin to run:\n"
                "  GRANT USE SCHEMA ON SCHEMA system.ai TO `<your-user-or-group>`;\n"
                "  GRANT EXECUTE ON MODEL system.ai.whisper_large_v3 TO `<your-user-or-group>`;"
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
