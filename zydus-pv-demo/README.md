# Zydus Pharmacovigilance AI

## Purpose
A demo that converts a medical-information call recording into a structured potential pharmacovigilance case.

## Phase 1 scope:
- Local Streamlit UI
# Zydus Pharmacovigilance AI (Demo)

This project is a modular Streamlit application to demonstrate a voice-to-insight AI pipeline for pharmacovigilance (PV). 
The solution transcribes audio calls and extracts critical medical insights (adverse events, drug details, patient context).

## Current Phase: Phase 2 - Databricks Whisper Large V3 Integration

Phase 2 replaces the placeholder transcription with real integration into a Databricks Whisper Large V3 serving endpoint.

```
Local Streamlit
    ↓
Audio bytes
    ↓
Databricks Model Serving
    ↓
Whisper Large V3
    ↓
Transcript
```

## Setup & Configuration

1. **Install Requirements:**
   Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Authenticate with Databricks CLI:**
   You must use Databricks unified authentication (OAuth). Do NOT use a Personal Access Token (PAT).
   Ensure the Databricks CLI is installed, then run:
   ```bash
   databricks auth login --host <workspace-url> --profile <profile-name>
   ```
   Verify authentication:
   ```bash
   databricks current-user me --profile <profile-name>
   ```

3. **Configure Environment:**
   Copy `.env.example` to `.env` and provide your configuration:
   - `DATABRICKS_PROFILE`: The profile name used in step 2 (e.g., `DEFAULT`).
   - `DATABRICKS_HOST`: e.g., `https://dbc-1234.cloud.databricks.com`
   - `DATABRICKS_WHISPER_ENDPOINT`: e.g., `whisper-large-v3-serving`
   - `DATABRICKS_REQUEST_TIMEOUT`: (Optional) Defaults to 120.

   *Note: Do NOT add `DATABRICKS_TOKEN` to your `.env` file. The exact request payload must match the deployed Databricks endpoint schema. The `WhisperService` constructs standard multipart/form-data requests.*

## Running the App

```bash
streamlit run app.py
```

## Testing

Run unit tests locally (these do not call the Databricks API):
```bash
pytest tests/test_basic.py
```

Run integration testing (requires valid Databricks configuration):
```bash
RUN_DATABRICKS_INTEGRATION_TEST=true pytest tests/test_whisper_integration.py -s
```

## Future phases:
- **Phase 3:** PV classification and clinical field extraction
- **Phase 4:** Case summarization and PV priority
- **Phase 5:** End-to-end integration and validation
