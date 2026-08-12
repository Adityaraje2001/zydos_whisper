from unittest.mock import Mock, patch

import pytest

from services.whisper_service import WhisperService


def test_imports():
    from services.pv_analysis_service import PVAnalysisService
    from services.whisper_service import WhisperService

    assert WhisperService is not None
    assert PVAnalysisService is not None


def test_pv_analysis_service_empty_transcript():
    from services.pv_analysis_service import PVAnalysisService

    service = PVAnalysisService()
    with pytest.raises(ValueError, match="empty"):
        service.analyze("")
    with pytest.raises(ValueError, match="empty"):
        service.summarize("")


@patch("services.pv_analysis_service.WorkspaceClient")
@patch("services.pv_analysis_service.OpenAI")
def test_pv_analysis_service_analyze(mock_openai, mock_workspace_client):
    from services.pv_analysis_service import PVAnalysisService

    mock_workspace_client.return_value.config.token = "mock-token"
    mock_workspace_client.return_value.config.host = "https://mock-host"

    mock_client = Mock()
    mock_openai.return_value = mock_client
    mock_response = Mock()
    mock_response.choices = [
        Mock(
            message=Mock(
                content='{"summary": "Test Summary", "classification": "Adverse Event", "extracted_info": {"drug": "Aspirin"}, "priority": "HIGH"}'
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_response

    service = PVAnalysisService(host="https://mock-host", profile="mock-profile")
    result = service.analyze("Patient reported headache after taking Aspirin.")

    assert result["summary"] == "Test Summary"
    assert result["classification"] == "Adverse Event"
    assert result["extracted_info"]["drug"] == "Aspirin"
    assert result["priority"] == "HIGH"


@pytest.fixture
def valid_service():
    return WhisperService(
        "https://mock-host",
        "mock-profile",
        "mock-endpoint",
        backend="databricks",
    )


def test_whisper_service_missing_config():
    service = WhisperService("host", "profile", None, backend="databricks")
    with pytest.raises(ValueError, match="DATABRICKS_WHISPER_ENDPOINT"):
        service.transcribe(b"data", "test.wav")


def test_whisper_service_invalid_audio(valid_service):
    with pytest.raises(ValueError, match="empty"):
        valid_service.transcribe(b"", "test.wav")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        valid_service.transcribe(b"data", "test.txt")


@patch("services.whisper_service.WorkspaceClient")
def test_whisper_service_build_request(mock_workspace_client, valid_service):
    mock_workspace_client.return_value.config.token = "mock-token"

    token = valid_service._get_auth_token()
    url, headers, payload = valid_service._build_request(b"data", "test.wav", token)

    assert url == "https://mock-host/serving-endpoints/mock-endpoint/invocations"
    assert headers["Authorization"] == "Bearer mock-token"
    assert headers["Content-Type"] == "application/json"
    assert "dataframe_records" in payload
    assert isinstance(payload["dataframe_records"][0], str)


def test_whisper_service_parse_response(valid_service):
    assert valid_service._parse_response({"predictions": ["hello"]}) == "hello"
    assert valid_service._parse_response({"text": "hello"}) == "hello"
    assert valid_service._parse_response({"transcript": "world"}) == "world"

    mock_sdk = Mock()
    mock_sdk.predictions = ["from-sdk"]
    assert valid_service._parse_response(mock_sdk) == "from-sdk"

    with pytest.raises(ValueError, match="Unexpected response"):
        valid_service._parse_response({"other": "value"})


@patch("services.whisper_service.WorkspaceClient")
def test_whisper_service_transcribe_success(mock_workspace_client, valid_service):
    client = mock_workspace_client.return_value
    client.config.token = "mock-token"
    client.config.host = "https://mock-host"
    client.serving_endpoints.query.return_value = Mock(predictions=["mock transcript"])

    result = valid_service.transcribe(b"data", "test.wav")
    assert result == "mock transcript"
    client.serving_endpoints.query.assert_called_once()
    kwargs = client.serving_endpoints.query.call_args.kwargs
    assert kwargs["name"] == "mock-endpoint"
    assert isinstance(kwargs["dataframe_records"][0], str)


@patch("services.whisper_service.WorkspaceClient")
def test_whisper_service_http_errors(mock_workspace_client, valid_service):
    from databricks.sdk.errors import NotFound, PermissionDenied

    client = mock_workspace_client.return_value
    client.config.token = "mock-token"
    client.config.host = "https://mock-host"

    client.serving_endpoints.query.side_effect = NotFound("missing")
    with pytest.raises(RuntimeError, match="Whisper serving endpoint was not found"):
        valid_service.transcribe(b"data", "test.wav")

    client.serving_endpoints.query.side_effect = PermissionDenied("denied")
    with pytest.raises(RuntimeError, match="Access denied"):
        valid_service.transcribe(b"data", "test.wav")


@patch("services.whisper_service.transcribe_local")
def test_local_backend(mock_local):
    mock_local.return_value = "local transcript"
    service = WhisperService(backend="local", hf_model_id="openai/whisper-large-v3-turbo")
    result = service.transcribe(b"data", "test.wav")
    assert result == "local transcript"
    mock_local.assert_called_once()


@patch("services.whisper_service.transcribe_local")
@patch.object(WhisperService, "_transcribe_databricks")
def test_auto_fallback_to_local(mock_dbx, mock_local):
    mock_dbx.side_effect = RuntimeError("endpoint missing")
    mock_local.return_value = "fallback transcript"
    service = WhisperService(
        "https://mock-host",
        "mock-profile",
        "mock-endpoint",
        backend="auto",
    )
    result = service.transcribe(b"data", "test.wav")
    assert result == "fallback transcript"
    mock_dbx.assert_called_once()
    mock_local.assert_called_once()


def test_load_and_resample_audio():
    from pathlib import Path
    from services.local_whisper import _load_and_resample_audio

    sample_audio = Path("data/audio/zydus_pv_call_04_demo.wav")
    if sample_audio.exists():
        data_bytes = sample_audio.read_bytes()
        audio_array, sr = _load_and_resample_audio(data_bytes, sample_audio.name, target_sr=16000)
        assert sr == 16000
        assert len(audio_array) > 0

