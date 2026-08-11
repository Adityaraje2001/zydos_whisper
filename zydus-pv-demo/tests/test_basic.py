import pytest
import requests
from unittest.mock import Mock, patch
from services.whisper_service import WhisperService

def test_imports():
    from services.whisper_service import WhisperService
    from services.pv_analysis_service import PVAnalysisService
    assert True

def test_pv_analysis_service_not_implemented():
    from services.pv_analysis_service import PVAnalysisService
    service = PVAnalysisService()
    with pytest.raises(NotImplementedError):
        service.analyze("dummy transcript")

# WhisperService tests
@pytest.fixture
def valid_service():
    return WhisperService("http://mock-host", "mock-profile", "mock-endpoint")

def test_whisper_service_missing_config():
    service = WhisperService("host", "profile", None)
    with pytest.raises(ValueError, match="DATABRICKS_WHISPER_ENDPOINT"):
        service.transcribe(b"data", "test.wav")

def test_whisper_service_invalid_audio(valid_service):
    with pytest.raises(ValueError, match="empty"):
        valid_service.transcribe(b"", "test.wav")
        
    with pytest.raises(ValueError, match="Unsupported file extension"):
        valid_service.transcribe(b"data", "test.txt")

@patch("services.whisper_service.WorkspaceClient")
def test_whisper_service_build_request(mock_workspace_client, valid_service):
    mock_creds_provider = Mock()
    mock_creds_provider.return_value = {"bearer_token": "mock-token"}
    mock_workspace_client.return_value.config.authenticate.return_value = mock_creds_provider
    
    token = valid_service._get_auth_token()
    url, headers, files = valid_service._build_request(b"data", "test.wav", token)
    
    assert url == "http://mock-host/serving-endpoints/mock-endpoint/invocations"
    assert headers["Authorization"] == "Bearer mock-token"
    assert "file" in files
    assert files["file"][0] == "test.wav"
    assert files["file"][1] == b"data"

def test_whisper_service_parse_response(valid_service):
    mock_resp = Mock()
    mock_resp.json.return_value = {"text": "hello"}
    assert valid_service._parse_response(mock_resp) == "hello"

    mock_resp.json.return_value = {"transcript": "world"}
    assert valid_service._parse_response(mock_resp) == "world"

    mock_resp.json.return_value = {"other": "value"}
    with pytest.raises(ValueError, match="Unexpected response"):
        valid_service._parse_response(mock_resp)

@patch("services.whisper_service.requests.post")
@patch("services.whisper_service.WorkspaceClient")
def test_whisper_service_transcribe_success(mock_workspace_client, mock_post, valid_service):
    mock_creds_provider = Mock()
    mock_creds_provider.return_value = {"bearer_token": "mock-token"}
    mock_workspace_client.return_value.config.authenticate.return_value = mock_creds_provider
    
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"text": "mock transcript"}
    mock_post.return_value = mock_resp
    
    result = valid_service.transcribe(b"data", "test.wav")
    assert result == "mock transcript"

@patch("services.whisper_service.requests.post")
@patch("services.whisper_service.WorkspaceClient")
def test_whisper_service_http_errors(mock_workspace_client, mock_post, valid_service):
    mock_creds_provider = Mock()
    mock_creds_provider.return_value = {"bearer_token": "mock-token"}
    mock_workspace_client.return_value.config.authenticate.return_value = mock_creds_provider
    
    mock_resp = Mock()
    mock_post.return_value = mock_resp
    
    error_cases = [
        (401, "Databricks authentication failed"),
        (403, "Access denied"),
        (404, "Whisper serving endpoint was not found"),
        (429, "rate limit reached"),
        (500, "server error")
    ]
    
    for status, match_text in error_cases:
        mock_resp.status_code = status
        with pytest.raises(RuntimeError, match=match_text):
            valid_service.transcribe(b"data", "test.wav")
