"""Integration tests for configs API endpoints."""

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from fivcplayground.speeches import SpeechError, SpeechRecognizeEvent, SpeechSynthesisOption

from fivccliche.services.implements.agent_speeches.fake import FakeSpeechProvider
from tests.conftest import make_api_client


@pytest.fixture
def client():
    """Create a test client with temporary database and admin user."""
    yield from make_api_client(["users", "agent_configs"])


@pytest.fixture
def auth_token(client: TestClient):
    """Generate a JWT token for a test user."""
    # Create a user via the API with admin headers
    admin_token = client.post(
        "/users/login",
        json={
            "username": "admin",
            "password": "admin123",
        },
    ).json()["access_token"]

    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # Create a test user
    client.post(
        "/users/",
        json={
            "username": "testuser",
            "email": "test@example.com",
            "password": "password123",
        },
        headers=admin_headers,
    )
    # Login to get token
    response = client.post(
        "/users/login",
        json={
            "username": "testuser",
            "password": "password123",
        },
    )
    return response.json()["access_token"]


@pytest.fixture
def admin_token(client: TestClient):
    """Generate a JWT token for the admin user."""
    response = client.post(
        "/users/login",
        json={
            "username": "admin",
            "password": "admin123",
        },
    )
    return response.json()["access_token"]


@pytest.fixture
def other_user_token(client: TestClient):
    """Generate a JWT token for another test user."""
    admin_token = client.post(
        "/users/login",
        json={
            "username": "admin",
            "password": "admin123",
        },
    ).json()["access_token"]

    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # Create another test user
    client.post(
        "/users/",
        json={
            "username": "otheruser",
            "email": "other@example.com",
            "password": "password123",
        },
        headers=admin_headers,
    )
    # Login to get token
    response = client.post(
        "/users/login",
        json={
            "username": "otheruser",
            "password": "password123",
        },
    )
    return response.json()["access_token"]


class TestEmbeddingConfigAPI:
    """Test cases for Embedding Config API endpoints."""

    def test_create_embedding_config_unauthorized(self, client: TestClient):
        """Test creating embedding config without authentication."""
        response = client.post(
            "/configs/embeddings/",
            json={
                "id": "embedding-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert response.status_code == 401

    def test_create_embedding_config(self, client: TestClient, auth_token: str):
        """Test creating a new embedding config."""
        response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-1",
                "description": "Test embedding",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "base_url": "https://api.openai.com",
                "dimension": 1536,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "embedding-1"
        assert data["model"] == "text-embedding-3-small"
        assert data["dimension"] == 1536
        assert "user_uuid" in data

    def test_list_embedding_configs(self, client: TestClient, auth_token: str):
        """Test listing embedding configs."""
        # Create multiple configs
        for i in range(3):
            client.post(
                "/configs/embeddings/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"embedding-{i}",
                    "provider": "openai",
                    "model": f"model-{i}",
                    "api_key": f"key-{i}",
                },
            )

        response = client.get(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_list_embedding_configs_pagination(self, client: TestClient, auth_token: str):
        """Test listing embedding configs with pagination."""
        for i in range(5):
            client.post(
                "/configs/embeddings/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"embedding-page-{i}",
                    "provider": "openai",
                    "model": f"model-{i}",
                    "api_key": f"key-{i}",
                },
            )

        response = client.get(
            "/configs/embeddings/?skip=0&limit=2",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 5
        assert len(data["results"]) == 2

    def test_get_embedding_config(self, client: TestClient, auth_token: str):
        """Test getting a specific embedding config."""
        # Create a config
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-get",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "embedding-get"
        assert "user_uuid" in data

    def test_get_embedding_config_not_found(self, client: TestClient, auth_token: str):
        """Test getting non-existent embedding config."""
        response = client.get(
            "/configs/embeddings/nonexistent",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_update_embedding_config(self, client: TestClient, auth_token: str):
        """Test updating an embedding config."""
        # Create a config
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-update",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "dimension": 1536,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-update",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "dimension": 3072,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["dimension"] == 3072

    def test_update_embedding_config_clears_base_url(self, client: TestClient, auth_token: str):
        """Test PATCH with explicit null clears nullable embedding base_url."""
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-clear-base-url",
                "description": "Embedding with base URL",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "base_url": "https://api.example.com",
                "dimension": 1536,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"id": "embedding-clear-base-url", "base_url": None},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["base_url"] is None
        assert data["description"] == "Embedding with base URL"
        assert data["dimension"] == 1536

    def test_delete_embedding_config(self, client: TestClient, auth_token: str):
        """Test deleting an embedding config."""
        # Create a config
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-delete",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 204

        # Verify it's deleted
        response = client.get(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404


class TestLLMConfigAPI:
    """Test cases for LLM Config API endpoints."""

    def test_create_llm_config_unauthorized(self, client: TestClient):
        """Test creating LLM config without authentication."""
        response = client.post(
            "/configs/models/",
            json={
                "id": "llm-1",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        assert response.status_code == 401

    def test_create_llm_config(self, client: TestClient, auth_token: str):
        """Test creating a new LLM config."""
        response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-1",
                "description": "Test LLM",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "temperature": 0.7,
                "max_tokens": 2048,
                "enable_thinking": True,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "llm-1"
        assert data["model"] == "gpt-4"
        assert data["temperature"] == 0.7
        assert data["enable_thinking"] is True
        assert "user_uuid" in data

    def test_list_llm_configs(self, client: TestClient, auth_token: str):
        """Test listing LLM configs."""
        for i in range(3):
            client.post(
                "/configs/models/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"llm-{i}",
                    "provider": "openai",
                    "model": f"model-{i}",
                    "api_key": f"key-{i}",
                },
            )

        response = client.get(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_list_llm_configs_is_global(
        self, client: TestClient, auth_token: str, admin_token: str
    ):
        """Test listing LLM configs filtered by is_global."""
        client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "llm-global",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "global-key",
            },
        )
        client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-owned",
                "provider": "openai",
                "model": "gpt-4o",
                "api_key": "owned-key",
            },
        )

        global_only = client.get(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            params={"is_global": True},
        )
        assert global_only.status_code == 200
        assert all(item["user_uuid"] is None for item in global_only.json()["results"])
        assert "llm-global" in [item["id"] for item in global_only.json()["results"]]

        owned_only = client.get(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            params={"is_global": False},
        )
        assert owned_only.status_code == 200
        assert all(item["user_uuid"] is not None for item in owned_only.json()["results"])
        assert [item["id"] for item in owned_only.json()["results"]] == ["llm-owned"]

    def test_get_llm_config(self, client: TestClient, auth_token: str):
        """Test getting a specific LLM config."""
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-get",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "llm-get"

    def test_get_llm_config_not_found(self, client: TestClient, auth_token: str):
        """Test getting non-existent LLM config."""
        response = client.get(
            "/configs/models/nonexistent",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_update_llm_config(self, client: TestClient, auth_token: str):
        """Test updating an LLM config."""
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-update",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "temperature": 0.5,
                "enable_thinking": True,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-update",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "temperature": 0.9,
                "enable_thinking": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["temperature"] == 0.9
        assert data["enable_thinking"] is False

        response = client.patch(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"enable_thinking": None},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["enable_thinking"] is None

    def test_llm_config_extra_roundtrip(self, client: TestClient, auth_token: str):
        """Test persisting ModelConfig.extra on LLM configs."""
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-extra",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "extra": {"supports_developer_role": True},
            },
        )
        assert create_response.status_code == 201
        assert create_response.json()["extra"] == {"supports_developer_role": True}
        config_uuid = create_response.json()["uuid"]

        got = client.get(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert got.json()["extra"] == {"supports_developer_role": True}

        cleared = client.patch(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"extra": None},
        )
        assert cleared.status_code == 200
        assert cleared.json()["extra"] is None

    def test_delete_llm_config(self, client: TestClient, auth_token: str):
        """Test deleting an LLM config."""
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-delete",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 204

        response = client.get(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404


class TestASRConfigAPI:
    """Test cases for ASR Config API endpoints."""

    @staticmethod
    def _sse_events(response):
        events = []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        return events

    @staticmethod
    def _create_asr(client: TestClient, auth_token: str, *, model_type: str = "dashscope"):
        response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": f"asr-{model_type}",
                "model": "streaming-model",
                "api_key": "sk-probe",
                "model_type": model_type,
            },
        )
        assert response.status_code == 201
        return response.json()["uuid"]

    @staticmethod
    def _start_realtime_probe(client: TestClient, config_uuid: str, auth_token: str):
        return client.websocket_connect(f"/configs/asrs/{config_uuid}/probe/")

    @staticmethod
    def _start_realtime_probe_session(websocket, auth_token: str):
        websocket.send_json({"type": "auth", "access_token": auth_token})
        websocket.send_json(
            {
                "type": "start",
                "format": "pcm",
                "sample_rate": 16000,
                "language": "zh",
            }
        )
        return websocket

    def test_create_asr_config_unauthorized(self, client: TestClient):
        response = client.post(
            "/configs/asrs/",
            json={
                "id": "asr",
                "model": "qwen3-asr-flash",
                "api_key": "test-key",
                "model_type": "dashscope",
            },
        )
        assert response.status_code == 401

    def test_create_asr_config(self, client: TestClient, auth_token: str):
        response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr",
                "description": "Default ASR",
                "model": "qwen3-asr-flash",
                "api_key": "test-key",
                "base_url": "https://dashscope.aliyuncs.com",
                "model_type": "dashscope",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "asr"
        assert data["model"] == "qwen3-asr-flash"
        assert data["model_type"] == "dashscope"
        assert "api_key" not in data
        assert "user_uuid" in data

    def test_list_asr_configs(self, client: TestClient, auth_token: str):
        for i in range(3):
            client.post(
                "/configs/asrs/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"asr-{i}",
                    "model": f"model-{i}",
                    "api_key": f"key-{i}",
                    "model_type": "dashscope",
                },
            )

        response = client.get(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_get_asr_config(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-get",
                "model": "qwen3-asr-flash",
                "api_key": "secret-key",
                "model_type": "dashscope",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/asrs/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "asr-get"
        assert "api_key" not in data

    def test_get_asr_config_not_found(self, client: TestClient, auth_token: str):
        response = client.get(
            "/configs/asrs/nonexistent",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_update_asr_config(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-update",
                "model": "qwen3-asr-flash",
                "api_key": "test-key",
                "model_type": "dashscope",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/asrs/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "model": "qwen-audio-3.1-asr-flash-streaming",
                "model_type": "dashscope_realtime",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["model"] == "qwen-audio-3.1-asr-flash-streaming"
        assert data["model_type"] == "dashscope_realtime"

    def test_delete_asr_config(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-delete",
                "model": "qwen3-asr-flash",
                "api_key": "test-key",
                "model_type": "dashscope",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/asrs/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 204

        response = client.get(
            f"/configs/asrs/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_probe_asr_config_unauthorized(self, client: TestClient):
        response = client.post(
            "/configs/asrs/nonexistent/probe/",
            json={"data_b64": "YWJj"},
        )
        assert response.status_code == 401

    def test_probe_asr_config(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-probe",
                "model": "qwen3-asr-flash",
                "api_key": "sk-probe",
                "base_url": "https://dashscope.aliyuncs.com",
                "model_type": "dashscope",
            },
        )
        config_uuid = create_response.json()["uuid"]
        captured: dict = {}
        provider = FakeSpeechProvider(transcript="hello")
        original = provider.get_recognizer

        async def get_recognizer(options=None, **kwargs):
            captured["options"] = options
            captured["kwargs"] = kwargs
            return await original(options, **kwargs)

        provider.get_recognizer = get_recognizer  # type: ignore[method-assign]
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ) as get_provider:
            response = client.post(
                f"/configs/asrs/{config_uuid}/probe/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={"data_b64": "YWJj", "language": "zh"},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert self._sse_events(response) == [
            {"event": "final", "info": {"text": "hello", "language": "zh"}},
        ]
        get_provider.assert_awaited_once_with("dashscope")
        assert captured["kwargs"]["api_key"] == "sk-probe"
        assert captured["kwargs"]["model"] == "qwen3-asr-flash"
        assert captured["kwargs"]["base_url"] == "https://dashscope.aliyuncs.com"
        assert captured["options"].language == "zh"

    def test_probe_asr_config_not_found(self, client: TestClient, auth_token: str):
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=FakeSpeechProvider()),
        ):
            response = client.post(
                "/configs/asrs/nonexistent/probe/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={"data_b64": "YWJj"},
            )
        assert response.status_code == 404

    def test_probe_asr_config_provider_missing(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-probe-missing",
                "model": "qwen3-asr-flash",
                "api_key": "sk-probe",
                "model_type": "dashscope_realtime",
            },
        )
        config_uuid = create_response.json()["uuid"]
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=None),
        ) as get_provider:
            response = client.post(
                f"/configs/asrs/{config_uuid}/probe/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={"data_b64": "YWJj"},
            )
        assert response.status_code == 503
        get_provider.assert_awaited_once_with("dashscope_realtime")

    def test_probe_asr_config_requires_data_b64(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-probe-source",
                "model": "qwen3-asr-flash",
                "api_key": "sk-probe",
                "model_type": "dashscope",
            },
        )
        config_uuid = create_response.json()["uuid"]
        headers = {"Authorization": f"Bearer {auth_token}"}
        missing = client.post(
            f"/configs/asrs/{config_uuid}/probe/",
            headers=headers,
            json={},
        )
        assert missing.status_code == 422

    def test_probe_asr_config_error_event(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/asrs/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "asr-probe-error",
                "model": "qwen3-asr-flash",
                "api_key": "sk-probe",
                "model_type": "dashscope",
            },
        )
        config_uuid = create_response.json()["uuid"]

        async def stream_async(_audio):
            yield SpeechRecognizeEvent(type="error", message="boom")

        recognizer = MagicMock()
        recognizer.stream_async = stream_async
        recognizer.__aenter__ = AsyncMock(return_value=recognizer)
        recognizer.__aexit__ = AsyncMock(return_value=None)

        async def get_recognizer(options=None, **kwargs):
            return recognizer

        provider = MagicMock()
        provider.get_recognizer = get_recognizer
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            response = client.post(
                f"/configs/asrs/{config_uuid}/probe/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={"data_b64": "YWJj"},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert self._sse_events(response) == [
            {"event": "error", "info": {"message": "boom"}},
        ]

    def test_realtime_probe_websocket_streams_audio_and_events(
        self, client: TestClient, auth_token: str
    ):
        config_uuid = self._create_asr(client, auth_token, model_type="dashscope_realtime")
        captured: dict = {}

        class Recognizer:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            async def stream_async(self, audio):
                captured["chunks"] = [chunk async for chunk in audio]
                yield SpeechRecognizeEvent(type="partial", text="北", language="zh")
                yield SpeechRecognizeEvent(type="final", text="北京。", language="zh")

        async def get_recognizer(options=None, **kwargs):
            captured["options"] = options
            captured["kwargs"] = kwargs
            return Recognizer()

        provider = MagicMock()
        provider.get_recognizer = get_recognizer
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            websocket = self._start_realtime_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_probe_session(websocket, auth_token)
                websocket.send_bytes(b"first")
                websocket.send_bytes(b"second")
                websocket.send_json({"type": "audio_commit"})

                assert websocket.receive_json() == {"event": "ready", "info": {}}
                assert websocket.receive_json() == {
                    "event": "partial",
                    "info": {"text": "北", "language": "zh"},
                }
                assert websocket.receive_json() == {
                    "event": "final",
                    "info": {"text": "北京。", "language": "zh"},
                }
                assert websocket.receive_json() == {
                    "event": "complete",
                    "info": {"text": "北京。"},
                }

        assert captured["chunks"] == [b"first", b"second"]
        assert captured["options"].format == "pcm"
        assert captured["options"].sample_rate == 16000
        assert captured["options"].language == "zh"
        assert captured["kwargs"]["api_key"] == "sk-probe"
        assert captured["kwargs"]["model"] == "streaming-model"

    def test_realtime_probe_websocket_rejects_clip_provider(
        self, client: TestClient, auth_token: str
    ):
        config_uuid = self._create_asr(client, auth_token)
        websocket = self._start_realtime_probe(client, config_uuid, auth_token)
        with websocket:
            self._start_realtime_probe_session(websocket, auth_token)
            assert websocket.receive_json() == {
                "event": "error",
                "info": {"code": "invalid_model_type", "message": "Realtime ASR is required"},
            }
            with pytest.raises(WebSocketDisconnect) as exc_info:
                websocket.receive_json()
            assert exc_info.value.code == 1003

    def test_realtime_probe_websocket_closes_recognizer_on_disconnect(
        self, client: TestClient, auth_token: str
    ):
        config_uuid = self._create_asr(client, auth_token, model_type="dashscope_realtime")
        captured: dict = {}

        class Recognizer:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                captured["closed"] = True

            async def stream_async(self, audio):
                async for chunk in audio:
                    captured.setdefault("chunks", []).append(chunk)
                return
                yield SpeechRecognizeEvent(type="final")

        provider = MagicMock()
        provider.get_recognizer = AsyncMock(return_value=Recognizer())
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            websocket = self._start_realtime_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_probe_session(websocket, auth_token)
                websocket.send_bytes(b"first")
                websocket.close()
                time.sleep(0.1)

        assert captured.get("closed") is True
        assert captured.get("chunks") == [b"first"]

    def test_realtime_probe_websocket_maps_recognition_error(
        self, client: TestClient, auth_token: str
    ):
        config_uuid = self._create_asr(client, auth_token, model_type="dashscope_realtime")

        class Recognizer:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            async def stream_async(self, _audio):
                yield SpeechRecognizeEvent(type="error", message="vendor failed")

        provider = MagicMock()
        provider.get_recognizer = AsyncMock(return_value=Recognizer())
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            websocket = self._start_realtime_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_probe_session(websocket, auth_token)
                websocket.send_json({"type": "audio_commit"})
                assert websocket.receive_json() == {"event": "ready", "info": {}}
                assert websocket.receive_json() == {
                    "event": "error",
                    "info": {"code": "recognition_failed", "message": "vendor failed"},
                }
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    websocket.receive_json()
                assert exc_info.value.code == 1011

    def test_realtime_probe_websocket_rejects_unknown_config(
        self, client: TestClient, auth_token: str
    ):
        websocket = self._start_realtime_probe(client, "missing", auth_token)
        with websocket:
            self._start_realtime_probe_session(websocket, auth_token)
            assert websocket.receive_json() == {
                "event": "error",
                "info": {"code": "asr_not_found", "message": "ASR config not found"},
            }


class TestTTSConfigAPI:
    """Test cases for TTS Config API endpoints."""

    @staticmethod
    def _sse_events(response):
        events = []
        for line in response.text.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        return events

    @staticmethod
    def _create_realtime_tts(client: TestClient, token: str) -> str:
        response = client.post(
            "/configs/tts/",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "id": "realtime-tts",
                "model": "qwen-tts-realtime",
                "api_key": "sk-probe",
                "base_url": "wss://dashscope.example.com",
                "model_type": "dashscope_realtime",
            },
        )
        assert response.status_code == 201
        return response.json()["uuid"]

    @staticmethod
    def _open_realtime_tts_probe(
        client: TestClient,
        config_uuid: str,
        auth_token: str,
    ):
        websocket = client.websocket_connect(f"/configs/tts/{config_uuid}/probe/")
        return websocket

    @staticmethod
    def _start_realtime_tts_probe_session(websocket, auth_token: str):
        websocket.send_json({"type": "auth", "access_token": auth_token})
        websocket.send_json(
            {
                "type": "start",
                "text": "你好",
                "voice": "",
                "format": "pcm",
                "sample_rate": 24000,
                "volume": 70,
                "speech_rate": 1.0,
                "pitch_rate": 1.0,
            }
        )
        return websocket

    def test_create_tts_config_unauthorized(self, client: TestClient):
        response = client.post(
            "/configs/tts/",
            json={
                "id": "tts",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "test-key",
            },
        )
        assert response.status_code == 401

    def test_tts_config_crud_hides_api_key(self, client: TestClient, auth_token: str):
        headers = {"Authorization": f"Bearer {auth_token}"}
        response = client.post(
            "/configs/tts/",
            headers=headers,
            json={
                "id": "tts",
                "description": "Default TTS",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "secret-key",
                "base_url": "https://dashscope.aliyuncs.com",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "tts"
        assert data["model_type"] == "dashscope"
        assert "api_key" not in data
        config_uuid = data["uuid"]

        response = client.patch(
            f"/configs/tts/{config_uuid}",
            headers=headers,
            json={"model": "custom-tts", "api_key": "new-key"},
        )
        assert response.status_code == 200
        assert response.json()["model"] == "custom-tts"
        assert "api_key" not in response.json()

        response = client.delete(
            f"/configs/tts/{config_uuid}",
            headers=headers,
        )
        assert response.status_code == 204
        assert client.get(f"/configs/tts/{config_uuid}", headers=headers).status_code == 404

    def test_probe_tts_config(self, client: TestClient, auth_token: str):
        headers = {"Authorization": f"Bearer {auth_token}"}
        create_response = client.post(
            "/configs/tts/",
            headers=headers,
            json={
                "id": "tts-probe",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "sk-probe",
                "base_url": "https://dashscope.aliyuncs.com",
            },
        )
        config_uuid = create_response.json()["uuid"]
        captured: dict = {}
        provider = FakeSpeechProvider(audio=(b"abc", b"def"))
        original = provider.get_synthesizer

        async def get_synthesizer(options, **kwargs):
            captured["options"] = options
            captured["kwargs"] = kwargs
            return await original(options, **kwargs)

        provider.get_synthesizer = get_synthesizer  # type: ignore[method-assign]
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ) as get_provider:
            response = client.post(
                f"/configs/tts/{config_uuid}/probe/",
                headers=headers,
                json={"text": "你好", "volume": 70},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert self._sse_events(response) == [
            {"event": "audio", "info": {"data_b64": "YWJj"}},
            {"event": "audio", "info": {"data_b64": "ZGVm"}},
            {"event": "complete", "info": {}},
        ]
        get_provider.assert_awaited_once_with("dashscope")
        assert captured["kwargs"]["api_key"] == "sk-probe"
        assert captured["kwargs"]["model"] == "qwen-audio-3.1-tts-flash"
        assert captured["kwargs"]["base_url"] == "https://dashscope.aliyuncs.com"
        assert captured["options"] == SpeechSynthesisOption(
            voice="",
            format="pcm",
            sample_rate=24000,
            volume=70,
        )

    def test_probe_tts_config_requires_text(
        self,
        client: TestClient,
        auth_token: str,
    ):
        headers = {"Authorization": f"Bearer {auth_token}"}
        create_response = client.post(
            "/configs/tts/",
            headers=headers,
            json={
                "id": "tts-validation",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "key",
            },
        )
        config_uuid = create_response.json()["uuid"]
        missing = client.post(
            f"/configs/tts/{config_uuid}/probe/",
            headers=headers,
            json={"voice": "longanhuan_v3.1"},
        )
        assert missing.status_code == 422

    def test_probe_tts_config_not_found_and_provider_missing(
        self,
        client: TestClient,
        auth_token: str,
    ):
        headers = {"Authorization": f"Bearer {auth_token}"}
        response = client.post(
            "/configs/tts/missing/probe/",
            headers=headers,
            json={"text": "hello", "voice": "longanhuan_v3.1"},
        )
        assert response.status_code == 404

        create_response = client.post(
            "/configs/tts/",
            headers=headers,
            json={
                "id": "tts-missing-provider",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "key",
            },
        )
        config_uuid = create_response.json()["uuid"]
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=None),
        ):
            response = client.post(
                f"/configs/tts/{config_uuid}/probe/",
                headers=headers,
                json={"text": "hello", "voice": "longanhuan_v3.1"},
            )
        assert response.status_code == 503

    def test_probe_tts_config_error_event(self, client: TestClient, auth_token: str):
        headers = {"Authorization": f"Bearer {auth_token}"}
        create_response = client.post(
            "/configs/tts/",
            headers=headers,
            json={
                "id": "tts-error",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        async def stream_async(_text):
            raise SpeechError("boom")
            yield b""

        synthesizer = MagicMock()
        synthesizer.stream_async = stream_async
        synthesizer.__aenter__ = AsyncMock(return_value=synthesizer)
        synthesizer.__aexit__ = AsyncMock(return_value=None)

        async def get_synthesizer(_options, **_kwargs):
            return synthesizer

        provider = MagicMock()
        provider.get_synthesizer = get_synthesizer
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            response = client.post(
                f"/configs/tts/{config_uuid}/probe/",
                headers=headers,
                json={"text": "hello", "voice": "longanhuan_v3.1"},
            )

        assert response.status_code == 200
        assert self._sse_events(response) == [{"event": "error", "info": {"message": "boom"}}]

    def test_realtime_probe_tts_config(self, client: TestClient, auth_token: str):
        config_uuid = self._create_realtime_tts(client, auth_token)
        captured: dict = {}
        provider = FakeSpeechProvider(audio=(b"abc", b"def"))
        original = provider.get_synthesizer

        async def get_synthesizer(options, **kwargs):
            captured["options"] = options
            captured["kwargs"] = kwargs
            return await original(options, **kwargs)

        provider.get_synthesizer = get_synthesizer  # type: ignore[method-assign]
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ) as get_provider:
            websocket = self._open_realtime_tts_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_tts_probe_session(websocket, auth_token)
                assert websocket.receive_json() == {"event": "ready", "info": {}}
                assert websocket.receive_json() == {
                    "event": "audio",
                    "info": {"data_b64": "YWJj"},
                }
                assert websocket.receive_json() == {
                    "event": "audio",
                    "info": {"data_b64": "ZGVm"},
                }
                assert websocket.receive_json() == {"event": "complete", "info": {}}
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    websocket.receive_json()
                assert exc_info.value.code == 1000

        get_provider.assert_awaited_once_with("dashscope_realtime")
        assert captured["kwargs"]["api_key"] == "sk-probe"
        assert captured["kwargs"]["model"] == "qwen-tts-realtime"
        assert captured["kwargs"]["base_url"] == "wss://dashscope.example.com"
        assert captured["options"] == SpeechSynthesisOption(
            voice="",
            format="pcm",
            sample_rate=24000,
            volume=70,
            speech_rate=1.0,
            pitch_rate=1.0,
        )

    def test_realtime_probe_tts_config_requires_realtime(
        self,
        client: TestClient,
        auth_token: str,
    ):
        headers = {"Authorization": f"Bearer {auth_token}"}
        response = client.post(
            "/configs/tts/",
            headers=headers,
            json={
                "id": "http-tts",
                "model": "qwen-audio-3.1-tts-flash",
                "api_key": "sk-probe",
                "model_type": "dashscope",
            },
        )
        config_uuid = response.json()["uuid"]
        websocket = self._open_realtime_tts_probe(client, config_uuid, auth_token)
        with websocket:
            self._start_realtime_tts_probe_session(websocket, auth_token)
            assert websocket.receive_json() == {
                "event": "error",
                "info": {
                    "code": "invalid_model_type",
                    "message": "Realtime TTS is required",
                },
            }
            with pytest.raises(WebSocketDisconnect) as exc_info:
                websocket.receive_json()
            assert exc_info.value.code == 1003

    def test_realtime_probe_tts_config_rejects_invalid_start(
        self,
        client: TestClient,
        auth_token: str,
    ):
        config_uuid = self._create_realtime_tts(client, auth_token)
        websocket = client.websocket_connect(f"/configs/tts/{config_uuid}/probe/")
        with websocket:
            websocket.send_json({"type": "auth", "access_token": auth_token})
            websocket.send_json({"type": "start"})
            assert websocket.receive_json() == {
                "event": "error",
                "info": {
                    "code": "invalid_start",
                    "message": "Invalid TTS probe parameters",
                },
            }
            with pytest.raises(WebSocketDisconnect) as exc_info:
                websocket.receive_json()
            assert exc_info.value.code == 1003

    def test_realtime_probe_tts_config_not_found(
        self,
        client: TestClient,
        auth_token: str,
    ):
        websocket = self._open_realtime_tts_probe(client, "missing", auth_token)
        with websocket:
            self._start_realtime_tts_probe_session(websocket, auth_token)
            assert websocket.receive_json() == {
                "event": "error",
                "info": {
                    "code": "tts_not_found",
                    "message": "TTS config not found",
                },
            }
            with pytest.raises(WebSocketDisconnect) as exc_info:
                websocket.receive_json()
            assert exc_info.value.code == 4404

    def test_realtime_probe_tts_config_provider_missing(
        self,
        client: TestClient,
        auth_token: str,
    ):
        config_uuid = self._create_realtime_tts(client, auth_token)
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=None),
        ):
            websocket = self._open_realtime_tts_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_tts_probe_session(websocket, auth_token)
                assert websocket.receive_json() == {
                    "event": "error",
                    "info": {
                        "code": "provider_unmounted",
                        "message": "Speech provider is not mounted",
                    },
                }
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    websocket.receive_json()
                assert exc_info.value.code == 1013

    def test_realtime_probe_tts_config_synthesis_error(
        self,
        client: TestClient,
        auth_token: str,
    ):
        config_uuid = self._create_realtime_tts(client, auth_token)

        async def stream_async(_text):
            raise SpeechError("vendor failed")
            yield b""

        synthesizer = MagicMock()
        synthesizer.stream_async = stream_async
        synthesizer.__aenter__ = AsyncMock(return_value=synthesizer)
        synthesizer.__aexit__ = AsyncMock(return_value=None)

        async def get_synthesizer(_options, **_kwargs):
            return synthesizer

        provider = MagicMock()
        provider.get_synthesizer = get_synthesizer
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            websocket = self._open_realtime_tts_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_tts_probe_session(websocket, auth_token)
                assert websocket.receive_json() == {"event": "ready", "info": {}}
                assert websocket.receive_json() == {
                    "event": "error",
                    "info": {
                        "code": "synthesis_failed",
                        "message": "vendor failed",
                    },
                }
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    websocket.receive_json()
                assert exc_info.value.code == 1011

    def test_normal_user_can_probe_global_tts_config(
        self,
        client: TestClient,
        admin_token: str,
        auth_token: str,
    ):
        config_uuid = self._create_realtime_tts(client, admin_token)
        member_view = client.get(
            "/configs/tts/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert member_view.status_code == 200
        assert member_view.json()["total"] == 1
        assert member_view.json()["results"][0]["uuid"] == config_uuid

        provider = FakeSpeechProvider(audio=(b"abc",))
        with patch(
            "fivccliche.modules.agent_configs.routers.get_speech_provider_async",
            new=AsyncMock(return_value=provider),
        ):
            websocket = self._open_realtime_tts_probe(client, config_uuid, auth_token)
            with websocket:
                self._start_realtime_tts_probe_session(websocket, auth_token)
                assert websocket.receive_json() == {"event": "ready", "info": {}}
                assert websocket.receive_json() == {
                    "event": "audio",
                    "info": {"data_b64": "YWJj"},
                }
                assert websocket.receive_json() == {"event": "complete", "info": {}}


class TestAgentConfigAPI:
    """Test cases for Agent Config API endpoints."""

    def test_create_agent_config_unauthorized(self, client: TestClient):
        """Test creating agent config without authentication."""
        response = client.post(
            "/configs/agents/",
            json={
                "id": "agent-1",
                "model_id": "model123",
            },
        )
        assert response.status_code == 401

    def test_create_agent_config(self, client: TestClient, auth_token: str):
        """Test creating a new agent config."""
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-1",
                "description": "Test agent",
                "model_id": "model123",
                "system_prompt": "You are a helpful assistant",
                "response_format": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                },
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "agent-1"
        assert data["model_id"] == "model123"
        assert data["response_format"] == {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
        }
        assert "user_uuid" in data

    def test_list_agent_configs(self, client: TestClient, auth_token: str):
        """Test listing agent configs."""
        for i in range(3):
            client.post(
                "/configs/agents/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"agent-{i}",
                    "model_id": f"model-{i}",
                },
            )

        response = client.get(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_get_agent_config(self, client: TestClient, auth_token: str):
        """Test getting a specific agent config."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-get",
                "model_id": "model123",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "agent-get"
        assert "user_uuid" in data

    def test_get_agent_config_not_found(self, client: TestClient, auth_token: str):
        """Test getting non-existent agent config."""
        response = client.get(
            "/configs/agents/nonexistent",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_update_agent_config(self, client: TestClient, auth_token: str):
        """Test updating an agent config."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-update",
                "model_id": "model123",
                "system_prompt": "Old prompt",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-update",
                "model_id": "model123",
                "system_prompt": "New prompt",
                "response_format": {
                    "type": "object",
                    "properties": {"result": {"type": "integer"}},
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["system_prompt"] == "New prompt"
        assert data["response_format"] == {
            "type": "object",
            "properties": {"result": {"type": "integer"}},
        }

    def test_agent_config_extra_roundtrip(self, client: TestClient, auth_token: str):
        """Test persisting AgentConfig.extra on agent configs."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-extra",
                "model_id": "model123",
                "extra": {"pipeline_params": {"allow_interruptions": True}},
            },
        )
        assert create_response.status_code == 201
        assert create_response.json()["extra"] == {"pipeline_params": {"allow_interruptions": True}}
        config_uuid = create_response.json()["uuid"]

        got = client.get(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert got.json()["extra"]["pipeline_params"]["allow_interruptions"] is True

        cleared = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"extra": None},
        )
        assert cleared.status_code == 200
        assert cleared.json()["extra"] is None

    def test_update_agent_config_clears_nullable_fields(self, client: TestClient, auth_token: str):
        """Test PATCH with explicit null clears nullable agent fields."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-clear-nullable-api",
                "description": "Agent with nullable fields",
                "model_id": "model123",
                "system_prompt": "Original prompt",
                "response_format": {"type": "object"},
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-clear-nullable-api",
                "system_prompt": None,
                "response_format": None,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["system_prompt"] is None
        assert data["response_format"] is None
        assert data["description"] == "Agent with nullable fields"
        assert data["model_id"] == "model123"

    def test_delete_agent_config(self, client: TestClient, auth_token: str):
        """Test deleting an agent config."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-delete",
                "model_id": "model123",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 204

        response = client.get(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_create_agent_config_with_is_frozen(self, client: TestClient, auth_token: str):
        """Test creating an agent config with is_frozen=True."""
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-frozen-create",
                "model_id": "model123",
                "is_frozen": True,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "agent-frozen-create"
        assert data["is_frozen"] is True

    def test_update_frozen_agent_config_rejected(self, client: TestClient, auth_token: str):
        """Test that PATCH on a frozen agent config (non-is_frozen fields) is rejected."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-frozen-update",
                "model_id": "model123",
                "system_prompt": "Old prompt",
                "is_frozen": True,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "system_prompt": "New prompt",
            },
        )
        assert response.status_code == 403
        assert "frozen" in response.json()["detail"].lower()

    def test_unfreeze_agent_config_via_patch(self, client: TestClient, auth_token: str):
        """Test that PATCH with only is_frozen=False can unfreeze a frozen agent."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-unfreeze",
                "model_id": "model123",
                "is_frozen": True,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "is_frozen": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_frozen"] is False

        # After unfreezing, normal edits should succeed.
        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "system_prompt": "Now editable",
            },
        )
        assert response.status_code == 200
        assert response.json()["system_prompt"] == "Now editable"

    def test_delete_frozen_agent_config_rejected(self, client: TestClient, auth_token: str):
        """Test that DELETE on a frozen agent config is rejected."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-frozen-delete",
                "model_id": "model123",
                "is_frozen": True,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 403
        assert "frozen" in response.json()["detail"].lower()

        # Unfreeze then delete should succeed.
        client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"is_frozen": False},
        )
        response = client.delete(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 204

    def test_create_agent_config_with_skill_ids(self, client: TestClient, auth_token: str):
        """Test creating agent config with skill_ids."""
        skill_ids = ["skill1", "skill2", "skill3"]
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-with-skills",
                "model_id": "model123",
                "description": "Agent with skills",
                "skill_ids": skill_ids,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "agent-with-skills"
        assert data["skill_ids"] == skill_ids
        assert "user_uuid" in data

    def test_create_agent_config_with_both_tools_and_skills(
        self, client: TestClient, auth_token: str
    ):
        """Test creating agent config with both tool_ids and skill_ids."""
        tool_ids = ["tool1", "tool2"]
        skill_ids = ["skill1", "skill2"]
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-with-both",
                "model_id": "model123",
                "tool_ids": tool_ids,
                "skill_ids": skill_ids,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["tool_ids"] == tool_ids
        assert data["skill_ids"] == skill_ids

    def test_update_agent_config_add_skill_ids(self, client: TestClient, auth_token: str):
        """Test updating agent config to add skill_ids."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-update-skills",
                "model_id": "model123",
            },
        )
        config_uuid = create_response.json()["uuid"]

        skill_ids = ["skill1", "skill2"]
        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-update-skills",
                "model_id": "model123",
                "skill_ids": skill_ids,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["skill_ids"] == skill_ids

    def test_update_agent_config_modify_skill_ids(self, client: TestClient, auth_token: str):
        """Test updating agent config to modify skill_ids."""
        initial_skill_ids = ["skill1", "skill2"]
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-modify-skills",
                "model_id": "model123",
                "skill_ids": initial_skill_ids,
            },
        )
        config_uuid = create_response.json()["uuid"]

        # Verify initial skill_ids
        get_response = client.get(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.json()["skill_ids"] == initial_skill_ids

        # Update to different skill_ids
        new_skill_ids = ["skill3", "skill4", "skill5"]
        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-modify-skills",
                "model_id": "model123",
                "skill_ids": new_skill_ids,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["skill_ids"] == new_skill_ids

    def test_get_agent_config_preserves_skill_ids(self, client: TestClient, auth_token: str):
        """Test that retrieving agent config preserves skill_ids."""
        skill_ids = ["skill1"]
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-get-skills",
                "model_id": "model123",
                "skill_ids": skill_ids,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["skill_ids"] == skill_ids

    def test_create_agent_rejects_undeclared_placeholder(self, client: TestClient, auth_token: str):
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-avatar",
                "model_id": "model123",
                "system_prompt": "You are ${avatar_name}",
            },
        )
        assert response.status_code == 422

    def test_create_agent_accepts_declared_placeholder(self, client: TestClient, auth_token: str):
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-avatar-ok",
                "model_id": "model123",
                "system_prompt": "You are ${avatar_name}, now ${time}",
                "extra": {"context_defaults": {"avatar_name": "月兔"}},
            },
        )
        assert response.status_code == 201
        assert response.json()["extra"]["context_defaults"]["avatar_name"] == "月兔"

    def test_update_agent_rejects_undeclared_placeholder(self, client: TestClient, auth_token: str):
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-avatar-patch",
                "model_id": "model123",
                "system_prompt": "now ${time}",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        keep_response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"description": "still timed"},
        )
        assert keep_response.status_code == 200

        response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"system_prompt": "You are ${avatar_name}"},
        )
        assert response.status_code == 422


class TestToolConfigAPI:
    """Test cases for Tool Config API endpoints."""

    def test_indexing_tool_unauthorized(self, client: TestClient):
        """Test indexing tool without authentication."""
        response = client.post("/configs/tools/index")
        assert response.status_code == 401

    def test_indexing_tool_success(self, client: TestClient, auth_token: str):
        """Test successful tool indexing."""
        from unittest.mock import patch

        # Mock the create_tool_retriever function and its return value
        from unittest.mock import AsyncMock

        mock_tool_retriever = AsyncMock()
        mock_tool_retriever.index_tools_async = AsyncMock()

        with patch(
            "fivccliche.modules.agent_configs.routers.create_tool_retriever_async"
        ) as mock_create:
            mock_create.return_value = mock_tool_retriever

            response = client.post(
                "/configs/tools/index",
                headers={"Authorization": f"Bearer {auth_token}"},
            )

            assert response.status_code == 200
            # Verify create_tool_retriever_async was called
            assert mock_create.called
            # Verify index_tools_async was called on the retriever
            mock_tool_retriever.index_tools_async.assert_called_once()

    def test_indexing_tool_with_existing_tools(self, client: TestClient, auth_token: str):
        """Test indexing tool when user has existing tool configs."""
        from unittest.mock import patch

        # Create some tool configs first
        for i in range(3):
            client.post(
                "/configs/tools/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"tool-index-{i}",
                    "description": f"Tool for indexing {i}",
                    "transport": "stdio",
                    "command": "python",
                },
            )

        # Mock the create_tool_retriever function
        from unittest.mock import AsyncMock

        mock_tool_retriever = AsyncMock()
        mock_tool_retriever.index_tools_async = AsyncMock()

        with patch(
            "fivccliche.modules.agent_configs.routers.create_tool_retriever_async"
        ) as mock_create:
            mock_create.return_value = mock_tool_retriever

            response = client.post(
                "/configs/tools/index",
                headers={"Authorization": f"Bearer {auth_token}"},
            )

            assert response.status_code == 200
            # Verify the tool retriever was created with correct parameters
            assert mock_create.called
            call_kwargs = mock_create.call_args.kwargs
            assert "tool_backend" in call_kwargs
            assert "tool_config_repository" in call_kwargs
            assert "embedding_backend" in call_kwargs
            assert "embedding_config_repository" in call_kwargs
            assert "space_id" in call_kwargs
            # Verify index_tools_async was called
            mock_tool_retriever.index_tools_async.assert_called_once()

    def test_indexing_tool_calls_config_provider_methods(self, client: TestClient, auth_token: str):
        """Test that indexing tool calls all required config provider methods."""
        from unittest.mock import AsyncMock, patch

        mock_tool_retriever = AsyncMock()
        mock_tool_retriever.index_tools_async = AsyncMock()

        with patch(
            "fivccliche.modules.agent_configs.routers.create_tool_retriever_async"
        ) as mock_create:
            mock_create.return_value = mock_tool_retriever

            response = client.post(
                "/configs/tools/index",
                headers={"Authorization": f"Bearer {auth_token}"},
            )

            assert response.status_code == 200
            # Verify create_tool_retriever_async was called with all required parameters
            call_kwargs = mock_create.call_args.kwargs
            assert "tool_backend" in call_kwargs
            assert "tool_config_repository" in call_kwargs
            assert "embedding_backend" in call_kwargs
            assert "embedding_config_repository" in call_kwargs
            assert "space_id" in call_kwargs

    def test_indexing_tool_exception_handling(self, client: TestClient, auth_token: str):
        """Test indexing tool handles exceptions from index_tools."""
        from unittest.mock import AsyncMock, patch

        mock_tool_retriever = AsyncMock()
        mock_tool_retriever.index_tools_async = AsyncMock(side_effect=Exception("Indexing failed"))

        with patch(
            "fivccliche.modules.agent_configs.routers.create_tool_retriever_async"
        ) as mock_create:
            mock_create.return_value = mock_tool_retriever

            # The endpoint doesn't explicitly handle exceptions, so it should raise
            with pytest.raises(Exception) as exc_info:  # noqa
                client.post(
                    "/configs/tools/index",
                    headers={"Authorization": f"Bearer {auth_token}"},
                )
            assert "Indexing failed" in str(exc_info.value)

    def test_indexing_tool_with_different_users(self, client: TestClient):
        """Test that indexing tool uses correct user context."""
        from unittest.mock import patch

        # Create two different users
        admin_token = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123"},
        ).json()["access_token"]

        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        # Create first user
        client.post(
            "/users/",
            json={
                "username": "user1",
                "email": "user1@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user1_token = client.post(
            "/users/login",
            json={"username": "user1", "password": "password123"},
        ).json()["access_token"]

        # Create second user
        client.post(
            "/users/",
            json={
                "username": "user2",
                "email": "user2@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user2_token = client.post(
            "/users/login",
            json={"username": "user2", "password": "password123"},
        ).json()["access_token"]

        from unittest.mock import AsyncMock

        mock_tool_retriever = AsyncMock()
        mock_tool_retriever.index_tools_async = AsyncMock()

        with patch(
            "fivccliche.modules.agent_configs.routers.create_tool_retriever_async"
        ) as mock_create:
            mock_create.return_value = mock_tool_retriever

            # Call indexing for user1
            response1 = client.post(
                "/configs/tools/index",
                headers={"Authorization": f"Bearer {user1_token}"},
            )
            assert response1.status_code == 200

            # Get the space_id used for user1
            call_kwargs_1 = mock_create.call_args.kwargs
            space_id_1 = call_kwargs_1["space_id"]

            # Call indexing for user2
            response2 = client.post(
                "/configs/tools/index",
                headers={"Authorization": f"Bearer {user2_token}"},
            )
            assert response2.status_code == 200

            # Get the space_id used for user2
            call_kwargs_2 = mock_create.call_args.kwargs
            space_id_2 = call_kwargs_2["space_id"]

            # Verify different users have different space_ids
            assert space_id_1 != space_id_2

    def test_create_tool_config_unauthorized(self, client: TestClient):
        """Test creating tool config without authentication."""
        response = client.post(
            "/configs/tools/",
            json={
                "id": "test-tool",
                "transport": "stdio",
            },
        )
        assert response.status_code == 401

    def test_create_tool_config(self, client: TestClient, auth_token: str):
        """Test creating a tool config."""
        response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "test-tool",
                "description": "Test tool",
                "transport": "stdio",
                "command": "python",
                "args": ["script.py"],
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "test-tool"
        assert data["description"] == "Test tool"
        assert data["transport"] == "stdio"
        assert data["command"] == "python"
        assert data["args"] == ["script.py"]
        assert data["is_active"] is True  # Default value should be True
        assert "uuid" in data
        assert "user_uuid" in data

    def test_list_tool_configs(self, client: TestClient, auth_token: str):
        """Test listing tool configs."""
        # Create multiple tool configs
        for i in range(3):
            client.post(
                "/configs/tools/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"tool-{i}",
                    "description": f"Tool {i}",
                    "transport": "stdio",
                },
            )

        response = client.get(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_list_tool_configs_with_pagination(self, client: TestClient, auth_token: str):
        """Test listing tool configs with pagination."""
        # Create multiple tool configs
        for i in range(5):
            client.post(
                "/configs/tools/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"tool-page-{i}",
                    "description": f"Tool page {i}",
                    "transport": "stdio",
                },
            )

        response = client.get(
            "/configs/tools/?skip=0&limit=2",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 5
        assert len(data["results"]) == 2

    def test_get_tool_config(self, client: TestClient, auth_token: str):
        """Test getting a tool config."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-get",
                "description": "Tool get",
                "transport": "sse",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "tool-get"
        assert data["transport"] == "sse"
        assert "user_uuid" in data

    def test_get_tool_config_not_found(self, client: TestClient, auth_token: str):
        """Test getting a non-existent tool config."""
        response = client.get(
            "/configs/tools/nonexistent-uuid",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_update_tool_config(self, client: TestClient, auth_token: str):
        """Test updating a tool config."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-update",
                "description": "Tool update",
                "transport": "stdio",
                "command": "python",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-update",
                "description": "Tool update",
                "transport": "sse",
                "command": "node",
                "url": "http://example.com",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["transport"] == "sse"
        assert data["command"] == "node"
        assert data["url"] == "http://example.com"

    def test_update_tool_config_is_active(self, client: TestClient, auth_token: str):
        """Test updating the is_active field of a tool config."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-is-active",
                "description": "Tool is active",
                "transport": "stdio",
            },
        )
        config_uuid = create_response.json()["uuid"]
        assert create_response.json()["is_active"] is True

        # Update to deactivate
        response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-is-active",
                "description": "Tool is active",
                "transport": "stdio",
                "is_active": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_active"] is False

        # Update to reactivate
        response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-is-active",
                "description": "Tool is active",
                "transport": "stdio",
                "is_active": True,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_active"] is True

    def test_delete_tool_config(self, client: TestClient, auth_token: str):
        """Test deleting a tool config."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-delete",
                "description": "Tool delete",
                "transport": "stdio",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 204

        response = client.get(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_tool_config_with_all_fields(self, client: TestClient, auth_token: str):
        """Test creating a tool config with all fields."""
        response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-full",
                "transport": "streamable_http",
                "description": "A complete tool config",
                "command": "bash",
                "args": ["script.sh", "--verbose"],
                "env": {"PATH": "/usr/bin", "DEBUG": "true"},
                "url": "http://localhost:8000/tool",
                "is_active": True,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "tool-full"
        assert data["transport"] == "streamable_http"
        assert data["description"] == "A complete tool config"
        assert data["command"] == "bash"
        assert data["args"] == ["script.sh", "--verbose"]
        assert data["env"] == {"PATH": "/usr/bin", "DEBUG": "true"}
        assert data["url"] == "http://localhost:8000/tool"
        assert data["is_active"] is True

    def test_update_tool_config_via_repository(self, client: TestClient, auth_token: str):
        """Test updating a tool config via repository (create new)."""
        # This test verifies that the update_tool_config_async method works
        # by creating a new tool config through the API
        response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-repo-update",
                "description": "Tool repo update",
                "transport": "stdio",
                "command": "python",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "tool-repo-update"
        assert data["transport"] == "stdio"
        assert data["command"] == "python"

    def test_update_tool_config_via_repository_update_existing(
        self, client: TestClient, auth_token: str
    ):
        """Test updating an existing tool config via repository."""
        # Create initial config
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-repo-update-existing",
                "description": "Initial description",
                "transport": "stdio",
                "command": "python",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Update via PATCH endpoint
        update_response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-repo-update-existing",
                "description": "Updated description",
                "transport": "sse",
                "command": "node",
                "url": "http://example.com",
            },
        )
        assert update_response.status_code == 200
        data = update_response.json()
        assert data["description"] == "Updated description"
        assert data["transport"] == "sse"
        assert data["command"] == "node"
        assert data["url"] == "http://example.com"

    def test_update_tool_config_partial_update(self, client: TestClient, auth_token: str):
        """Test partial update of a tool config."""
        # Create initial config
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-partial-update",
                "description": "Initial description",
                "transport": "stdio",
                "command": "python",
                "args": ["script.py"],
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Partial update - only change description and transport
        update_response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-partial-update",
                "description": "Updated description",
                "transport": "sse",
            },
        )
        assert update_response.status_code == 200
        data = update_response.json()
        assert data["description"] == "Updated description"
        assert data["transport"] == "sse"
        # Command and args should remain unchanged
        assert data["command"] == "python"
        assert data["args"] == ["script.py"]

    def test_create_tool_config_with_functions(self, client: TestClient, auth_token: str):
        """Test creating a tool config with functions field set."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-with-functions",
                "description": "Builtin tool",
                "transport": "function",
                "functions": ["read_file", "write_file"],
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()
        assert data["functions"] == ["read_file", "write_file"]
        assert data["transport"] == "function"

    def test_update_tool_config_functions(self, client: TestClient, auth_token: str):
        """Test PATCH to set functions field on a tool config."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-update-functions",
                "description": "Tool",
                "transport": "stdio",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]
        assert create_response.json()["functions"] is None

        update_response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-update-functions",
                "functions": ["my_fn"],
            },
        )
        assert update_response.status_code == 200
        assert update_response.json()["functions"] == ["my_fn"]

    def test_update_tool_config_clears_nullable_fields(self, client: TestClient, auth_token: str):
        """Test PATCH with explicit null clears nullable tool fields."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-clear-nullable-api",
                "description": "Tool",
                "transport": "stdio",
                "command": "python",
                "args": ["script.py"],
                "env": {"DEBUG": "1"},
                "functions": ["my_fn"],
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        update_response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-clear-nullable-api",
                "args": None,
                "env": None,
                "functions": None,
            },
        )

        assert update_response.status_code == 200
        data = update_response.json()
        assert data["args"] is None
        assert data["env"] is None
        assert data["functions"] is None
        assert data["command"] == "python"

    def test_create_tool_config_with_function_transport(self, client: TestClient, auth_token: str):
        """Test that transport='function' is accepted when creating a tool config."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-function-transport",
                "description": "Function transport tool",
                "transport": "function",
            },
        )
        assert create_response.status_code == 201
        assert create_response.json()["transport"] == "function"

    def test_tool_config_functions_none_by_default(self, client: TestClient, auth_token: str):
        """Test that tool configs return functions: null when functions is not set."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-no-functions",
                "description": "Tool without functions",
                "transport": "stdio",
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()
        assert "functions" in data
        assert data["functions"] is None


class TestSkillConfigAPI:
    """Test cases for Skill Config API endpoints."""

    def test_update_skill_config_clears_resources(self, client: TestClient, auth_token: str):
        """Test PATCH with explicit null clears nullable skill resources."""
        create_response = client.post(
            "/configs/skills/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "skill-clear-resources-api",
                "description": "Skill with resources",
                "instructions": "Use the attached resources.",
                "resources": {"notes": "original"},
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/skills/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"id": "skill-clear-resources-api", "resources": None},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["resources"] is None
        assert data["description"] == "Skill with resources"
        assert data["instructions"] == "Use the attached resources."


class TestQuestionConfigAPI:
    """Test cases for Question Config API endpoints."""

    def test_create_question_unauthorized(self, client: TestClient):
        """Test creating question config without authentication."""
        response = client.post(
            "/configs/questions/",
            json={
                "id": "question-unauthorized",
                "question": "Is authentication required?",
            },
        )

        assert response.status_code == 401

    def test_create_question(self, client: TestClient, auth_token: str):
        """Test creating a question config."""
        response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-create",
                "question": "What should the agent ask?",
                "answer": "The agent should ask for context.",
                "is_active": True,
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "question-create"
        assert data["question"] == "What should the agent ask?"
        assert data["answer"] == "The agent should ask for context."
        assert data["is_active"] is True
        assert "uuid" in data
        assert "user_uuid" in data
        assert "updated_at" in data
        assert "updated_user_uuid" in data

    def test_create_question_defaults_to_inactive(self, client: TestClient, auth_token: str):
        """Test question config default active state."""
        response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-default",
                "question": "Does this default inactive?",
            },
        )

        assert response.status_code == 201
        assert response.json()["is_active"] is False

    def test_create_question_defaults_is_to_user_false(self, client: TestClient, auth_token: str):
        """Test question config defaults to a user-to-agent question."""
        response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-default-direction",
                "question": "Does this default to the user asking?",
            },
        )

        assert response.status_code == 201
        assert response.json()["is_to_user"] is False

    def test_create_question_is_to_user_true(self, client: TestClient, auth_token: str):
        """Test creating a question asked to the user."""
        response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-to-user",
                "question": "What should the user answer?",
                "is_to_user": True,
            },
        )

        assert response.status_code == 201
        assert response.json()["is_to_user"] is True

    def test_list_questions(self, client: TestClient, auth_token: str):
        """Test listing question configs."""
        for i in range(3):
            client.post(
                "/configs/questions/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"question-list-{i}",
                    "question": f"Question {i}?",
                    "answer": f"Answer {i}.",
                },
            )

        response = client.get(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3
        assert {result["answer"] for result in data["results"]} == {
            "Answer 0.",
            "Answer 1.",
            "Answer 2.",
        }

    def test_list_questions_with_pagination(self, client: TestClient, auth_token: str):
        """Test listing question configs with pagination."""
        for i in range(5):
            client.post(
                "/configs/questions/",
                headers={"Authorization": f"Bearer {auth_token}"},
                json={
                    "id": f"question-page-{i}",
                    "question": f"Paged question {i}?",
                },
            )

        response = client.get(
            "/configs/questions/?skip=0&limit=2",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 5
        assert len(data["results"]) == 2

    def test_list_questions_filters_active(self, client: TestClient, auth_token: str):
        """Test listing question configs filtered to active questions."""
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-active-1",
                "question": "Active API question one?",
                "is_active": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-active-2",
                "question": "Active API question two?",
                "is_active": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-inactive",
                "question": "Inactive API question?",
                "is_active": False,
            },
        )

        response = client.get(
            "/configs/questions/?is_active=true",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert {result["id"] for result in data["results"]} == {
            "question-api-active-1",
            "question-api-active-2",
        }
        assert all(result["is_active"] is True for result in data["results"])

    def test_list_questions_filters_inactive(self, client: TestClient, auth_token: str):
        """Test listing question configs filtered to inactive questions."""
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-active",
                "question": "Active API question?",
                "is_active": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-inactive-1",
                "question": "Inactive API question one?",
                "is_active": False,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-inactive-2",
                "question": "Inactive API question two?",
                "is_active": False,
            },
        )

        response = client.get(
            "/configs/questions/?is_active=false",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert {result["id"] for result in data["results"]} == {
            "question-api-inactive-1",
            "question-api-inactive-2",
        }
        assert all(result["is_active"] is False for result in data["results"])

    def test_list_questions_filters_is_to_user_true(self, client: TestClient, auth_token: str):
        """Test listing question configs asked to the user."""
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-to-user",
                "question": "Asked to the user?",
                "is_to_user": True,
                "is_active": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-to-agent-active",
                "question": "Asked to the agent and active?",
                "is_to_user": False,
                "is_active": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-to-agent",
                "question": "Asked to the agent?",
            },
        )

        response = client.get(
            "/configs/questions/?is_to_user=true",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["results"][0]["id"] == "question-api-to-user"
        assert data["results"][0]["is_to_user"] is True

        combined = client.get(
            "/configs/questions/?is_to_user=false&is_active=true",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert combined.status_code == 200
        combined_data = combined.json()
        assert combined_data["total"] == 1
        assert combined_data["results"][0]["id"] == "question-api-to-agent-active"

    def test_list_questions_filters_is_to_user_false(self, client: TestClient, auth_token: str):
        """Test listing question configs asked to the agent."""
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-direction-user",
                "question": "Asked to the user?",
                "is_to_user": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-direction-agent",
                "question": "Asked to the agent?",
                "is_to_user": False,
            },
        )

        response = client.get(
            "/configs/questions/?is_to_user=false",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["results"][0]["id"] == "question-api-direction-agent"
        assert data["results"][0]["is_to_user"] is False

    def test_list_questions_without_is_to_user_returns_both(
        self, client: TestClient, auth_token: str
    ):
        """Test listing question configs returns both directions when unfiltered."""
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-both-user",
                "question": "Asked to the user?",
                "is_to_user": True,
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-api-both-agent",
                "question": "Asked to the agent?",
            },
        )

        response = client.get(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert {result["id"] for result in data["results"]} == {
            "question-api-both-user",
            "question-api-both-agent",
        }

    def test_list_questions_is_global(self, client: TestClient, auth_token: str, admin_token: str):
        """Test listing questions filtered by is_global."""
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "question-global",
                "question": "Global?",
                "answer": "Yes",
            },
        )
        client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-owned",
                "question": "Owned?",
                "answer": "Yes",
            },
        )

        global_only = client.get(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            params={"is_global": True},
        )
        assert global_only.status_code == 200
        assert all(item["user_uuid"] is None for item in global_only.json()["results"])
        assert "question-global" in [item["id"] for item in global_only.json()["results"]]

        owned_only = client.get(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            params={"is_global": False},
        )
        assert owned_only.status_code == 200
        assert [item["id"] for item in owned_only.json()["results"]] == ["question-owned"]

    def test_get_question(self, client: TestClient, auth_token: str):
        """Test getting a question config."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-get",
                "question": "Can this be fetched?",
                "answer": "Yes, it can.",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.get(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "question-get"
        assert data["question"] == "Can this be fetched?"
        assert data["answer"] == "Yes, it can."

    def test_get_question_not_found(self, client: TestClient, auth_token: str):
        """Test getting a non-existent question config."""
        response = client.get(
            "/configs/questions/nonexistent-uuid",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 404

    def test_update_question(self, client: TestClient, auth_token: str):
        """Test updating a question config."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-update",
                "question": "Original question?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-update",
                "question": "Updated question?",
                "answer": "Updated answer.",
                "is_active": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["question"] == "Updated question?"
        assert data["answer"] == "Updated answer."
        assert data["is_active"] is True

    def test_update_question_partial(self, client: TestClient, auth_token: str):
        """Test partial update of a question config."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-partial",
                "question": "Original partial question?",
                "answer": "Original partial answer.",
                "is_active": True,
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-partial",
                "question": "Updated partial question?",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["question"] == "Updated partial question?"
        assert data["answer"] == "Original partial answer."
        assert data["is_active"] is True

    def test_update_question_is_to_user(self, client: TestClient, auth_token: str):
        """Test PATCH sets is_to_user to true and then false."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-patch-direction",
                "question": "Who is this asked of?",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        to_user = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"is_to_user": True},
        )
        assert to_user.status_code == 200
        assert to_user.json()["is_to_user"] is True

        to_agent = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"is_to_user": False},
        )
        assert to_agent.status_code == 200
        assert to_agent.json()["is_to_user"] is False

    def test_update_question_omits_is_to_user(self, client: TestClient, auth_token: str):
        """Test PATCH that omits is_to_user leaves the stored value."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-patch-omit-direction",
                "question": "Asked to the user?",
                "is_to_user": True,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"question": "Still asked to the user?"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["question"] == "Still asked to the user?"
        assert data["is_to_user"] is True

    def test_update_question_rejects_null_is_to_user(self, client: TestClient, auth_token: str):
        """Test PATCH null is_to_user is rejected."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-patch-null-direction",
                "question": "Asked to the user?",
                "is_to_user": True,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"is_to_user": None},
        )

        assert response.status_code == 422

    def test_update_question_clears_answer(self, client: TestClient, auth_token: str):
        """Test PATCH with explicit null clears nullable question answer."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-clear-answer-api",
                "question": "Original clear answer question?",
                "answer": "Original answer.",
                "is_active": True,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"id": "question-clear-answer-api", "answer": None},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] is None
        assert data["question"] == "Original clear answer question?"
        assert data["is_active"] is True

    def test_delete_question(self, client: TestClient, auth_token: str):
        """Test deleting a question config."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-delete",
                "question": "Delete this?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 204

        response = client.get(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404

    def test_user_cannot_update_other_user_question(
        self, client: TestClient, auth_token: str, other_user_token: str
    ):
        """Test that users cannot update another user's question config."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-auth-user",
                "question": "Can another user edit this?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {other_user_token}"},
            json={
                "id": "question-auth-user",
                "question": "Changed by another user?",
            },
        )

        assert response.status_code == 404

    def test_user_cannot_delete_other_user_question(
        self, client: TestClient, auth_token: str, other_user_token: str
    ):
        """Test that users cannot delete another user's question config."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-delete-auth",
                "question": "Can another user delete this?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {other_user_token}"},
        )

        assert response.status_code == 404

    def test_superuser_can_update_global_question(self, client: TestClient, admin_token: str):
        """Test that superusers can update global question configs."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-question-update",
                "question": "Global original?",
            },
        )
        config_uuid = create_response.json()["uuid"]
        assert create_response.json()["user_uuid"] is None

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-question-update",
                "question": "Global updated?",
                "is_active": True,
            },
        )

        assert response.status_code == 200
        assert response.json()["question"] == "Global updated?"
        assert response.json()["is_active"] is True

    def test_superuser_can_delete_global_question(self, client: TestClient, admin_token: str):
        """Test that superusers can delete global question configs."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-question-delete",
                "question": "Global delete?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

    def test_regular_user_cannot_update_global_question(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that regular users cannot update global question configs."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-question-regular-update",
                "question": "Global regular update?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.patch(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "global-question-regular-update",
                "question": "Blocked update?",
            },
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_regular_user_cannot_delete_global_question(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that regular users cannot delete global question configs."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-question-regular-delete",
                "question": "Global regular delete?",
            },
        )
        config_uuid = create_response.json()["uuid"]

        response = client.delete(
            f"/configs/questions/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_question_response_has_expected_fields(self, client: TestClient, auth_token: str):
        """Test question config response field shape."""
        create_response = client.post(
            "/configs/questions/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "question-fields",
                "question": "Are all fields present?",
            },
        )

        assert create_response.status_code == 201
        data = create_response.json()
        assert set(data).issuperset(
            {
                "uuid",
                "id",
                "question",
                "answer",
                "is_active",
                "is_to_user",
                "user_uuid",
                "updated_at",
                "updated_user_uuid",
            }
        )
        assert isinstance(data["uuid"], str)
        assert isinstance(data["id"], str)
        assert isinstance(data["question"], str)
        assert data["answer"] is None or isinstance(data["answer"], str)
        assert isinstance(data["is_active"], bool)
        assert isinstance(data["is_to_user"], bool)
        assert data["user_uuid"] is None or isinstance(data["user_uuid"], str)


CONFIG_OWNERSHIP_CASES = [
    pytest.param(
        "/configs/embeddings/",
        {
            "id": "owned-config",
            "provider": "openai",
            "model": "text-embedding-3-small",
            "api_key": "test-key",
        },
        {},
        id="embedding",
    ),
    pytest.param(
        "/configs/models/",
        {
            "id": "owned-config",
            "provider": "openai",
            "model": "gpt-4",
            "api_key": "test-key",
        },
        {},
        id="llm",
    ),
    pytest.param(
        "/configs/agents/",
        {"id": "owned-config", "model_id": "llm-for-agent"},
        {
            "/configs/models/": {
                "id": "llm-for-agent",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            }
        },
        id="agent",
    ),
    pytest.param(
        "/configs/tools/",
        {
            "id": "owned-config",
            "transport": "stdio",
            "description": "Test tool",
            "command": "python",
        },
        {},
        id="tool",
    ),
    pytest.param(
        "/configs/skills/",
        {
            "id": "owned-config",
            "description": "Test skill",
            "instructions": "Test instructions",
        },
        {},
        id="skill",
    ),
    pytest.param(
        "/configs/questions/",
        {
            "id": "owned-config",
            "question": "Owned question?",
        },
        {},
        id="question",
    ),
]


@pytest.mark.parametrize(("path", "payload", "setup"), CONFIG_OWNERSHIP_CASES)
class TestConfigsAuthorization:
    """Cross-type: a user cannot update or delete another user's config."""

    def _create_owned(self, client, auth_token, path, payload, setup):
        headers = {"Authorization": f"Bearer {auth_token}"}
        for setup_path, setup_payload in setup.items():
            response = client.post(setup_path, headers=headers, json=setup_payload)
            assert response.status_code == 201
        response = client.post(path, headers=headers, json=payload)
        assert response.status_code == 201
        return response.json()["uuid"]

    def test_user_cannot_update_other_user_config(
        self, client: TestClient, auth_token: str, other_user_token: str, path, payload, setup
    ):
        config_uuid = self._create_owned(client, auth_token, path, payload, setup)
        response = client.patch(
            f"{path}{config_uuid}",
            headers={"Authorization": f"Bearer {other_user_token}"},
            json={**payload, "description": "Hacked"},
        )
        assert response.status_code == 404

    def test_user_cannot_delete_other_user_config(
        self, client: TestClient, auth_token: str, other_user_token: str, path, payload, setup
    ):
        config_uuid = self._create_owned(client, auth_token, path, payload, setup)
        response = client.delete(
            f"{path}{config_uuid}",
            headers={"Authorization": f"Bearer {other_user_token}"},
        )
        assert response.status_code == 404

    def test_superuser_can_retrieve_but_not_list_other_user_config(
        self, client: TestClient, auth_token: str, admin_token: str, path, payload, setup
    ):
        config_uuid = self._create_owned(client, auth_token, path, payload, setup)
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        assert client.post(path, headers=admin_headers, json=payload).status_code == 201
        retrieved = client.get(f"{path}{config_uuid}", headers=admin_headers)
        assert retrieved.status_code == 200
        assert retrieved.json()["uuid"] == config_uuid

        listed = client.get(path, headers=admin_headers)
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["results"][0]["uuid"] != config_uuid


class TestGlobalConfigAuthorization:
    """Test cases for global config authorization (superuser privileges)."""

    def test_superuser_can_update_global_embedding_config(
        self, client: TestClient, admin_token: str
    ):
        """Test that superuser can update global embedding configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-embedding-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]
        assert create_response.json()["user_uuid"] is None  # Global config

        # Update as superuser - should succeed
        response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-embedding-1",
                "model": "text-embedding-3-large",
            },
        )
        assert response.status_code == 200
        assert response.json()["model"] == "text-embedding-3-large"

    def test_superuser_can_delete_global_embedding_config(
        self, client: TestClient, admin_token: str
    ):
        """Test that superuser can delete global embedding configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-embedding-2",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Delete as superuser - should succeed
        response = client.delete(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

    def test_regular_user_cannot_update_global_embedding_config(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that regular user cannot update global embedding configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-embedding-3",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Try to update as regular user - should fail with 404

        response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "global-embedding-3",
                "model": "text-embedding-3-large",
            },
        )
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_regular_user_cannot_delete_global_embedding_config(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that regular user cannot delete global embedding configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-embedding-4",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Try to delete as regular user - should fail with 404

        response = client.delete(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_superuser_cannot_update_other_user_config(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that superuser cannot update another user's config.

        Note: Superusers get 404 because they can't see other users' configs
        (GET queries filter by user_uuid). This is the expected behavior.
        """
        # Create user-specific config as regular user
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "user-embedding-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]
        assert create_response.json()["user_uuid"] is not None  # User-specific config

        # Try to update as superuser - gets 404 because can't see other users' configs
        response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "user-embedding-1",
                "model": "text-embedding-3-large",
            },
        )
        assert response.status_code == 404

    def test_superuser_cannot_delete_other_user_config(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that superuser cannot delete another user's config.

        Note: Superusers get 404 because they can't see other users' configs
        (GET queries filter by user_uuid). This is the expected behavior.
        """
        # Create user-specific config as regular user
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "user-embedding-2",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Try to delete as superuser - gets 404 because can't see other users' configs
        response = client.delete(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    def test_superuser_can_update_global_llm_config(self, client: TestClient, admin_token: str):
        """Test that superuser can update global LLM configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-llm-1",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Update as superuser - should succeed
        response = client.patch(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-llm-1",
                "model": "gpt-4-turbo",
            },
        )
        assert response.status_code == 200
        assert response.json()["model"] == "gpt-4-turbo"

    def test_superuser_can_delete_global_llm_config(self, client: TestClient, admin_token: str):
        """Test that superuser can delete global LLM configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-llm-2",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Delete as superuser - should succeed
        response = client.delete(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

    def test_regular_user_cannot_update_global_llm_config(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that regular user cannot update global LLM configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-llm-3",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Try to update as regular user - should fail with 404

        response = client.patch(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "global-llm-3",
                "model": "gpt-4-turbo",
            },
        )
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_regular_user_cannot_delete_global_llm_config(
        self, client: TestClient, admin_token: str, auth_token: str
    ):
        """Test that regular user cannot delete global LLM configs."""
        # Create global config as superuser
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "id": "global-llm-4",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Try to delete as regular user - should fail with 404

        response = client.delete(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


# ============================================================================
# Regression Tests for Models Backward Compatibility
# ============================================================================


class TestConfigsBackwardCompatibilityEmbedding:
    """Backward compatibility tests for embedding config API responses."""

    def test_embedding_config_response_has_all_fields(self, client: TestClient, auth_token: str):
        """Test that embedding config response includes all expected fields."""
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-bc-1",
                "description": "Test embedding",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "base_url": "https://api.openai.com",
                "dimension": 1536,
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        # Verify all fields are present
        assert "uuid" in data
        assert "id" in data
        assert "description" in data
        assert "provider" in data
        assert "model" in data
        assert "api_key" not in data
        assert "base_url" in data
        assert "dimension" in data
        assert "user_uuid" in data

    def test_embedding_config_response_field_types(self, client: TestClient, auth_token: str):
        """Test that embedding config response has correct field types."""
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-bc-2",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "dimension": 1536,
            },
        )
        data = create_response.json()

        assert isinstance(data["uuid"], str)
        assert isinstance(data["id"], str)
        assert isinstance(data["provider"], str)
        assert isinstance(data["model"], str)
        assert "api_key" not in data
        assert isinstance(data["dimension"], int)
        assert data["user_uuid"] is None or isinstance(data["user_uuid"], str)

    def test_embedding_config_response_preserves_null_values(
        self, client: TestClient, auth_token: str
    ):
        """Test that embedding config response preserves null/None values."""
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-bc-3",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        data = create_response.json()

        # These should be null in the response
        assert data["description"] is None
        assert data["base_url"] is None


class TestConfigsBackwardCompatibilityLLM:
    """Backward compatibility tests for LLM config API responses."""

    def test_llm_config_response_has_all_fields(self, client: TestClient, auth_token: str):
        """Test that LLM config response includes all expected fields."""
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-bc-1",
                "description": "Test LLM",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "base_url": "https://api.openai.com",
                "temperature": 0.7,
                "max_tokens": 2048,
                "enable_thinking": True,
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        # Verify all fields are present
        assert "uuid" in data
        assert "id" in data
        assert "description" in data
        assert "provider" in data
        assert "model" in data
        assert "api_key" not in data
        assert "base_url" in data
        assert "temperature" in data
        assert "max_tokens" in data
        assert "enable_thinking" in data
        assert "user_uuid" in data

    def test_llm_config_response_field_types(self, client: TestClient, auth_token: str):
        """Test that LLM config response has correct field types."""
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-bc-2",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "temperature": 0.5,
                "max_tokens": 4096,
                "enable_thinking": True,
            },
        )
        data = create_response.json()

        assert isinstance(data["uuid"], str)
        assert isinstance(data["id"], str)
        assert isinstance(data["provider"], str)
        assert isinstance(data["model"], str)
        assert "api_key" not in data
        assert isinstance(data["temperature"], float)
        assert isinstance(data["max_tokens"], int)
        assert isinstance(data["enable_thinking"], bool)


class TestConfigsBackwardCompatibilityAgent:
    """Backward compatibility tests for agent config API responses."""

    def test_agent_config_response_has_all_fields(self, client: TestClient, auth_token: str):
        """Test that agent config response includes all expected fields."""
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-bc-1",
                "description": "Test agent",
                "model_id": "llm-1",
                "tool_ids": ["tool1", "tool2"],
                "system_prompt": "You are helpful",
                "response_format": {"type": "object", "properties": {"answer": {"type": "string"}}},
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        # Verify all fields are present
        assert "uuid" in data
        assert "id" in data
        assert "description" in data
        assert "model_id" in data
        assert "tool_ids" in data
        assert "system_prompt" in data
        assert "response_format" in data
        assert "user_uuid" in data

    def test_agent_config_response_json_field_preservation(
        self, client: TestClient, auth_token: str
    ):
        """Test that agent config response preserves JSON field data."""
        response_format = {"type": "object", "properties": {"answer": {"type": "string"}}}
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-bc-2",
                "model_id": "llm-1",
                "tool_ids": ["tool1", "tool2"],
                "response_format": response_format,
            },
        )
        data = create_response.json()

        assert data["tool_ids"] == ["tool1", "tool2"]
        assert data["response_format"] == response_format


class TestConfigsBackwardCompatibilityTool:
    """Backward compatibility tests for tool config API responses."""

    def test_tool_config_response_has_all_fields(self, client: TestClient, auth_token: str):
        """Test that tool config response includes all expected fields."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-bc-1",
                "description": "Test tool",
                "transport": "stdio",
                "command": "python",
                "args": ["script.py"],
                "env": {"VAR": "value"},
                "url": "http://localhost:8000",
                "is_active": True,
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        # Verify all fields are present
        assert "uuid" in data
        assert "id" in data
        assert "description" in data
        assert "transport" in data
        assert "command" in data
        assert "args" in data
        assert "env" in data
        assert "url" in data
        assert "is_active" in data
        assert "user_uuid" in data

    def test_tool_config_response_json_field_preservation(
        self, client: TestClient, auth_token: str
    ):
        """Test that tool config response preserves JSON field data."""
        args = ["arg1", "arg2", "--verbose"]
        env = {"PATH": "/usr/bin", "DEBUG": "true"}

        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-bc-2",
                "description": "Test tool with JSON fields",
                "transport": "stdio",
                "command": "bash",
                "args": args,
                "env": env,
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        # Tool response includes args and env
        if "args" in data:
            assert data["args"] == args
        if "env" in data:
            assert data["env"] == env

    def test_tool_config_response_preserves_null_json_fields(
        self, client: TestClient, auth_token: str
    ):
        """Test that tool config response preserves null JSON fields."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-bc-3",
                "description": "Minimal tool",
                "transport": "stdio",
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        # These should be null in the response if present
        if "args" in data:
            assert data["args"] is None
        if "env" in data:
            assert data["env"] is None

    def test_tool_config_response_includes_functions_field(
        self, client: TestClient, auth_token: str
    ):
        """Test that functions key is always present in tool config responses (null when not set)."""
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-bc-fn-null",
                "description": "Minimal tool",
                "transport": "stdio",
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()

        assert "functions" in data
        assert data["functions"] is None


class TestConfigsRegressionIntegrationEnd2End:
    """End-to-end integration regression tests for config operations."""

    def test_full_embedding_workflow(self, client: TestClient, auth_token: str):
        """Test complete embedding config workflow: create, retrieve, update, delete."""
        # Create
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-e2e-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "dimension": 1536,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]
        assert create_response.json()["dimension"] == 1536

        # Retrieve
        get_response = client.get(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.status_code == 200
        assert get_response.json()["id"] == "embedding-e2e-1"

        # Update
        update_response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "embedding-e2e-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
                "dimension": 3072,
            },
        )
        assert update_response.status_code == 200
        assert update_response.json()["dimension"] == 3072

        # Delete
        delete_response = client.delete(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert delete_response.status_code == 204

        # Verify deleted
        get_response = client.get(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.status_code == 404

    def test_full_llm_workflow(self, client: TestClient, auth_token: str):
        """Test complete LLM config workflow: create, retrieve, update, delete."""
        # Create
        create_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-e2e-1",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "temperature": 0.5,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Retrieve
        get_response = client.get(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.status_code == 200
        assert get_response.json()["temperature"] == 0.5

        # Update
        update_response = client.patch(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "llm-e2e-1",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
                "temperature": 0.8,
            },
        )
        assert update_response.status_code == 200
        assert update_response.json()["temperature"] == 0.8

        # Delete
        delete_response = client.delete(
            f"/configs/models/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert delete_response.status_code == 204

    def test_full_agent_workflow(self, client: TestClient, auth_token: str):
        """Test complete agent config workflow: create, retrieve, update, delete."""
        # Create
        create_response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-e2e-1",
                "model_id": "llm-1",
                "system_prompt": "Old prompt",
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Retrieve
        get_response = client.get(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.status_code == 200
        assert get_response.json()["system_prompt"] == "Old prompt"

        # Update
        update_response = client.patch(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "agent-e2e-1",
                "model_id": "llm-1",
                "system_prompt": "New prompt",
            },
        )
        assert update_response.status_code == 200
        assert update_response.json()["system_prompt"] == "New prompt"

        # Delete
        delete_response = client.delete(
            f"/configs/agents/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert delete_response.status_code == 204

    def test_full_tool_workflow(self, client: TestClient, auth_token: str):
        """Test complete tool config workflow: create, retrieve, update, delete."""
        # Create
        create_response = client.post(
            "/configs/tools/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-e2e-1",
                "description": "Test tool",
                "transport": "stdio",
                "command": "python",
                "is_active": True,
            },
        )
        assert create_response.status_code == 201
        config_uuid = create_response.json()["uuid"]

        # Retrieve
        get_response = client.get(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.status_code == 200
        assert get_response.json()["is_active"] is True

        # Update
        update_response = client.patch(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "tool-e2e-1",
                "description": "Updated tool",
                "transport": "sse",
                "command": "node",
                "is_active": False,
            },
        )
        assert update_response.status_code == 200
        assert update_response.json()["is_active"] is False

        # Delete
        delete_response = client.delete(
            f"/configs/tools/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert delete_response.status_code == 204

    def test_user_isolation_maintained_across_configs(
        self, client: TestClient, auth_token: str, other_user_token: str
    ):
        """Test that user isolation is maintained across all config types."""
        # Create multiple configs as auth_token user
        emb_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "isolation-emb",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        llm_response = client.post(
            "/configs/models/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "isolation-llm",
                "provider": "openai",
                "model": "gpt-4",
                "api_key": "test-key",
            },
        )

        # Verify other_user cannot see them
        emb_uuid = emb_response.json()["uuid"]
        llm_uuid = llm_response.json()["uuid"]

        emb_get = client.get(
            f"/configs/embeddings/{emb_uuid}",
            headers={"Authorization": f"Bearer {other_user_token}"},
        )
        assert emb_get.status_code == 404

        llm_get = client.get(
            f"/configs/models/{llm_uuid}",
            headers={"Authorization": f"Bearer {other_user_token}"},
        )
        assert llm_get.status_code == 404


class TestAuditFieldsAPI:
    """Tests for updated_at and updated_user_uuid in API responses."""

    def test_create_embedding_response_has_audit_fields(self, client: TestClient, auth_token: str):
        """Test that creating an embedding config returns updated_at and updated_user_uuid."""
        response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-api-emb-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert "updated_at" in data
        assert data["updated_at"] is not None
        assert "updated_user_uuid" in data
        assert data["updated_user_uuid"] is not None

    def test_patch_embedding_updates_audit_fields(self, client: TestClient, auth_token: str):
        """Test that patching an embedding config updates updated_at and updated_user_uuid."""
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-api-emb-2",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]
        original_updated_at = create_response.json()["updated_at"]

        import time

        time.sleep(0.05)

        patch_response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"model": "text-embedding-3-large"},
        )
        assert patch_response.status_code == 200
        data = patch_response.json()
        assert data["updated_at"] is not None
        assert data["updated_user_uuid"] is not None
        # updated_at should be refreshed
        assert data["updated_at"] >= original_updated_at

    def test_create_agent_response_has_audit_fields(self, client: TestClient, auth_token: str):
        """Test that creating an agent config returns updated_at and updated_user_uuid."""
        response = client.post(
            "/configs/agents/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-api-agent-1",
                "model_id": "gpt-4o",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert "updated_at" in data
        assert data["updated_at"] is not None
        assert "updated_user_uuid" in data
        assert data["updated_user_uuid"] is not None

    def test_get_embedding_includes_audit_fields(self, client: TestClient, auth_token: str):
        """Test that GET endpoint returns updated_at and updated_user_uuid."""
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-api-emb-get",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        get_response = client.get(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert get_response.status_code == 200
        data = get_response.json()
        assert "updated_at" in data
        assert "updated_user_uuid" in data

    def test_updated_user_uuid_matches_authenticated_user(
        self, client: TestClient, auth_token: str, admin_token: str
    ):
        """Test that updated_user_uuid matches the UUID of the user who made the request."""
        # Get the test user's UUID via admin endpoint
        users_response = client.get(
            "/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        users = users_response.json()["results"]
        test_user = next(u for u in users if u["username"] == "testuser")
        test_user_uuid = test_user["uuid"]

        # Create a config as testuser
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-uuid-check-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        assert create_response.status_code == 201
        data = create_response.json()
        assert data["updated_user_uuid"] == test_user_uuid

    def test_updated_user_uuid_updated_on_patch(
        self, client: TestClient, auth_token: str, admin_token: str
    ):
        """Test updated_user_uuid matches patcher's UUID after PATCH."""
        # Get test user UUID
        users_response = client.get(
            "/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        users = users_response.json()["results"]
        test_user = next(u for u in users if u["username"] == "testuser")
        test_user_uuid = test_user["uuid"]

        # Create config
        create_response = client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-uuid-check-2",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )
        config_uuid = create_response.json()["uuid"]

        # Patch it
        patch_response = client.patch(
            f"/configs/embeddings/{config_uuid}",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={"model": "text-embedding-3-large"},
        )
        assert patch_response.status_code == 200
        assert patch_response.json()["updated_user_uuid"] == test_user_uuid

    def test_list_configs_include_audit_fields(self, client: TestClient, auth_token: str):
        """Test that list endpoint includes updated_at and updated_user_uuid for each item."""
        client.post(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
            json={
                "id": "audit-list-1",
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "test-key",
            },
        )

        list_response = client.get(
            "/configs/embeddings/",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert list_response.status_code == 200
        results = list_response.json()["results"]
        assert len(results) > 0
        for item in results:
            assert "updated_at" in item
            assert "updated_user_uuid" in item
