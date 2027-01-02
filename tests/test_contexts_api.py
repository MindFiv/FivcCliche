"""HTTP tests for UserContext configs and agent context_ids."""

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_api_client


@pytest.fixture
def client():
    yield from make_api_client(["users", "agent_configs"])


@pytest.fixture
def auth_token(client: TestClient):
    admin_token = client.post(
        "/users/login",
        json={"username": "admin", "password": "admin123"},
    ).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    client.post(
        "/users/",
        json={
            "username": "testuser",
            "email": "test@example.com",
            "password": "password123",
        },
        headers=admin_headers,
    )
    response = client.post(
        "/users/login",
        json={"username": "testuser", "password": "password123"},
    )
    return response.json()["access_token"]


@pytest.fixture
def admin_token(client: TestClient):
    response = client.post(
        "/users/login",
        json={"username": "admin", "password": "admin123"},
    )
    return response.json()["access_token"]


@pytest.fixture
def other_user_token(client: TestClient):
    admin_token = client.post(
        "/users/login",
        json={"username": "admin", "password": "admin123"},
    ).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    client.post(
        "/users/",
        json={
            "username": "otheruser",
            "email": "other@example.com",
            "password": "password123",
        },
        headers=admin_headers,
    )
    response = client.post(
        "/users/login",
        json={"username": "otheruser", "password": "password123"},
    )
    return response.json()["access_token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestUserContextAPI:
    def test_create_text_context(self, client: TestClient, auth_token: str):
        response = client.post(
            "/configs/contexts/",
            headers=_auth(auth_token),
            json={"id": "avatar_temperament", "text": "安静陪伴"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "avatar_temperament"
        assert data["text"] == "安静陪伴"
        assert data["functions"] is None
        assert data["user_uuid"] is not None

    def test_create_functions_context(self, client: TestClient, admin_token: str):
        response = client.post(
            "/configs/contexts/",
            headers=_auth(admin_token),
            json={
                "id": "avatar-runtime",
                "functions": ["tests.user_context_callables.StampContext"],
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["functions"] == ["tests.user_context_callables.StampContext"]
        assert data["text"] is None

    def test_regular_user_cannot_set_functions(self, client: TestClient, auth_token: str):
        headers = _auth(auth_token)
        functions = ["tests.user_context_callables.StampContext"]
        response = client.post(
            "/configs/contexts/", headers=headers, json={"id": "fn", "functions": functions}
        )
        assert response.status_code == 403
        created = client.post(
            "/configs/contexts/", headers=headers, json={"id": "mood", "text": "calm"}
        )
        response = client.patch(
            f"/configs/contexts/{created.json()['uuid']}/",
            headers=headers,
            json={"text": None, "functions": functions},
        )
        assert response.status_code == 403

    def test_create_rejects_functions_and_text(self, client: TestClient, admin_token: str):
        response = client.post(
            "/configs/contexts/",
            headers=_auth(admin_token),
            json={
                "id": "avatar_temperament",
                "text": "安静陪伴",
                "functions": ["tests.user_context_callables.StampContext"],
            },
        )
        assert response.status_code == 422

    def test_create_rejects_empty_payload(self, client: TestClient, auth_token: str):
        response = client.post(
            "/configs/contexts/",
            headers=_auth(auth_token),
            json={"id": "avatar_temperament"},
        )
        assert response.status_code == 422

    @pytest.mark.parametrize("context_id", ["Avatar-Name", "avatar\n", "user_uuid", "chat_uuid"])
    def test_create_text_rejects_invalid_id(
        self, client: TestClient, auth_token: str, context_id: str
    ):
        response = client.post(
            "/configs/contexts/",
            headers=_auth(auth_token),
            json={"id": context_id, "text": "月兔"},
        )
        assert response.status_code == 422

    def test_create_duplicate_id_conflict(self, client: TestClient, auth_token: str):
        payload = {"id": "avatar_name", "text": "月兔"}
        first = client.post("/configs/contexts/", headers=_auth(auth_token), json=payload)
        assert first.status_code == 201
        second = client.post("/configs/contexts/", headers=_auth(auth_token), json=payload)
        assert second.status_code == 409

    def test_list_is_global(self, client: TestClient, auth_token: str, admin_token: str):
        client.post(
            "/configs/contexts/",
            headers=_auth(auth_token),
            json={"id": "owned_text", "text": "mine"},
        )
        client.post(
            "/configs/contexts/",
            headers=_auth(admin_token),
            json={"id": "global_text", "text": "shared"},
        )
        global_list = client.get(
            "/configs/contexts/",
            headers=_auth(auth_token),
            params={"is_global": True},
        )
        owned_list = client.get(
            "/configs/contexts/",
            headers=_auth(auth_token),
            params={"is_global": False},
        )
        assert global_list.status_code == 200
        assert owned_list.status_code == 200
        assert [row["id"] for row in global_list.json()["results"]] == ["global_text"]
        assert [row["id"] for row in owned_list.json()["results"]] == ["owned_text"]

    def test_other_user_cannot_update(
        self, client: TestClient, auth_token: str, other_user_token: str
    ):
        created = client.post(
            "/configs/contexts/",
            headers=_auth(auth_token),
            json={"id": "owned_text", "text": "mine"},
        )
        config_uuid = created.json()["uuid"]
        response = client.patch(
            f"/configs/contexts/{config_uuid}/",
            headers=_auth(other_user_token),
            json={"text": "hacked"},
        )
        assert response.status_code == 404

    def test_update_validates_merged_payload_and_keeps_id(
        self, client: TestClient, admin_token: str
    ):
        headers = _auth(admin_token)
        created = client.post(
            "/configs/contexts/", headers=headers, json={"id": "mood", "text": "calm"}
        )
        url = f"/configs/contexts/{created.json()['uuid']}/"
        functions = ["tests.user_context_callables.StampContext"]

        assert client.patch(url, headers=headers, json={"functions": functions}).status_code == 422
        updated = client.patch(
            url, headers=headers, json={"id": "renamed", "text": None, "functions": functions}
        )
        assert updated.status_code == 200
        assert updated.json()["id"] == "mood"
        assert updated.json()["functions"] == functions
        assert updated.json()["text"] is None

        assert client.delete(url, headers=headers).status_code == 204
        assert client.get(url, headers=headers).status_code == 404

    def test_agent_round_trips_context_ids(self, client: TestClient, auth_token: str):
        created = client.post(
            "/configs/agents/",
            headers=_auth(auth_token),
            json={
                "id": "agent-with-contexts",
                "model_id": "model123",
                "context_ids": ["avatar_temperament"],
            },
        )
        assert created.status_code == 201
        assert created.json()["context_ids"] == ["avatar_temperament"]
        config_uuid = created.json()["uuid"]
        patched = client.patch(
            f"/configs/agents/{config_uuid}/",
            headers=_auth(auth_token),
            json={"context_ids": ["avatar_name", "avatar_temperament"]},
        )
        assert patched.status_code == 200
        assert patched.json()["context_ids"] == ["avatar_name", "avatar_temperament"]

    def test_frozen_agent_rejects_context_ids(self, client: TestClient, auth_token: str):
        created = client.post(
            "/configs/agents/",
            headers=_auth(auth_token),
            json={
                "id": "agent-frozen-contexts",
                "model_id": "model123",
                "is_frozen": True,
            },
        )
        config_uuid = created.json()["uuid"]
        response = client.patch(
            f"/configs/agents/{config_uuid}/",
            headers=_auth(auth_token),
            json={"context_ids": ["avatar_temperament"]},
        )
        assert response.status_code == 403
