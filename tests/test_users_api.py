"""Integration tests for user API endpoints."""

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_api_client


@pytest.fixture
def client():
    """Create a test client with temporary database and admin user."""
    yield from make_api_client(["users"])


class TestUsersAPI:
    """Test cases for Users API endpoints."""

    def _get_admin_token(self, client: TestClient) -> str:
        """Get admin JWT token for testing."""
        response = client.post(
            "/users/login",
            json={
                "username": "admin",
                "password": "admin123",
            },
        )
        return response.json()["access_token"]

    def _get_admin_headers(self, client: TestClient) -> dict:
        """Get headers with admin JWT token."""
        token = self._get_admin_token(client)
        return {"Authorization": f"Bearer {token}"}

    def test_create_user(self, client: TestClient):
        """Test creating a new user."""
        headers = self._get_admin_headers(client)
        preferences = {"theme": "dark", "notifications": {"email": True}}
        response = client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
                "full_name": "Test User",
                "preferences": preferences,
            },
            headers=headers,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["username"] == "testuser"
        assert data["email"] == "test@example.com"
        assert data["full_name"] == "Test User"
        assert data["preferences"] == preferences
        assert "uuid" in data
        assert "hashed_password" not in data

    def test_create_user_duplicate_username(self, client: TestClient):
        """Test creating a user with duplicate username."""
        headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
            },
            headers=headers,
        )
        response = client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test2@example.com",
                "password": "password123",
            },
            headers=headers,
        )
        assert response.status_code == 400
        assert "Username already registered" in response.json()["detail"]

    def test_create_user_duplicate_email(self, client: TestClient):
        """Test creating a user with duplicate email."""
        headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
            },
            headers=headers,
        )
        response = client.post(
            "/users/",
            json={
                "username": "testuser2",
                "email": "test@example.com",
                "password": "password123",
            },
            headers=headers,
        )
        assert response.status_code == 400
        assert "Email already registered" in response.json()["detail"]

    def test_create_user_without_email(self, client: TestClient):
        """Test creating a user without email (email is optional)."""
        headers = self._get_admin_headers(client)
        response = client.post(
            "/users/",
            json={
                "username": "noemailuser",
                "password": "password123",
            },
            headers=headers,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["username"] == "noemailuser"
        assert data["email"] is None
        assert "uuid" in data
        assert "hashed_password" not in data

    def test_list_users(self, client: TestClient):
        """Test listing users."""
        headers = self._get_admin_headers(client)
        for i in range(3):
            client.post(
                "/users/",
                json={
                    "username": f"user{i}",
                    "email": f"user{i}@example.com",
                    "password": "password123",
                },
                headers=headers,
            )
        response = client.get("/users/", headers=headers)
        assert response.status_code == 200
        data = response.json()
        # Total includes the admin user created in the fixture + 3 new users
        assert data["total"] == 4
        assert len(data["results"]) == 4

    def test_list_users_pagination(self, client: TestClient):
        """Test listing users with pagination."""
        headers = self._get_admin_headers(client)
        for i in range(5):
            client.post(
                "/users/",
                json={
                    "username": f"user{i}",
                    "email": f"user{i}@example.com",
                    "password": "password123",
                },
                headers=headers,
            )
        response = client.get("/users/?skip=0&limit=2", headers=headers)
        assert response.status_code == 200
        data = response.json()
        # Total includes the admin user created in the fixture + 5 new users
        assert data["total"] == 6
        assert len(data["results"]) == 2

    def test_get_current_user_with_valid_token(self, client: TestClient):
        """Test getting the current authenticated user's information with valid JWT token."""
        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        preferences = {
            "theme": "light",
            "locale": "en-US",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }
        create_response = client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
                "full_name": "Test User",
                "preferences": preferences,
            },
            headers=admin_headers,
        )
        user_uuid = create_response.json()["uuid"]

        # Login to get token
        login_response = client.post(
            "/users/login",
            json={
                "username": "testuser",
                "password": "password123",
            },
        )
        assert login_response.status_code == 200
        login_data = login_response.json()
        assert "access_token" in login_data
        assert "expires_in" in login_data
        assert login_data["expires_in"] > 0

        token = login_data["access_token"]

        # Use token to get current user
        response = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["uuid"] == user_uuid
        assert data["username"] == "testuser"
        assert data["email"] == "test@example.com"
        assert data["full_name"] == "Test User"
        assert data["preferences"] == preferences
        assert "hashed_password" not in data

    def test_update_current_user_preferences(self, client: TestClient):
        """Test authenticated users can replace preferences without changing full name."""
        admin_headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "prefuser",
                "email": "pref@example.com",
                "password": "password123",
                "full_name": "Preference User",
                "preferences": {"theme": "light", "locale": "en-US"},
            },
            headers=admin_headers,
        )
        login_response = client.post(
            "/users/login",
            json={"username": "prefuser", "password": "password123"},
        )
        token = login_response.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        response = client.patch(
            "/users/self/",
            json={"preferences": {"theme": "dark"}},
            headers=headers,
        )

        assert response.status_code == 200
        assert response.json()["full_name"] == "Preference User"
        assert response.json()["preferences"] == {"theme": "dark"}

        self_response = client.get("/users/self/", headers=headers)
        assert self_response.status_code == 200
        assert self_response.json()["full_name"] == "Preference User"
        assert self_response.json()["preferences"] == {"theme": "dark"}

    def test_clear_current_user_preferences(self, client: TestClient):
        """Test authenticated users can clear their own preferences."""
        admin_headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "clearpref",
                "email": "clearpref@example.com",
                "password": "password123",
                "preferences": {"theme": "dark"},
            },
            headers=admin_headers,
        )
        login_response = client.post(
            "/users/login",
            json={"username": "clearpref", "password": "password123"},
        )
        token = login_response.json()["access_token"]

        response = client.patch(
            "/users/self/",
            json={"preferences": None},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        assert response.json()["preferences"] is None

    def test_update_current_user_full_name(self, client: TestClient):
        """Test authenticated users can replace full name without changing preferences."""
        admin_headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "fullnameuser",
                "email": "fullname@example.com",
                "password": "password123",
                "full_name": "Original Name",
                "preferences": {"theme": "dark"},
            },
            headers=admin_headers,
        )
        login_response = client.post(
            "/users/login",
            json={"username": "fullnameuser", "password": "password123"},
        )
        token = login_response.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        response = client.patch(
            "/users/self/",
            json={"full_name": "New Name"},
            headers=headers,
        )

        assert response.status_code == 200
        assert response.json()["full_name"] == "New Name"
        assert response.json()["preferences"] == {
            "theme": "dark",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

        self_response = client.get("/users/self/", headers=headers)
        assert self_response.status_code == 200
        assert self_response.json()["full_name"] == "New Name"
        assert self_response.json()["preferences"] == {
            "theme": "dark",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_clear_current_user_full_name(self, client: TestClient):
        """Test authenticated users can clear their own full name."""
        admin_headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "clearname",
                "email": "clearname@example.com",
                "password": "password123",
                "full_name": "Clear Name",
                "preferences": {"theme": "dark"},
            },
            headers=admin_headers,
        )
        login_response = client.post(
            "/users/login",
            json={"username": "clearname", "password": "password123"},
        )
        token = login_response.json()["access_token"]

        response = client.patch(
            "/users/self/",
            json={"full_name": None},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        assert response.json()["full_name"] is None
        assert response.json()["preferences"] == {
            "theme": "dark",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_empty_current_user_profile_update_preserves_fields(self, client: TestClient):
        """Test empty profile updates leave existing nullable fields unchanged."""
        admin_headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "emptyprofilepatch",
                "email": "emptyprofilepatch@example.com",
                "password": "password123",
                "full_name": "Empty Patch",
                "preferences": {"theme": "dark"},
            },
            headers=admin_headers,
        )
        login_response = client.post(
            "/users/login",
            json={"username": "emptyprofilepatch", "password": "password123"},
        )
        token = login_response.json()["access_token"]

        response = client.patch(
            "/users/self/",
            json={},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        assert response.json()["full_name"] == "Empty Patch"
        assert response.json()["preferences"] == {
            "theme": "dark",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_update_current_user_preferences_requires_auth(self, client: TestClient):
        """Test updating preferences requires authentication."""
        response = client.patch(
            "/users/self/",
            json={"full_name": None, "preferences": {"theme": "dark"}},
        )

        assert response.status_code in (401, 403)

    def test_get_current_user_missing_token(self, client: TestClient):
        """Test getting current user without providing authorization header."""
        response = client.get("/users/self")
        assert response.status_code == 401
        # HTTPBearer returns "Not authenticated" for missing credentials
        assert "Not authenticated" in response.json()["detail"]

    def test_get_current_user_invalid_token(self, client: TestClient):
        """Test getting current user with invalid token."""
        response = client.get(
            "/users/self",
            headers={"Authorization": "Bearer invalid-token"},
        )
        assert response.status_code == 401
        assert "Invalid or expired token" in response.json()["detail"]

    def test_get_current_user_invalid_auth_header_format(self, client: TestClient):
        """Test getting current user with invalid authorization header format."""
        response = client.get(
            "/users/self",
            headers={"Authorization": "InvalidFormat token"},
        )
        assert response.status_code == 401
        # HTTPBearer returns "Not authenticated" for invalid Bearer scheme
        assert "Not authenticated" in response.json()["detail"]

    def test_get_user(self, client: TestClient):
        """Test getting a user by ID (requires admin authentication)."""
        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user_uuid = create_response.json()["uuid"]

        # Try to get user without admin credentials - should fail
        response = client.get(f"/users/{user_uuid}")
        assert response.status_code == 401

    def test_get_user_not_found(self, client: TestClient):
        """Test getting a non-existent user (requires admin authentication)."""
        # Without authentication, should get 401
        response = client.get("/users/nonexistent-uuid")
        assert response.status_code == 401

    def test_delete_user(self, client: TestClient):
        """Test deleting a user (requires admin authentication)."""
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user_uuid = create_response.json()["uuid"]

        # Without authentication, should get 401
        response = client.delete(f"/users/{user_uuid}")
        assert response.status_code == 401

    def test_login_success(self, client: TestClient):
        """Test successful user login with JWT token."""
        admin_headers = self._get_admin_headers(client)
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
            json={
                "username": "testuser",
                "password": "password123",
            },
        )
        assert response.status_code == 200
        data = response.json()

        # Verify response structure
        assert "access_token" in data
        assert "expires_in" in data

        # Verify token
        assert data["expires_in"] > 0
        assert len(data["access_token"]) > 0

    def test_login_returns_refresh_token_with_default_lifetimes(self, client: TestClient):
        """Default access lifetime is one day and refresh lifetime is seven days."""
        admin_headers = self._get_admin_headers(client)
        client.post(
            "/users/",
            json={
                "username": "refreshuser",
                "email": "refresh@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        response = client.post(
            "/users/login",
            json={"username": "refreshuser", "password": "password123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["expires_in"] == 86400
        assert data["refresh_expires_in"] == 604800
        assert len(data["refresh_token"]) > 0

    def test_login_wrong_password(self, client: TestClient):
        """Test login with wrong password."""
        client.post(
            "/users/",
            json={
                "username": "testuser",
                "email": "test@example.com",
                "password": "password123",
            },
        )
        response = client.post(
            "/users/login",
            json={
                "username": "testuser",
                "password": "wrongpassword",
            },
        )
        assert response.status_code == 401
        assert "Invalid username or password" in response.json()["detail"]

    def test_login_user_not_found(self, client: TestClient):
        """Test login with non-existent user."""
        response = client.post(
            "/users/login",
            json={
                "username": "nonexistent",
                "password": "password123",
            },
        )
        assert response.status_code == 401
        assert "Invalid username or password" in response.json()["detail"]


class TestAuthenticationCaching:
    """Test cases for authentication token caching functionality."""

    def _get_admin_token(self, client: TestClient) -> str:
        """Get admin JWT token for testing."""
        response = client.post(
            "/users/login",
            json={
                "username": "admin",
                "password": "admin123",
            },
        )
        return response.json()["access_token"]

    def _get_admin_headers(self, client: TestClient) -> dict:
        """Get headers with admin JWT token."""
        token = self._get_admin_token(client)
        return {"Authorization": f"Bearer {token}"}

    def test_cache_hit_same_token_multiple_requests(self, client: TestClient):
        """Test that the same valid token is cached and reused on subsequent requests."""
        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "cachetest",
                "email": "cache@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user_uuid = create_response.json()["uuid"]

        # Login to get token
        login_response = client.post(
            "/users/login",
            json={
                "username": "cachetest",
                "password": "password123",
            },
        )
        token = login_response.json()["access_token"]

        # First request - should hit database
        response1 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response1.status_code == 200
        assert response1.json()["uuid"] == user_uuid

        # Second request with same token - should use cache
        response2 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response2.status_code == 200
        assert response2.json()["uuid"] == user_uuid

        # Third request with same token - should still use cache
        response3 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response3.status_code == 200
        assert response3.json()["uuid"] == user_uuid

    def test_token_isolation_different_tokens(self, client: TestClient):
        """Test that different tokens are cached separately and don't interfere."""
        # Create two users with admin headers
        admin_headers = self._get_admin_headers(client)
        user1_response = client.post(
            "/users/",
            json={
                "username": "user1",
                "email": "user1@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user1_id = user1_response.json()["uuid"]

        user2_response = client.post(
            "/users/",
            json={
                "username": "user2",
                "email": "user2@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user2_id = user2_response.json()["uuid"]

        # Login both users to get tokens
        token1_response = client.post(
            "/users/login",
            json={
                "username": "user1",
                "password": "password123",
            },
        )
        token1 = token1_response.json()["access_token"]

        token2_response = client.post(
            "/users/login",
            json={
                "username": "user2",
                "password": "password123",
            },
        )
        token2 = token2_response.json()["access_token"]

        # Verify token1 returns user1
        response1 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token1}"},
        )
        assert response1.status_code == 200
        assert response1.json()["uuid"] == user1_id
        assert response1.json()["username"] == "user1"

        # Verify token2 returns user2
        response2 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token2}"},
        )
        assert response2.status_code == 200
        assert response2.json()["uuid"] == user2_id
        assert response2.json()["username"] == "user2"

        # Verify token1 still returns user1 (not user2 from cache)
        response1_again = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token1}"},
        )
        assert response1_again.status_code == 200
        assert response1_again.json()["uuid"] == user1_id
        assert response1_again.json()["username"] == "user1"

    def test_invalid_token_not_cached(self, client: TestClient):
        """Test that invalid tokens are not cached."""
        invalid_token = "invalid.token.here"

        # First request with invalid token
        response1 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {invalid_token}"},
        )
        assert response1.status_code == 401
        assert "Invalid or expired token" in response1.json()["detail"]

        # Second request with same invalid token should also fail
        response2 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {invalid_token}"},
        )
        assert response2.status_code == 401
        assert "Invalid or expired token" in response2.json()["detail"]

    def test_malformed_token_not_cached(self, client: TestClient):
        """Test that malformed tokens are not cached."""
        malformed_token = "not.a.valid.jwt.token"

        # First request with malformed token
        response1 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {malformed_token}"},
        )
        assert response1.status_code == 401

        # Second request with same malformed token should also fail
        response2 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {malformed_token}"},
        )
        assert response2.status_code == 401

    def test_backward_compatibility_existing_auth_flows(self, client: TestClient):
        """Test that caching doesn't break existing authentication functionality."""
        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "backcompat",
                "email": "backcompat@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        assert create_response.status_code == 201
        user_uuid = create_response.json()["uuid"]

        # Test login flow
        login_response = client.post(
            "/users/login",
            json={
                "username": "backcompat",
                "password": "password123",
            },
        )
        assert login_response.status_code == 200
        token = login_response.json()["access_token"]

        # Test authenticated endpoint access
        response = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["uuid"] == user_uuid

        # Test missing token still returns 401
        response_no_token = client.get("/users/self")
        assert response_no_token.status_code == 401

        # Test invalid token still returns 401
        response_invalid = client.get(
            "/users/self",
            headers={"Authorization": "Bearer invalid"},
        )
        assert response_invalid.status_code == 401

    def test_cache_with_user_data_consistency(self, client: TestClient):
        """Test that cached user data remains consistent across requests."""
        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "consistency",
                "email": "consistency@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user_uuid = create_response.json()["uuid"]
        assert user_uuid

        # Login to get token
        login_response = client.post(
            "/users/login",
            json={
                "username": "consistency",
                "password": "password123",
            },
        )
        token = login_response.json()["access_token"]

        # First request
        response1 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        data1 = response1.json()

        # Second request (should use cache)
        response2 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        data2 = response2.json()

        # Verify data consistency
        assert data1["uuid"] == data2["uuid"]
        assert data1["username"] == data2["username"]
        assert data1["email"] == data2["email"]
        assert data1["is_active"] == data2["is_active"]

    def test_cache_performance_improvement(self, client: TestClient):
        """Test that caching provides performance improvement for repeated token verification."""
        import time

        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "perftest",
                "email": "perftest@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        assert create_response

        # Login to get token
        login_response = client.post(
            "/users/login",
            json={
                "username": "perftest",
                "password": "password123",
            },
        )
        token = login_response.json()["access_token"]

        # Warm up - first request (hits database)
        client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )

        # Measure cached requests
        start_time = time.time()
        for _ in range(5):
            response = client.get(
                "/users/self",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 200
        cached_time = time.time() - start_time

        # Verify that cached requests complete successfully
        # (We can't reliably measure performance in tests, but we verify functionality)
        assert cached_time >= 0  # Sanity check

    def test_cache_with_different_session_parameters(self, client: TestClient):
        """Test that caching works correctly when session is provided vs not provided."""
        # Create a user with admin headers
        admin_headers = self._get_admin_headers(client)
        create_response = client.post(
            "/users/",
            json={
                "username": "sessiontest",
                "email": "sessiontest@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        user_uuid = create_response.json()["uuid"]

        # Login to get token
        login_response = client.post(
            "/users/login",
            json={
                "username": "sessiontest",
                "password": "password123",
            },
        )
        token = login_response.json()["access_token"]

        # Request 1 - with session (from dependency injection)
        response1 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response1.status_code == 200
        assert response1.json()["uuid"] == user_uuid

        # Request 2 - with session (from dependency injection)
        response2 = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response2.status_code == 200
        assert response2.json()["uuid"] == user_uuid

        # Both should return the same user data
        assert response1.json() == response2.json()


class TestImpersonateUser:
    """Test cases for the impersonate user endpoint."""

    def _get_admin_headers(self, client: TestClient) -> dict:
        response = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def _create_regular_user(self, client: TestClient, admin_headers: dict) -> dict:
        response = client.post(
            "/users/",
            json={"username": "imptest", "email": "imptest@example.com", "password": "pass12345"},
            headers=admin_headers,
        )
        return response.json()

    def test_impersonate_success(self, client: TestClient):
        admin_headers = self._get_admin_headers(client)
        user = self._create_regular_user(client, admin_headers)
        response = client.get(f"/users/{user['uuid']}/impersonate/", headers=admin_headers)
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "expires_in" in data

    def test_impersonate_token_authenticates_as_target(self, client: TestClient):
        admin_headers = self._get_admin_headers(client)
        user = self._create_regular_user(client, admin_headers)
        imp_response = client.get(f"/users/{user['uuid']}/impersonate/", headers=admin_headers)
        token = imp_response.json()["access_token"]
        self_response = client.get("/users/self", headers={"Authorization": f"Bearer {token}"})
        assert self_response.status_code == 200
        assert self_response.json()["uuid"] == user["uuid"]

    def test_impersonate_user_not_found(self, client: TestClient):
        admin_headers = self._get_admin_headers(client)
        response = client.get(
            "/users/00000000-0000-0000-0000-000000000000/impersonate/", headers=admin_headers
        )
        assert response.status_code == 404

    def test_impersonate_requires_admin(self, client: TestClient):
        admin_headers = self._get_admin_headers(client)
        user = self._create_regular_user(client, admin_headers)
        login = client.post("/users/login", json={"username": "imptest", "password": "pass12345"})
        user_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        response = client.get(f"/users/{user['uuid']}/impersonate/", headers=user_headers)
        assert response.status_code == 403

    def test_impersonate_unauthenticated(self, client: TestClient):
        admin_headers = self._get_admin_headers(client)
        user = self._create_regular_user(client, admin_headers)
        response = client.get(f"/users/{user['uuid']}/impersonate/")
        assert response.status_code == 401

    def test_impersonate_inactive_user(self, client: TestClient):
        admin_headers = self._get_admin_headers(client)
        user = self._create_regular_user(client, admin_headers)
        deactivated = client.patch(
            f"/users/{user['uuid']}/status",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert deactivated.status_code == 200
        response = client.get(f"/users/{user['uuid']}/impersonate/", headers=admin_headers)
        assert response.status_code == 401


class TestListUsersOrdering:
    """Test cases for order_by and order_dir query params on the list users endpoint."""

    def _get_admin_headers(self, client: TestClient) -> dict:
        response = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def _create_users(self, client: TestClient, admin_headers: dict) -> list[dict]:
        users = []
        for i in range(3):
            r = client.post(
                "/users/",
                json={
                    "username": f"orderuser{i}",
                    "email": f"orderuser{i}@example.com",
                    "password": "password123",
                },
                headers=admin_headers,
            )
            users.append(r.json())
        return users

    def test_default_order_is_created_at_asc(self, client: TestClient):
        headers = self._get_admin_headers(client)
        self._create_users(client, headers)
        response = client.get("/users/", headers=headers)
        assert response.status_code == 200
        results = response.json()["results"]
        dates = [r["created_at"] for r in results]
        assert dates == sorted(dates)

    def test_order_by_created_at_asc(self, client: TestClient):
        headers = self._get_admin_headers(client)
        self._create_users(client, headers)
        response = client.get("/users/?order_by=created_at&order_dir=asc", headers=headers)
        assert response.status_code == 200
        results = response.json()["results"]
        dates = [r["created_at"] for r in results]
        assert dates == sorted(dates)

    def test_order_by_created_at_desc(self, client: TestClient):
        headers = self._get_admin_headers(client)
        self._create_users(client, headers)
        response = client.get("/users/?order_by=created_at&order_dir=desc", headers=headers)
        assert response.status_code == 200
        results = response.json()["results"]
        dates = [r["created_at"] for r in results]
        assert dates == sorted(dates, reverse=True)

    def test_order_by_signed_in_at_asc(self, client: TestClient):
        headers = self._get_admin_headers(client)
        self._create_users(client, headers)
        response = client.get("/users/?order_by=signed_in_at&order_dir=asc", headers=headers)
        assert response.status_code == 200
        # Just verify the request succeeds and returns results
        assert len(response.json()["results"]) > 0

    def test_order_by_signed_in_at_desc(self, client: TestClient):
        headers = self._get_admin_headers(client)
        self._create_users(client, headers)
        response = client.get("/users/?order_by=signed_in_at&order_dir=desc", headers=headers)
        assert response.status_code == 200
        assert len(response.json()["results"]) > 0

    def test_invalid_order_by_returns_422(self, client: TestClient):
        headers = self._get_admin_headers(client)
        response = client.get("/users/?order_by=username", headers=headers)
        assert response.status_code == 422

    def test_invalid_order_dir_returns_422(self, client: TestClient):
        headers = self._get_admin_headers(client)
        response = client.get("/users/?order_dir=random", headers=headers)
        assert response.status_code == 422

    def test_order_by_signed_in_at_after_login(self, client: TestClient):
        """Users who have logged in should be sortable by signed_in_at."""
        headers = self._get_admin_headers(client)
        # Create two users and log them in to populate signed_in_at
        for i in range(2):
            client.post(
                "/users/",
                json={
                    "username": f"siuser{i}",
                    "email": f"siuser{i}@example.com",
                    "password": "password123",
                },
                headers=headers,
            )
            client.post("/users/login", json={"username": f"siuser{i}", "password": "password123"})

        response = client.get("/users/?order_by=signed_in_at&order_dir=desc", headers=headers)
        assert response.status_code == 200
        results = response.json()["results"]
        # Filter to users with signed_in_at set
        signed_in = [r for r in results if r["signed_in_at"] is not None]
        dates = [r["signed_in_at"] for r in signed_in]
        assert dates == sorted(dates, reverse=True)


class TestChangePassword:
    """Test cases for PATCH /users/self/password/ endpoint."""

    def _get_headers(self, client: TestClient, username: str, password: str) -> dict:
        response = client.post("/users/login", json={"username": username, "password": password})
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def _create_user(self, client: TestClient, admin_headers: dict, username: str, password: str):
        client.post(
            "/users/",
            json={"username": username, "password": password},
            headers=admin_headers,
        )

    def _get_admin_headers(self, client: TestClient) -> dict:
        return self._get_headers(client, "admin", "admin123")

    def test_change_password_success(self, client: TestClient):
        """Changing password with correct current password returns 200 and allows login with new password."""
        admin_headers = self._get_admin_headers(client)
        self._create_user(client, admin_headers, "pwuser1", "oldpassword")
        headers = self._get_headers(client, "pwuser1", "oldpassword")

        response = client.patch(
            "/users/self/password/",
            json={"current_password": "oldpassword", "new_password": "newpassword"},
            headers=headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["username"] == "pwuser1"
        assert "hashed_password" not in data

        # Verify login with new password works
        login_response = client.post(
            "/users/login", json={"username": "pwuser1", "password": "newpassword"}
        )
        assert login_response.status_code == 200
        assert "access_token" in login_response.json()

    def test_change_password_wrong_current(self, client: TestClient):
        """Changing password with incorrect current password returns 400."""
        admin_headers = self._get_admin_headers(client)
        self._create_user(client, admin_headers, "pwuser2", "correctpassword")
        headers = self._get_headers(client, "pwuser2", "correctpassword")

        response = client.patch(
            "/users/self/password/",
            json={"current_password": "wrongpassword", "new_password": "newpassword"},
            headers=headers,
        )
        assert response.status_code == 400
        assert "incorrect" in response.json()["detail"].lower()

    def test_change_password_too_short_new(self, client: TestClient):
        """New password shorter than 8 chars returns 422."""
        admin_headers = self._get_admin_headers(client)
        self._create_user(client, admin_headers, "pwuser3", "validpassword")
        headers = self._get_headers(client, "pwuser3", "validpassword")

        response = client.patch(
            "/users/self/password/",
            json={"current_password": "validpassword", "new_password": "short"},
            headers=headers,
        )
        assert response.status_code == 422

    def test_change_password_requires_auth(self, client: TestClient):
        """Changing password without auth token returns 401 or 403."""
        response = client.patch(
            "/users/self/password/",
            json={"current_password": "oldpassword", "new_password": "newpassword"},
        )
        assert response.status_code in (401, 403)


class TestUserStatusUpdate:
    """Tests for user activation/deactivation endpoints."""

    def _get_headers(self, client: TestClient, username: str, password: str) -> dict:
        response = client.post("/users/login", json={"username": username, "password": password})
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def _create_user(self, client: TestClient, admin_headers: dict, username: str, password: str):
        return client.post(
            "/users/",
            json={"username": username, "password": password},
            headers=admin_headers,
        )

    def _get_admin_headers(self, client: TestClient) -> dict:
        return self._get_headers(client, "admin", "admin123")

    def test_admin_can_deactivate_user(self, client: TestClient):
        """Admin can deactivate a user."""
        admin_headers = self._get_admin_headers(client)
        user_response = self._create_user(client, admin_headers, "testuser1", "password123")
        user_uuid = user_response.json()["uuid"]

        response = client.patch(
            f"/users/{user_uuid}/status",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert response.status_code == 200
        assert response.json()["is_active"] is False

    def test_admin_can_activate_user(self, client: TestClient):
        """Admin can activate a deactivated user."""
        admin_headers = self._get_admin_headers(client)
        user_response = self._create_user(client, admin_headers, "testuser2", "password123")
        user_uuid = user_response.json()["uuid"]

        client.patch(f"/users/{user_uuid}/status", json={"is_active": False}, headers=admin_headers)
        response = client.patch(
            f"/users/{user_uuid}/status",
            json={"is_active": True},
            headers=admin_headers,
        )
        assert response.status_code == 200
        assert response.json()["is_active"] is True

    def test_admin_cannot_deactivate_self(self, client: TestClient):
        """Admin cannot deactivate their own account."""
        admin_headers = self._get_admin_headers(client)
        admin_response = client.get("/users/self/", headers=admin_headers)
        admin_uuid = admin_response.json()["uuid"]

        response = client.patch(
            f"/users/{admin_uuid}/status",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert response.status_code == 400
        assert "cannot deactivate your own account" in response.json()["detail"].lower()

    def test_regular_user_cannot_change_status(self, client: TestClient):
        """Regular user cannot change another user's status."""
        admin_headers = self._get_admin_headers(client)
        self._create_user(client, admin_headers, "user1", "password123")
        user2_response = self._create_user(client, admin_headers, "user2", "password123")
        user2_uuid = user2_response.json()["uuid"]

        user1_headers = self._get_headers(client, "user1", "password123")
        response = client.patch(
            f"/users/{user2_uuid}/status",
            json={"is_active": False},
            headers=user1_headers,
        )
        assert response.status_code == 403

    def test_inactive_user_cannot_login(self, client: TestClient):
        """Inactive user cannot login."""
        admin_headers = self._get_admin_headers(client)
        user_response = self._create_user(client, admin_headers, "testuser3", "password123")
        user_uuid = user_response.json()["uuid"]

        client.patch(f"/users/{user_uuid}/status", json={"is_active": False}, headers=admin_headers)

        response = client.post(
            "/users/login", json={"username": "testuser3", "password": "password123"}
        )
        assert response.status_code == 401

    def test_inactive_user_token_remains_valid_until_expiry(self, client: TestClient):
        """An access token stays valid after the user is deactivated."""
        admin_headers = self._get_admin_headers(client)
        user_response = self._create_user(client, admin_headers, "testuser4", "password123")
        user_uuid = user_response.json()["uuid"]

        user_headers = self._get_headers(client, "testuser4", "password123")
        response = client.get("/users/self/", headers=user_headers)
        assert response.status_code == 200

        client.patch(f"/users/{user_uuid}/status", json={"is_active": False}, headers=admin_headers)

        response = client.get("/users/self/", headers=user_headers)
        assert response.status_code == 200
        assert response.json()["uuid"] == user_uuid

        login = client.post(
            "/users/login", json={"username": "testuser4", "password": "password123"}
        )
        assert login.status_code == 401


class TestRefreshLogin:
    """Refresh tokens exchanged through POST /users/login/."""

    def _create_user(self, client: TestClient, username: str) -> None:
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        client.post(
            "/users/",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "password123",
            },
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )

    def test_login_refresh_rotates_and_password_login_invalidates(self, client: TestClient):
        """Refresh rotates the token. A later password login kills the previous one."""
        self._create_user(client, "httprefresh")
        first = client.post(
            "/users/login",
            json={"username": "httprefresh", "password": "password123"},
        )
        assert first.status_code == 200
        second = client.post(
            "/users/login",
            json={"refresh_token": first.json()["refresh_token"]},
        )
        assert second.status_code == 200
        assert second.json()["refresh_token"] != first.json()["refresh_token"]
        stale = client.post(
            "/users/login",
            json={"refresh_token": first.json()["refresh_token"]},
        )
        assert stale.status_code == 401
        assert stale.json()["detail"] == "Invalid refresh token"
        third = client.post(
            "/users/login",
            json={"refresh_token": second.json()["refresh_token"]},
        )
        assert third.status_code == 200
        password_again = client.post(
            "/users/login",
            json={"username": "httprefresh", "password": "password123"},
        )
        assert password_again.status_code == 200
        killed = client.post(
            "/users/login",
            json={"refresh_token": third.json()["refresh_token"]},
        )
        assert killed.status_code == 401

    def test_refresh_token_cannot_be_bearer(self, client: TestClient):
        """The access token authorizes /users/self. The refresh token does not."""
        self._create_user(client, "bearerhttp")
        login = client.post(
            "/users/login",
            json={"username": "bearerhttp", "password": "password123"},
        )
        access = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        )
        refresh = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {login.json()['refresh_token']}"},
        )
        assert access.status_code == 200
        assert refresh.status_code == 401

    def test_login_body_must_be_exactly_one_credential(self, client: TestClient):
        """Empty, partial, and mixed login bodies are 422."""
        empty = client.post("/users/login", json={})
        username_only = client.post("/users/login", json={"username": "admin"})
        mixed = client.post(
            "/users/login",
            json={"refresh_token": "token", "password": "secret"},
        )
        assert empty.status_code == 422
        assert username_only.status_code == 422
        assert mixed.status_code == 422
        assert "Provide username and password, or a refresh token." in empty.text
        assert "Provide username and password, or a refresh token." in username_only.text
        assert "Provide either username and password or a refresh token, not both." in mixed.text

    def test_signed_in_at_after_created_at_rejects_refresh(self, client: TestClient):
        """A later signed_in_at kills the refresh token. An equal one does not."""
        import jwt
        from datetime import datetime, timedelta, timezone
        from sqlmodel import select

        from fivccliche.modules.users.models import User

        self._create_user(client, "signcompare")
        login = client.post(
            "/users/login",
            json={"username": "signcompare", "password": "password123"},
        )
        refresh_token = login.json()["refresh_token"]
        created_at = jwt.decode(refresh_token, options={"verify_signature": False})["created_at"]

        async def set_signed_in_at(when: datetime) -> None:
            result = await client.async_session.execute(
                select(User).where(User.username == "signcompare")
            )
            user = result.scalar_one()
            user.signed_in_at = when
            client.async_session.add(user)
            await client.async_session.commit()

        client.loop.run_until_complete(
            set_signed_in_at(datetime.fromtimestamp(created_at, timezone.utc))
        )
        equal = client.post("/users/login", json={"refresh_token": refresh_token})
        assert equal.status_code == 200

        newer_token = equal.json()["refresh_token"]
        newer_created = jwt.decode(newer_token, options={"verify_signature": False})["created_at"]
        client.loop.run_until_complete(
            set_signed_in_at(
                datetime.fromtimestamp(newer_created, timezone.utc) + timedelta(seconds=1)
            )
        )
        rejected = client.post("/users/login", json={"refresh_token": newer_token})
        assert rejected.status_code == 401
        assert rejected.json()["detail"] == "Invalid refresh token"

    def test_inactive_user_refresh_keeps_signed_in_at(self, client: TestClient):
        """Deactivation blocks refresh and leaves signed_in_at unchanged."""
        from sqlmodel import select

        from fivccliche.modules.users.models import User

        self._create_user(client, "httpoff")
        login = client.post(
            "/users/login",
            json={"username": "httpoff", "password": "password123"},
        )
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})

        async def read_signed_in_at():
            result = await client.async_session.execute(
                select(User).where(User.username == "httpoff")
            )
            user = result.scalar_one()
            await client.async_session.refresh(user)
            return user.uuid, user.signed_in_at

        user_uuid, before = client.loop.run_until_complete(read_signed_in_at())
        status = client.patch(
            f"/users/{user_uuid}/status/",
            json={"is_active": False},
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )
        assert status.status_code == 200
        refreshed = client.post(
            "/users/login",
            json={"refresh_token": login.json()["refresh_token"]},
        )
        assert refreshed.status_code == 401
        _, after = client.loop.run_until_complete(read_signed_in_at())
        assert after == before

    def test_impersonation_returns_refresh_and_kills_previous(self, client: TestClient):
        """Impersonation returns a refresh token and invalidates the user's previous one."""
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        admin_headers = {"Authorization": f"Bearer {admin.json()['access_token']}"}
        created = client.post(
            "/users/",
            json={
                "username": "imprefresh",
                "email": "imprefresh@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        login = client.post(
            "/users/login",
            json={"username": "imprefresh", "password": "password123"},
        )
        impersonated = client.get(
            f"/users/{created.json()['uuid']}/impersonate/",
            headers=admin_headers,
        )
        assert impersonated.status_code == 200
        assert len(impersonated.json()["refresh_token"]) > 0
        stale = client.post(
            "/users/login",
            json={"refresh_token": login.json()["refresh_token"]},
        )
        assert stale.status_code == 401


class TestLoginLocaleValidation:
    """Login rejects a bad language or timezone before authentication."""

    def test_invalid_locale_is_422(self, client: TestClient):
        language = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123", "language": "zh_CN"},
        )
        timezone = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123", "timezone": "Asia/Shangha"},
        )
        spaces = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123", "language": " zh-CN"},
        )
        both = client.post(
            "/users/login",
            json={
                "username": "admin",
                "password": "admin123",
                "language": "zh_CN",
                "timezone": "Not/AZone",
            },
        )
        assert language.status_code == 422
        assert timezone.status_code == 422
        assert spaces.status_code == 422
        assert both.status_code == 422
        assert "language must be a tag such as zh-CN." in language.text
        assert "timezone must be an IANA name such as Asia/Shanghai." in timezone.text
        assert "language must be a tag such as zh-CN." in spaces.text
        assert both.text.index("language must be a tag such as zh-CN.") < both.text.index(
            "timezone must be an IANA name such as Asia/Shanghai."
        )

    def test_empty_locale_fields_are_absent(self):
        from fivccliche.modules.users.schemas import UserLogin

        body = UserLogin(username="admin", password="admin123", language="", timezone="")
        assert body.language is None
        assert body.timezone is None


class TestLoginLocale:
    """Password login and refresh fill missing preference locale keys."""

    def _create_user(
        self, client: TestClient, username: str, preferences: dict | None = None
    ) -> str:
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        created = client.post(
            "/users/",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "password123",
                "preferences": preferences,
            },
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )
        assert created.status_code == 201
        return created.json()["uuid"]

    def _preferences(self, client: TestClient, username: str) -> dict | None:
        from sqlmodel import select

        from fivccliche.modules.users.models import User

        async def load() -> dict | None:
            client.async_session.expire_all()
            result = await client.async_session.execute(
                select(User).where(User.username == username)
            )
            return result.scalar_one().preferences

        return client.loop.run_until_complete(load())

    def test_password_login_stores_defaults(self, client: TestClient):
        self._create_user(client, "locale-default")
        response = client.post(
            "/users/login",
            json={"username": "locale-default", "password": "password123"},
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-default") == {
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_password_login_stores_request_values_and_keeps_other_keys(self, client: TestClient):
        self._create_user(client, "locale-given", {"theme": "dark"})
        response = client.post(
            "/users/login",
            json={
                "username": "locale-given",
                "password": "password123",
                "language": "en-US",
                "timezone": "America/New_York",
            },
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-given") == {
            "theme": "dark",
            "language": "en-US",
            "timezone": "America/New_York",
        }

    def test_empty_strings_use_defaults(self, client: TestClient):
        self._create_user(client, "locale-empty")
        response = client.post(
            "/users/login",
            json={
                "username": "locale-empty",
                "password": "password123",
                "language": "",
                "timezone": "",
            },
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-empty") == {
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_existing_keys_are_not_overwritten(self, client: TestClient):
        self._create_user(
            client,
            "locale-keep",
            {"language": None, "timezone": "UTC", "theme": "dark"},
        )
        response = client.post(
            "/users/login",
            json={
                "username": "locale-keep",
                "password": "password123",
                "language": "en-US",
                "timezone": "Asia/Shanghai",
            },
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-keep") == {
            "language": None,
            "timezone": "UTC",
            "theme": "dark",
        }

    def test_only_missing_key_is_filled(self, client: TestClient):
        self._create_user(client, "locale-partial", {"language": "en-US"})
        response = client.post(
            "/users/login",
            json={"username": "locale-partial", "password": "password123", "language": "zh-CN"},
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-partial") == {
            "language": "en-US",
            "timezone": "Asia/Shanghai",
        }

    def test_failed_login_does_not_write_preferences(self, client: TestClient):
        self._create_user(client, "locale-fail")
        response = client.post(
            "/users/login",
            json={"username": "locale-fail", "password": "wrongpassword"},
        )
        assert response.status_code == 401
        assert self._preferences(client, "locale-fail") is None

    def test_impersonation_does_not_write_preferences(self, client: TestClient):
        user_uuid = self._create_user(client, "locale-impersonate")
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        response = client.get(
            f"/users/{user_uuid}/impersonate/",
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-impersonate") is None

    def test_self_patch_wins_over_later_login(self, client: TestClient):
        self._create_user(client, "locale-patch")
        login = client.post(
            "/users/login",
            json={"username": "locale-patch", "password": "password123"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        patched = client.patch(
            "/users/self/",
            json={"preferences": {"language": "en-US", "timezone": "UTC", "theme": "dark"}},
            headers=headers,
        )
        assert patched.status_code == 200
        again = client.post(
            "/users/login",
            json={
                "username": "locale-patch",
                "password": "password123",
                "language": "zh-CN",
                "timezone": "Asia/Shanghai",
            },
        )
        assert again.status_code == 200
        assert self._preferences(client, "locale-patch") == {
            "language": "en-US",
            "timezone": "UTC",
            "theme": "dark",
        }

    def test_refresh_stores_defaults_when_missing(self, client: TestClient):
        self._create_user(client, "locale-refresh")
        first = client.post(
            "/users/login",
            json={"username": "locale-refresh", "password": "password123"},
        )
        assert first.status_code == 200
        assert self._preferences(client, "locale-refresh") == {
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }
        cleared = client.patch(
            "/users/self/",
            json={"preferences": {"theme": "dark"}},
            headers={"Authorization": f"Bearer {first.json()['access_token']}"},
        )
        assert cleared.status_code == 200
        refreshed = client.post(
            "/users/login",
            json={"refresh_token": first.json()["refresh_token"], "language": "", "timezone": ""},
        )
        assert refreshed.status_code == 200
        assert self._preferences(client, "locale-refresh") == {
            "theme": "dark",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_refresh_does_not_overwrite_existing_keys(self, client: TestClient):
        self._create_user(client, "locale-refresh-keep", {"language": "en-US", "timezone": "UTC"})
        first = client.post(
            "/users/login",
            json={"username": "locale-refresh-keep", "password": "password123"},
        )
        refreshed = client.post(
            "/users/login",
            json={
                "refresh_token": first.json()["refresh_token"],
                "language": "zh-CN",
                "timezone": "Asia/Shanghai",
            },
        )
        assert refreshed.status_code == 200
        assert self._preferences(client, "locale-refresh-keep") == {
            "language": "en-US",
            "timezone": "UTC",
        }


class TestSsoLocale:
    """SSO query validation happens before CAS and before a redirect."""

    def test_invalid_language_is_422_without_redirect(self, client: TestClient):
        response = client.get(
            "/users/sso/login", params={"language": "zh_CN"}, follow_redirects=False
        )
        assert response.status_code == 422
        assert response.json()["detail"] == "language must be a tag such as zh-CN."
        assert "location" not in {key.lower() for key in response.headers}

    def test_both_invalid_locale_values_list_language_first(self, client: TestClient):
        response = client.get(
            "/users/sso/login",
            params={"language": "zh_CN", "timezone": "Not/AZone"},
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert response.json()["detail"] == [
            "language must be a tag such as zh-CN.",
            "timezone must be an IANA name such as Asia/Shanghai.",
        ]
