from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserOrderBy(StrEnum):
    created_at = "created_at"
    signed_in_at = "signed_in_at"


class UserOrderDir(StrEnum):
    asc = "asc"
    desc = "desc"


class UserBase(BaseModel):
    """Base user schema with common fields."""

    username: str = Field(..., min_length=3, max_length=255, description="Username")
    email: EmailStr | None = Field(None, description="User email address")
    full_name: str | None = Field(None, max_length=1024, description="User full name")
    preferences: dict | None = Field(None, description="User preferences")


class UserCreate(UserBase):
    """Schema for creating a new user."""

    password: str = Field(..., min_length=8, max_length=255, description="User password")


class UserUpdate(BaseModel):
    """Schema for updating a user."""

    username: str | None = Field(None, min_length=3, max_length=255, description="Username")
    email: EmailStr | None = Field(None, description="User email address")
    password: str | None = Field(None, min_length=8, max_length=255, description="User password")
    is_active: bool | None = Field(None, description="User active status")


class UserStatusUpdate(BaseModel):
    """Schema for updating user active status."""

    is_active: bool = Field(..., description="User active status")


class UserSelfUpdate(BaseModel):
    """Schema for updating the authenticated user's profile."""

    full_name: str | None = Field(..., max_length=1024, description="User full name")
    preferences: dict | None = Field(..., description="User preferences")


class UserRead(UserBase):
    """Schema for reading user data (response)."""

    uuid: str = Field(..., description="User ID (UUID)")
    created_at: datetime = Field(..., description="User creation time")
    signed_in_at: datetime | None = Field(None, description="User last sign in time")
    is_active: bool = Field(..., description="User active status")
    is_superuser: bool = Field(..., description="User superuser status")

    model_config = ConfigDict(from_attributes=True)


class UserPasswordUpdate(BaseModel):
    """Schema for updating a user's password."""

    current_password: str = Field(..., min_length=8, description="Current password")
    new_password: str = Field(..., min_length=8, max_length=255, description="New password")


class UserLogin(BaseModel):
    """Schema for user login."""

    username: str = Field(..., description="Username or email")
    password: str = Field(..., description="User password")


class UserLoginResponse(BaseModel):
    """Schema for login response with user data and token."""

    # user: UserRead = Field(..., description="Authenticated user data")
    access_token: str = Field(..., description="JWT access token")
    expires_in: int = Field(..., description="Token expiration time in seconds")
    refresh_token: str = Field(..., description="JWT refresh token")
    refresh_expires_in: int = Field(..., description="Refresh token lifetime in seconds")
