import re
from datetime import datetime
from enum import StrEnum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)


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


_LANGUAGE_TAG = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


def checked_locale_field(field: str, value: str | None) -> str | None:
    """Return None for an absent locale value, or the value when it is valid."""
    if value is None or value == "":
        return None
    if field == "language":
        if _LANGUAGE_TAG.fullmatch(value) is None:
            raise ValueError("language must be a tag such as zh-CN.")
        return value
    try:
        ZoneInfo(value)
    except ZoneInfoNotFoundError:
        raise ValueError("timezone must be an IANA name such as Asia/Shanghai.") from None
    return value


class UserLogin(BaseModel):
    """Schema for password login or refresh."""

    username: str | None = Field(None, description="Username or email")
    password: str | None = Field(None, description="User password")
    refresh_token: str | None = Field(None, description="JWT refresh token")
    language: str | None = Field(None, description="BCP 47 language tag such as zh-CN")
    timezone: str | None = Field(None, description="IANA timezone such as Asia/Shanghai")

    @field_validator("language", "timezone")
    @classmethod
    def locale_fields(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Reject a present locale value that is not a tag or an IANA name."""
        return checked_locale_field(info.field_name or "", value)

    @model_validator(mode="after")
    def exactly_one_credential(self) -> "UserLogin":
        """Accept a password pair or a refresh token, and nothing else."""
        has_refresh = bool(self.refresh_token)
        has_username = bool(self.username)
        has_password = bool(self.password)
        if has_refresh and (has_username or has_password):
            raise ValueError("Provide either username and password or a refresh token, not both.")
        if has_refresh or (has_username and has_password):
            return self
        raise ValueError("Provide username and password, or a refresh token.")


class UserLoginResponse(BaseModel):
    """Schema for login response with user data and token."""

    # user: UserRead = Field(..., description="Authenticated user data")
    access_token: str = Field(..., description="JWT access token")
    expires_in: int = Field(..., description="Token expiration time in seconds")
    refresh_token: str = Field(..., description="JWT refresh token")
    refresh_expires_in: int = Field(..., description="Refresh token lifetime in seconds")
