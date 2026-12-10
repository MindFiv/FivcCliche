from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from fivccliche.services.interfaces.auth import IUser
from fivccliche.utils.deps import (
    get_db_session_async,
    get_authenticated_user_async,
    get_admin_user_async,
    default_auth,
)
from fivccliche.utils.schemas import PaginatedResponse

from . import models, schemas, utils

router = APIRouter(prefix="/users", tags=["users"])


class UserSelfPatch(BaseModel):
    """Partial schema for self-update of the authenticated user's profile."""

    full_name: str | None = Field(None, max_length=1024, description="User full name")
    preferences: dict | None = Field(None, description="User preferences")


@router.post(
    "/",
    summary="Create a new user (admin only).",
    response_model=schemas.UserRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_user_async(
    user_create: schemas.UserCreate,
    admin_user: IUser = Depends(get_admin_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> models.User:
    """Create a new user."""
    # Check if username already exists
    existing_user = await utils.get_user_async(session, username=user_create.username)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered",
        )

    # Check if email already exists (only if email is provided)
    if user_create.email:
        existing_email = await utils.get_user_async(session, email=str(user_create.email))
        if existing_email:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered",
            )

    user = await utils.create_user_async(
        session,
        username=user_create.username,
        email=str(user_create.email) if user_create.email else None,
        full_name=user_create.full_name,
        password=user_create.password,
        preferences=user_create.preferences,
    )
    await session.commit()
    await session.refresh(user)
    return user


@router.post(
    "/login/",
    summary="Authenticate a user and return JWT token.",
    response_model=schemas.UserLoginResponse,
)
async def login_user_async(
    user_login: schemas.UserLogin,
) -> schemas.UserLoginResponse:
    """Authenticate with a password or exchange a refresh token."""
    locale = (user_login.language, user_login.timezone)
    if user_login.refresh_token:
        credential = await default_auth.refresh_credential_async(
            user_login.refresh_token,
            locale=locale,
        )
        if not credential:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token",
            )
    else:
        username = user_login.username
        password = user_login.password
        if not username or not password:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide username and password, or a refresh token.",
            )
        credential = await default_auth.create_credential_async(
            username,
            password,
            locale=locale,
        )
        if not credential:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
            )
    return schemas.UserLoginResponse(
        access_token=credential.access_token,
        expires_in=credential.expires_in,
        refresh_token=credential.refresh_token,
        refresh_expires_in=credential.refresh_expires_in,
    )


@router.get(
    "/self/",
    summary="Get the authenticated user's profile.",
    response_model=schemas.UserRead,
)
async def get_self_async(
    user: IUser = Depends(get_authenticated_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> models.User:
    db_user = await utils.get_user_async(session, user_uuid=user.uuid)
    if not db_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    return db_user


@router.patch(
    "/self/",
    summary="Update the authenticated user's profile.",
    response_model=schemas.UserRead,
)
async def update_self_async(
    data: UserSelfPatch,
    user: IUser = Depends(get_authenticated_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> models.User:
    """Update the current user's profile."""
    db_user = await utils.get_user_async(session, user_uuid=user.uuid)
    if not db_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    update_data = {
        field: getattr(data, field) for field in getattr(data, "model_fields_set", set())
    }
    db_user = await utils.update_user_async(session, db_user, **update_data)
    await session.commit()
    await session.refresh(db_user)
    return db_user


@router.patch(
    "/self/password/",
    summary="Change the authenticated user's password.",
    response_model=schemas.UserRead,
)
async def change_password_async(
    data: schemas.UserPasswordUpdate,
    user: IUser = Depends(get_authenticated_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> models.User:
    """Change the current user's password."""
    db_user = await utils.get_user_async(session, user_uuid=user.uuid)
    if not db_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    if not db_user.check_password(data.current_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect",
        )
    db_user.change_password(data.new_password)
    session.add(db_user)
    await session.commit()
    await session.refresh(db_user)
    return db_user


@router.get(
    "/", summary="List all users (admin only).", response_model=PaginatedResponse[schemas.UserRead]
)
async def list_users_async(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    order_by: schemas.UserOrderBy = Query(schemas.UserOrderBy.created_at),
    order_dir: schemas.UserOrderDir = Query(schemas.UserOrderDir.asc),
    admin_user: IUser = Depends(get_admin_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> PaginatedResponse[schemas.UserRead]:
    """List all users with pagination."""
    order_col = (
        col(models.User.signed_in_at)
        if order_by.value == "signed_in_at"
        else col(models.User.created_at)
    )
    order_expr = order_col.desc() if order_dir.value == "desc" else order_col.asc()
    result = await session.execute(
        select(models.User).order_by(order_expr).offset(skip).limit(limit)
    )
    users = list(result.scalars().all())
    total_result = await session.execute(select(func.count(col(models.User.uuid))))
    total = total_result.scalar() or 0
    return PaginatedResponse[schemas.UserRead](
        total=total, results=[schemas.UserRead.model_validate(u) for u in users]
    )


@router.get(
    "/{user_uuid}/", summary="Get a user by ID (admin only).", response_model=schemas.UserRead
)
async def get_user_async(
    user_uuid: str,
    admin_user: IUser = Depends(get_admin_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> models.User:
    """Get a user by ID."""
    user = await utils.get_user_async(session, user_uuid=user_uuid)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    return user


@router.delete(
    "/{user_uuid}/",
    summary="Delete a user by ID (admin only).",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_user_async(
    user_uuid: str,
    admin_user: IUser = Depends(get_admin_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> None:
    """Delete a user."""
    user = await utils.get_user_async(session, user_uuid=user_uuid)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    await session.delete(user)
    await session.commit()


@router.patch(
    "/{user_uuid}/status/",
    summary="Update user active status (admin only).",
    response_model=schemas.UserRead,
)
async def update_user_status_async(
    user_uuid: str,
    status_update: schemas.UserStatusUpdate,
    admin_user: IUser = Depends(get_admin_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> models.User:
    """Update a user's active status."""
    user = await utils.get_user_async(session, user_uuid=user_uuid)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    if user_uuid == admin_user.uuid and not status_update.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot deactivate your own account",
        )

    if user.is_active == status_update.is_active:
        return user

    user = await utils.update_user_async(session, user, is_active=status_update.is_active)
    await session.commit()
    await session.refresh(user)
    return user


@router.get(
    "/{user_uuid}/impersonate/",
    summary="Impersonate a user (admin only).",
    response_model=schemas.UserLoginResponse,
)
async def impersonate_user_async(
    user_uuid: str,
    admin_user: IUser = Depends(get_admin_user_async),
    session: AsyncSession = Depends(get_db_session_async),
) -> schemas.UserLoginResponse:
    user = await utils.get_user_async(session, user_uuid=user_uuid)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    credential = await default_auth.create_credential_async(
        user.username,
        "",
        ignore_password=True,
    )
    if credential is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User is inactive",
        )
    return schemas.UserLoginResponse(
        access_token=credential.access_token,
        expires_in=credential.expires_in,
        refresh_token=credential.refresh_token,
        refresh_expires_in=credential.refresh_expires_in,
    )
