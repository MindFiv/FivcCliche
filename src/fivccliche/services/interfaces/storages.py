"""Storage provider contracts for object access and metadata."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from fivcglue import IComponent

# Maximum size of one stored file, not a bucket quota.
STORAGE_MAX_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class StorageUpLink:
    method: str
    url: str
    headers: dict[str, str]
    expires_at: datetime


@dataclass(frozen=True)
class StorageDownLink:
    method: str
    url: str
    expires_at: datetime | None
    file_uuid: str | None = None  # Set by the file provider after registration.


@dataclass(frozen=True)
class StorageInfo:
    byte_size: int
    content_type: str
    etag: str | None


class StorageError(RuntimeError):
    """A storage backend rejected or failed an operation."""


class IStorage(ABC):
    """One configured storage bucket / container."""

    @abstractmethod
    async def upload_async(
        self,
        object_key: str,
        content_type: str,
        *,
        content: bytes | None = None,
        filename: str | None = None,
        is_public: bool = False,
    ) -> StorageUpLink | StorageDownLink:
        """Without content, sign a PUT. With content, upload it and return a download link."""

    @abstractmethod
    async def download_async(
        self,
        object_key: str,
        *,
        is_public: bool = False,
        content_type: str | None = None,
        filename: str | None = None,
    ) -> StorageDownLink:
        """Sign private downloads; default the attachment filename to the key basename."""

    @abstractmethod
    async def peek_async(self, object_key: str) -> StorageInfo | None:
        """Return object metadata, or None when the key is missing."""

    @abstractmethod
    async def delete_async(self, object_key: str) -> None:
        """Delete a key; a backend missing-key response is success."""


class IStorageProvider(IComponent):
    """Factory for named storage backends (bucket name)."""

    @abstractmethod
    def get_storage(
        self,
        name: str | None = None,
        *,
        key_prefix: str | None = None,
        upload_expires_in: timedelta | None = None,
        download_expires_in: timedelta | None = None,
        user_uuid: str | None = None,
        **kwargs: Any,
    ) -> IStorage | None:
        """Return storage for ``name``, or None when configuration is incomplete.

        When ``name`` is None, use the configured default bucket. Optional
        ``key_prefix`` scopes all object keys under a bucket subdirectory
        (leading/trailing slashes are stripped). Optional
        ``upload_expires_in`` / ``download_expires_in`` override configured
        URL lifetimes; ``**kwargs`` are backend-specific.
        """
