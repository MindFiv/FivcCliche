"""Storages module registration."""

import logging
from datetime import datetime, timezone

from dataclasses import replace
from typing import Any
from sqlalchemy.exc import SQLAlchemyError
from fastapi import FastAPI
from fivcglue import IComponentSite, query_component

from fivccliche.services.interfaces.modules import IModule, IModuleJob
from fivccliche.services.interfaces.storages import (
    IStorage,
    IStorageProvider,
    StorageDownLink,
    StorageUpLink,
    StorageInfo,
    StorageError,
)
from fivccliche.utils import deps

from . import jobs, routers
from .models import StorageFile
from .schemas import StorageStatus

logger = logging.getLogger(__name__)


class FileStorage(IStorage):
    def __init__(self, storage: IStorage, user_uuid: str | None, key_prefix: str):
        self.storage = storage
        self.user_uuid = user_uuid
        self.key_prefix = key_prefix

    async def upload_async(
        self,
        object_key: str,
        content_type: str,
        *,
        content: bytes | None = None,
        filename: str | None = None,
        is_public: bool = False,
    ) -> StorageUpLink | StorageDownLink:
        link = await self.storage.upload_async(
            object_key, content_type, content=content, filename=filename, is_public=is_public
        )
        if content is None:
            return link
        if not isinstance(link, StorageDownLink):
            raise StorageError("Expected download link after upload")
        info = await self.storage.peek_async(object_key)
        if info is None or info.byte_size != len(content) or info.content_type != content_type:
            raise StorageError("File verification failed")
        row = StorageFile(
            user_uuid=self.user_uuid,
            object_key=f"{self.key_prefix}/{object_key}" if self.key_prefix else object_key,
            name=filename if filename is not None else object_key.rsplit("/", 1)[-1],
            content_type=content_type,
            byte_size=info.byte_size,
            etag=info.etag,
            is_public=is_public,
            status=StorageStatus.READY,
            completed_at=datetime.now(timezone.utc),
        )
        async with deps.get_db_session_context_async() as session:
            session.add(row)
            uid = row.uuid
            try:
                await session.commit()
            except SQLAlchemyError as exc:
                raise StorageError("Could not register uploaded file") from exc
        return replace(link, file_uuid=uid)

    async def download_async(
        self,
        object_key: str,
        *,
        is_public: bool = False,
        content_type: str | None = None,
        filename: str | None = None,
    ) -> StorageDownLink:
        return await self.storage.download_async(
            object_key, is_public=is_public, content_type=content_type, filename=filename
        )

    async def peek_async(self, object_key: str) -> StorageInfo | None:
        return await self.storage.peek_async(object_key)

    async def delete_async(self, object_key: str) -> None:
        await self.storage.delete_async(object_key)


class FileStorageProvider(IStorageProvider):
    def __init__(self, component_site: IComponentSite, **kwargs):
        self.component_site = component_site

    def get_storage(
        self,
        name: str | None = None,
        *,
        user_uuid: str | None = None,
        key_prefix: str | None = None,
        **kwargs: Any,
    ) -> IStorage | None:
        # Folderless StorageFile rows are retrieved from the default bucket.
        if name is not None:
            raise StorageError("Registered files use the default bucket")
        provider = query_component(self.component_site, IStorageProvider)
        prefix = (key_prefix or "").strip("/")
        if ".." in prefix.split("/"):
            raise StorageError("Invalid storage prefix")
        physical_prefix = "/".join(
            part for part in (f"users/{user_uuid}" if user_uuid else "", prefix) if part
        )
        storage = provider.get_storage(key_prefix=physical_prefix, **kwargs) if provider else None
        return FileStorage(storage, user_uuid, prefix) if storage else None


class ModuleImpl(IModule):
    """User-owned storage file module."""

    def __init__(self, component_site: IComponentSite, **kwargs):
        self._component_site = component_site
        self._jobs: list[IModuleJob] = [jobs.StorageCleanupJob(component_site)]
        logger.info("storages module initialized")

    @property
    def name(self) -> str:
        return "storages"

    @property
    def description(self) -> str:
        return "User file storage backed by Aliyun OSS."

    def list_jobs(self) -> list[IModuleJob]:
        return list(self._jobs)

    def get_job(self, job_name: str) -> IModuleJob | None:
        for job in self._jobs:
            if job.name == job_name:
                return job
        return None

    def mount(self, app: FastAPI, **kwargs) -> None:
        logger.info("storages module mounted")
        app.include_router(routers.router_folders, **kwargs)
        app.include_router(routers.router_files, **kwargs)
