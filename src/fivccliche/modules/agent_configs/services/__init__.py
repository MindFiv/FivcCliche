import logging

from fastapi import FastAPI
from fivcglue import IComponentSite

from fivccliche.services.interfaces.modules import IModule, IModuleJob

from .. import routers
from .configs import UserConfigProviderImpl
from .contexts import UserContextProviderImpl
from .speeches import UserSpeechProviderImpl

__all__ = [
    "ModuleImpl",
    "UserConfigProviderImpl",
    "UserContextProviderImpl",
    "UserSpeechProviderImpl",
]

logger = logging.getLogger(__name__)


class ModuleImpl(IModule):
    """User module implementation."""

    def __init__(self, _: IComponentSite, **kwargs):
        logger.info("agent configs module initialized")

    @property
    def name(self):
        return "agent_configs"

    @property
    def description(self):
        return "Agent Configs management module."

    def list_jobs(self) -> list[IModuleJob]:
        return []

    def get_job(self, job_name: str) -> IModuleJob | None:
        return None

    def mount(self, app: FastAPI, **kwargs) -> None:
        logger.info("agent_configs module mounted")
        app.include_router(routers.router_embeddings, **kwargs)
        app.include_router(routers.router_models, **kwargs)
        app.include_router(routers.router_igms, **kwargs)
        app.include_router(routers.router_asrs, **kwargs)
        app.include_router(routers.router_tts, **kwargs)
        app.include_router(routers.router_agents, **kwargs)
        app.include_router(routers.router_tools, **kwargs)
        app.include_router(routers.router_contexts, **kwargs)
        app.include_router(routers.router_skills, **kwargs)
        app.include_router(routers.router_questions, **kwargs)
