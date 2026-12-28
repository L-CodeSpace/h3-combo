from h3_combo.server.routers.assets_prompts import router as assets_prompts_router
from h3_combo.server.routers.jobs import router as jobs_router
from h3_combo.server.routers.models import router as models_router
from h3_combo.server.routers.system import router as system_router

__all__ = [
    "assets_prompts_router",
    "jobs_router",
    "models_router",
    "system_router",
]
