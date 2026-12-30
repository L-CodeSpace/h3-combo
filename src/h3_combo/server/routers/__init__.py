from h3_combo.server.routers.assets_prompts import router as assets_prompts_router
from h3_combo.server.routers.batch import router as batch_router
from h3_combo.server.routers.jobs import router as jobs_router
from h3_combo.server.routers.system import router as system_router

__all__ = [
    "assets_prompts_router",
    "batch_router",
    "jobs_router",
    "system_router",
]
