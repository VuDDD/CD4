from fastapi import APIRouter
from backend.app.api import analysis, auth, dashboard, images, patients, reports

api_router = APIRouter()
for module in (auth, patients, images, analysis, dashboard, reports): api_router.include_router(module.router)

