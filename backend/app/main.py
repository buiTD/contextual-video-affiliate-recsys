"""FastAPI entrypoint: lifespan loads the in-RAM catalog; /health for probes."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.middlewares.telemetry import TelemetryMiddleware
from app.routers import feed, feedback, monitoring
from app.services.catalog_index import CatalogIndex


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.supabase_url and settings.supabase_service_role_key:
        from app.core.database import service_client

        app.state.catalog = CatalogIndex.load(service_client())
    else:
        app.state.catalog = CatalogIndex()
    yield


app = FastAPI(title="Contextual Video Affiliate RecSys", version="0.1.0", lifespan=lifespan)
app.state.catalog = CatalogIndex()
app.include_router(feed.router)
app.include_router(feedback.router)
app.include_router(monitoring.router)
app.add_middleware(TelemetryMiddleware)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": app.version, "catalog": len(app.state.catalog)}
