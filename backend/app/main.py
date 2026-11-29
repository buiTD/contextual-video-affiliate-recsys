"""FastAPI entrypoint: walking-skeleton /health (catalog/DB load in later stages)."""

from fastapi import FastAPI

app = FastAPI(title="Contextual Video Affiliate RecSys", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": app.version}
