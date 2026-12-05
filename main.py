import os
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from routes import auth, recordings
from inference.inference import load_model
from utils import db

app = FastAPI()

@app.on_event("startup")
def startup():
    db.init()
    load_model()

@app.middleware("http")
async def no_cache_api(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path.startswith("/api"):
        resp.headers.setdefault("Cache-Control", "no-store")
    return resp

app.include_router(auth.router, prefix="/api")
app.include_router(recordings.router, prefix="/api")

app.mount("/assets", StaticFiles(directory="frontend/dist/assets"), name="assets")

@app.get("/{full_path:path}")
def spa(full_path: str):
    return FileResponse("frontend/dist/index.html")
