from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import APIRouter, FastAPI
import gradio as gr

from app import build_app
from image_quality_api.auth import get_gradio_user, router as auth_router
from image_quality_api.database import init_db


api_router = APIRouter(prefix="/api")


@api_router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@api_router.get("/version")
def version() -> dict[str, str]:
    return {
        "app": "image-quality-improver",
        "studio_path": "/studio",
    }


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Image Quality Improver API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(api_router)
    app.include_router(auth_router)

    studio = build_app().queue(max_size=8)
    return gr.mount_gradio_app(
        app,
        studio,
        path="/studio",
        auth_dependency=get_gradio_user,
        auth_message="Log in to continue working on your images.",
    )


app = create_app()
