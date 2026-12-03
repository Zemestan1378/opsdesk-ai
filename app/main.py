
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.api.routes import router
from app.db.database import create_db_tables


settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize application resources at startup.
    """

    # Create required storage directories.
    settings.chroma_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.knowledge_base_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Initialize SQLite tables.
    create_db_tables()

    print("OpsDesk AI is starting...")

    yield

    print("OpsDesk AI is shutting down...")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "An AI-powered IT Helpdesk Agent "
        "using RAG and Tool Calling."
    ),
    lifespan=lifespan,
)


# Register API routes.
app.include_router(router)


@app.get("/")
def root():
    return {
        "application": settings.app_name,
        "message": "OpsDesk AI is running.",
        "status": "ok",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": settings.app_name,
        "llm_model": settings.ollama_model,
        "embedding_model": settings.embedding_model,
    }
