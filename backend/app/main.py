from contextlib import asynccontextmanager
from fastapi import FastAPI
import logging
from backend.app.core.logging import setup_logging
from backend.app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):

    setup_logging()

    logger = logging.getLogger(__name__)
    logger.info("Application started successfully")

    yield

    logger.info("Application shutting down")


app = FastAPI(
    title="IT Support Agentic RAG Workflow",
    lifespan=lifespan
)

app.include_router(router)
