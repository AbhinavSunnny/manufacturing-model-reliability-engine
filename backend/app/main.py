import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import setup_logging
from app.core.middleware import RequestTrackingMiddleware
from app.api.health import router as health_router
from app.api.metrics import router as metrics_router
from app.api.predictions import router as predictions_router
from app.monitoring.health_manager import health_manager
from app.services.model_service import model_manager


setup_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Manufacturing Reliability Engine")
    model_manager.load()
    health_manager.update_model_status(model_manager.status())
    yield
    logger.info("Shutting down Manufacturing Reliability Engine")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.API_VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan
)

app.add_middleware(RequestTrackingMiddleware)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):

    request_id = getattr(request.state, "request_id", "unknown")

    logger.error(
        "Unhandled application error | request_id=%s",
        request_id,
        exc_info=(type(exc), exc, exc.__traceback__)
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "request_id": request_id
        }
    )


app.include_router(health_router)
app.include_router(predictions_router)
app.include_router(metrics_router)


@app.get("/")
async def root():
    return {
        "message": "Manufacturing Model Reliability Engine",
        "environment": settings.APP_ENV,
        "status": "running"
    }
