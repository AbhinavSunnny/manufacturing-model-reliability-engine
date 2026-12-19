
from fastapi import APIRouter, Response
from app.monitoring.health_manager import health_manager

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "manufacturing-reliability-engine"
    }


@router.get("/live")
async def liveness_check():
    return {
        "status": "alive"
    }


@router.get("/ready")
async def readiness_check(response: Response):

    health = health_manager.get_health_status()

    if health["status"] != "ready":
        response.status_code = 503

    return health
