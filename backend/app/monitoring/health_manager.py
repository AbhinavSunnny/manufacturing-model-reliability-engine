
from datetime import datetime, timezone


class HealthManager:

    def __init__(self):
        self.dependencies = {
            "primary_model": "not_loaded",
            "backup_model": "not_loaded",
        }

    def update_model_status(self, status):
        self.dependencies.update(status)

    def get_health_status(self):

        dependency_status = self.dependencies.copy()

        healthy_dependencies = [
            status for status in dependency_status.values()
            if status == "healthy"
        ]

        # The service is ready as long as at least one model can serve.
        is_ready = len(healthy_dependencies) >= 1
        is_degraded = (
            is_ready and len(healthy_dependencies) < len(dependency_status)
        )

        return {
            "status": "ready" if is_ready else "not_ready",
            "degraded": is_degraded,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dependencies": dependency_status
        }


health_manager = HealthManager()
