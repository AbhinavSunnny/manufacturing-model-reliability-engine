
from datetime import datetime, timezone


class HealthManager:

    def __init__(self):
        self.dependencies = {
            "database": "not_configured",
            "primary_model": "not_configured",
            "backup_model": "not_configured"
        }

    def get_health_status(self):

        dependency_status = self.dependencies.copy()

        all_ready = all(
            status == "healthy"
            for status in dependency_status.values()
        )

        return {
            "status": "ready" if all_ready else "not_ready",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dependencies": dependency_status
        }


health_manager = HealthManager()
