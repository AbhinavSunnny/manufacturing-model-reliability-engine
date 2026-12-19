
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
