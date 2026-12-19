
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    APP_NAME: str = "Manufacturing Model Reliability Engine"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_VERSION: str = "v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Create a reusable configuration instance
settings = Settings()
