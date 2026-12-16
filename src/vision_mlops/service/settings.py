from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    # One of the two: a local ONNX file, or a registry URI such as models:/person-detector@champion
    model_path: str | None = None
    model_uri: str | None = None
    api_keys: str = ""  # comma-separated; the service refuses to start without one
    conf_threshold: float = 0.25
    iou_threshold: float = 0.7
    threads: int | None = None
    max_upload_mb: int = 50
    max_video_frames: int = 900

    def keys(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]
