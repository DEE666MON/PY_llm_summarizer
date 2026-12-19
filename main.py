import uvicorn

from config.settings import settings
from core.logging import setup_logging


def main() -> None:
    """Точка входа в приложение."""
    setup_logging()

    uvicorn.run(
        "api.app:app",
        host=settings.service_host,
        port=settings.service_port,
        reload=settings.service_env == "development",
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
