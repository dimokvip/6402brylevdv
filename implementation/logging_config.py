import logging
from logging.handlers import RotatingFileHandler
import sys
import os

LOG_FILE_NAME = "app.log"

def setup_logging(log_level_file: int = logging.DEBUG,
                  log_level_console: int = logging.INFO) -> None:
    """
    Настраивает логирование:
    - в файл app.log (DEBUG и выше, подробный формат)
    - в консоль (INFO и выше, краткий формат)
    """
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)  # корневой логгер максимально подробный

    # Чтобы при повторном вызове setup_logging не плодить хендлеры
    if logger.handlers:
        return

    # Форматы
    file_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(name)s] "
        "%(filename)s:%(lineno)d - %(message)s"
    )

    console_formatter = logging.Formatter(
        "%(levelname)s: %(message)s"
    )

    # Хендлер для файла
    file_handler = RotatingFileHandler(
        LOG_FILE_NAME,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(log_level_file)
    file_handler.setFormatter(file_formatter)

    # Хендлер для консоли
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level_console)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


def get_logger(name: str | None = None) -> logging.Logger:
    """
    Возвращает логгер с нужным именем (обычно __name__).
    """
    return logging.getLogger(name)
