import asyncio
import os
import argparse
from dotenv import load_dotenv

from implementation.cat_processor_logger import download_and_process
from implementation.logging_config import setup_logging, get_logger


def main():
    setup_logging()
    logger = get_logger(__name__)

    load_dotenv()
    api_key = os.getenv("API_KEY", "")

    parser = argparse.ArgumentParser(description="ЛР5")
    parser.add_argument("out_dir", help="Папка для сохранения результатов")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    logger.info("Запуск программы: out_dir=%s, limit=%s", args.out_dir, args.limit)
    asyncio.run(download_and_process(args.limit, api_key, args.out_dir))
    logger.info("Завершение программы")


if __name__ == "__main__":
    main()
