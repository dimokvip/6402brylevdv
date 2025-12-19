import asyncio
import os
import argparse
from dotenv import load_dotenv
from implementation.cat_processor_async import download_and_process


def main():
    load_dotenv()
    api_key = os.getenv("API_KEY", "")

    parser = argparse.ArgumentParser(description="ЛР4")
    parser.add_argument("out_dir", help="Папка для сохранения результатов")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    asyncio.run(download_and_process(args.limit, api_key, args.out_dir))


if __name__ == "__main__":
    main()
