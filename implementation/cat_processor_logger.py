import os
import time
import asyncio
import aiohttp
import aiofiles
import numpy as np
import cv2
from concurrent.futures import ProcessPoolExecutor

from .image_processing import ImageProcessing
from .logging_config import get_logger

logger = get_logger(__name__)
API_BASE = "https://api.thecatapi.com/v1"


def timeit(fn):
    async def wrapper(*args, **kwargs):
        pid = os.getpid()
        start = time.time()
        logger.info("[TIMER][PID %s] %s started", pid, fn.__name__)
        try:
            result = await fn(*args, **kwargs)
        except Exception:
            logger.exception("[TIMER][PID %s] %s raised an exception", pid, fn.__name__)
            raise
        elapsed = time.time() - start
        logger.info("[TIMER][PID %s] %s took %.3fs", pid, fn.__name__, elapsed)
        return result
    return wrapper


@timeit
async def fetch_cats(limit: int, api_key: str | None):
    headers = {}
    if api_key:
        headers["x-api-key"] = api_key

    logger.debug("Запрос к Cat API: limit=%s", limit)

    async with aiohttp.ClientSession(headers=headers) as session:
        async with session.get(
            f"{API_BASE}/images/search",
            params={"has_breeds": 1, "limit": limit, "mime_types": "jpg,png"},
        ) as resp:
            text = await resp.text()
            logger.debug("Cat API status=%s, body=%s", resp.status, text[:300])
            resp.raise_for_status()

            import json
            try:
                data = json.loads(text)
            except Exception:
                logger.exception("Не удалось распарсить JSON от Cat API")
                return []

    logger.debug(
        "Тип ответа: %s, длина: %s",
        type(data),
        len(data) if isinstance(data, list) else "n/a"
    )

    cats = []
    if not isinstance(data, list):
        logger.error("Ожидали список от Cat API, получили: %r", data)
        return []

    for i, item in enumerate(data, start=1):
        url = item["url"]
        breed = (item.get("breeds", []) or [{"name": "unknown"}])[0]["name"]
        cats.append((i, url, breed))

    logger.debug("Получено %s записей о котах", len(cats))
    return cats


def process_image(idx: int, img_bytes: bytes) -> np.ndarray:
    pid = os.getpid()
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        logger.error("[PROC][PID %s] Не удалось декодировать изображение %s", pid, idx)
        raise ValueError("Не удалось декодировать изображение")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    ip = ImageProcessing()
    edges = ip.edge_detection_manual(rgb, 30)
    logger.info("[PROC][PID %s] %s обработано в подпроцессе", pid, idx)
    return edges


@timeit
async def download_and_process(limit: int, api_key: str, out_dir: str):
    cats = await fetch_cats(limit, api_key)
    os.makedirs(out_dir, exist_ok=True)

    loop = asyncio.get_running_loop()
    proc = ProcessPoolExecutor()
    pid = os.getpid()
    logger.info("[ASYNC][PID %s] Начало загрузки и обработки...", pid)

    async with aiohttp.ClientSession() as session:
        tasks = []

        for idx, url, breed in cats:
            async def handle(idx=idx, url=url, breed=breed):
                logger.debug("[DL][PID %s] start download idx=%s url=%s", pid, idx, url)
                async with session.get(url, timeout=60) as resp:
                    resp.raise_for_status()
                    img_bytes = await resp.read()
                logger.info("[DL][PID %s] %s скачано, отправляю на обработку...", pid, idx)

                edges = await loop.run_in_executor(proc, process_image, idx, img_bytes)

                breed_clean = breed.replace(" ", "_")
                ext = os.path.splitext(url)[1] or ".jpg"
                orig_path = os.path.join(out_dir, f"{idx}_{breed_clean}_original{ext}")
                async with aiofiles.open(orig_path, "wb") as f:
                    await f.write(img_bytes)

                def _encode_png(arr: np.ndarray) -> bytes:
                    ok, buf = cv2.imencode(".png", arr)
                    if not ok:
                        logger.error("Не удалось закодировать edges для idx=%s в PNG", idx)
                        return b""
                    return buf.tobytes()

                png_bytes = await loop.run_in_executor(None, _encode_png, edges)
                edge_path = os.path.join(out_dir, f"{idx}_{breed_clean}_edges.png")
                async with aiofiles.open(edge_path, "wb") as f:
                    await f.write(png_bytes)

                logger.info(
                    "[SAVE][PID %s] %s (%s) оригинал и edges сохранены.",
                    pid,
                    idx,
                    breed,
                )
                return png_bytes

            tasks.append(handle())

        for coro in asyncio.as_completed(tasks):
            await coro

    proc.shutdown()
    logger.info("[DONE][PID %s] Все изображения загружены и обработаны.", pid)
