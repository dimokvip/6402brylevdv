import os
import time
import asyncio
import aiohttp
import aiofiles
import numpy as np
import cv2
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import List, Tuple
from .image_processing import ImageProcessing


def timeit(fn):
    async def wrapper(*args, **kwargs):
        pid = os.getpid()
        start = time.time()
        print(f"[TIMER][PID {pid}] {fn.__name__} started")
        result = await fn(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[TIMER][PID {pid}] {fn.__name__} took {elapsed:.3f}s")
        return result
    return wrapper


API_BASE = "https://api.thecatapi.com/v1"


@timeit
async def fetch_cats(limit: int, api_key: str | None) -> List[Tuple[int, str, str]]:
    headers = {}
    if api_key:
        headers["x-api-key"] = api_key

    async with aiohttp.ClientSession(headers=headers) as session:
        async with session.get(
            f"{API_BASE}/images/search",
            params={"has_breeds": 1, "limit": limit, "mime_types": "jpg,png"},
        ) as resp:
            data = await resp.json()

    cats = []
    for i, item in enumerate(data, start=1):
        url = item["url"]
        breed = (item.get("breeds", []) or [{"name": "unknown"}])[0]["name"]
        cats.append((i, url, breed))
    return cats


def process_image(idx: int, img_bytes: bytes) -> np.ndarray:
    pid = os.getpid()
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    ip = ImageProcessing()
    edges = ip.edge_detection_manual(rgb, 30)
    print(f"[PROC][PID {pid}] {idx} обработано в подпроцессе")
    return edges


@timeit
async def download_and_process(limit: int, api_key: str, out_dir: str):
    cats = await fetch_cats(limit, api_key)
    os.makedirs(out_dir, exist_ok=True)

    loop = asyncio.get_running_loop()
    proc = ProcessPoolExecutor()
    #proc = ThreadPoolExecutor()
    pid = os.getpid()
    print(f"[ASYNC][PID {pid}] Начало загрузки и обработки...")

    async with aiohttp.ClientSession() as session:
        tasks = []

        for idx, url, breed in cats:
            async def handle(idx=idx, url=url, breed=breed):
                async with session.get(url, timeout=60) as resp:
                    img_bytes = await resp.read()
                print(f"[DL][PID {pid}] {idx} скачано, отправляю на обработку...")

                edges = await loop.run_in_executor(proc, process_image, idx, img_bytes)
                print(type(edges))

                breed_clean = breed.replace(" ", "_")
                ext = os.path.splitext(url)[1] or ".jpg"
                orig_path = os.path.join(out_dir, f"{idx}_{breed_clean}_original{ext}")
                async with aiofiles.open(orig_path, "wb") as f:
                    await f.write(img_bytes)

                def _encode_png(arr: np.ndarray) -> bytes:
                    ok, buf = cv2.imencode(".png", arr)
                    return buf.tobytes() if ok else b""

                png_bytes = await loop.run_in_executor(None, _encode_png, edges)
                print(type(png_bytes))
                edge_path = os.path.join(out_dir, f"{idx}_{breed_clean}_edges.png")
                async with aiofiles.open(edge_path, "wb") as f:
                    await f.write(png_bytes)

                print(f"[SAVE][PID {pid}] {idx} ({breed}) оригинал и edges сохранены.")
                return png_bytes

            tasks.append(handle())

        #a = await asyncio.gather(*tasks)
        for i in asyncio.as_completed(tasks):
            type(await i)

    proc.shutdown()
    print(f"[DONE][PID {pid}] Все изображения загружены и обработаны.")
