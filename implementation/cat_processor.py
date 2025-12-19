import os
import time
import requests
import numpy as np
import cv2
from typing import List

from .image_processing import ImageProcessing


def timed(func):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = func(*args, **kwargs)
        print(f"Функция {func.__name__} выполнилась за {(time.perf_counter()-t0):.2f} секунд")
        return res
    return wrapper


class StrField:
    def __init__(self, transform=None):
        self.transform = transform
        self._name = None

    def __set_name__(self, owner, name):
        self._name = "_" + name

    def __get__(self, obj, objtype=None):
        return getattr(obj, self._name)

    def __set__(self, obj, value):
        if self.transform is not None and isinstance(value, str):
            value = self.transform(value)
        setattr(obj, self._name, value)


class NumpyArrayField:
    def __init__(self):
        self._name = None

    def __set_name__(self, owner, name):
        self._name = "_" + name

    def __get__(self, obj, objtype=None):
        return getattr(obj, self._name)

    def __set__(self, obj, value):
        setattr(obj, self._name, np.asarray(value))


class CatImage:
    image_rgb = NumpyArrayField()
    url = StrField()
    breed = StrField(transform=lambda s: s.replace(" ", "_"))

    def __init__(self, image_rgb: np.ndarray, url: str, breed: str):
        self.image_rgb = image_rgb
        self.url = url
        self.breed = breed

    def convolve_manual(self, ip: ImageProcessing, kernel: np.ndarray) -> np.ndarray:
        return ip.convolution_manual(self.image_rgb, kernel)

    def to_grayscale_manual(self, ip: ImageProcessing) -> np.ndarray:
        return ip.rgb_to_grayscale_manual(self.image_rgb)

    def gamma_correction_manual(self, ip: ImageProcessing, gamma: float) -> np.ndarray:
        return ip.gamma_correction_manual(self.image_rgb, gamma)

    def edge_detection_cv(self, ip: ImageProcessing) -> np.ndarray:
        return ip.edge_detection(self.image_rgb)

    def edge_detection_manual(self, ip: ImageProcessing, threshold: float) -> np.ndarray:
        return ip.edge_detection_manual(self.image_rgb, threshold)


    def __add__(self, other: "CatImage") -> "CatImage":
        h, w = self.image_rgb.shape[:2]
        oh, ow = other.image_rgb.shape[:2]
        if (h, w) != (oh, ow):
            inter = cv2.INTER_AREA if (h < oh or w < ow) else cv2.INTER_LINEAR
            other_img = cv2.resize(other.image_rgb, (w, h), interpolation=inter)
        else:
            other_img = other.image_rgb
        out = np.clip(
            self.image_rgb.astype(np.int16) + other_img.astype(np.int16),
            0, 255
        ).astype(np.uint8)
        return CatImage(out, url=f"{self.url}+{other.url}", breed=f"{self.breed}_plus_{other.breed}")

    def __sub__(self, other: "CatImage") -> "CatImage":
        h, w = self.image_rgb.shape[:2]
        oh, ow = other.image_rgb.shape[:2]
        if (h, w) != (oh, ow):
            inter = cv2.INTER_AREA if (h < oh or w < ow) else cv2.INTER_LINEAR
            other_img = cv2.resize(other.image_rgb, (w, h), interpolation=inter)
        else:
            other_img = other.image_rgb

        out = np.clip(
            self.image_rgb.astype(np.int16) - other_img.astype(np.int16),
            0, 255
        ).astype(np.uint8)
        return CatImage(out, url=f"{self.url}-{other.url}", breed=f"{self.breed}_minus_{other.breed}")

    def __str__(self) -> str:
        h, w = self.image_rgb.shape[:2]
        return f"CatImage(breed={self.breed}, size={w}x{h}, url={self.url})"


class CatImageProcessor:
    _BASE_URL = "https://api.thecatapi.com/v1/images/search"

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._session = requests.Session()
        self._ip = ImageProcessing()

    @property
    def api_key(self) -> str:
        return self._api_key

    @property
    def base_url(self) -> str:
        return self._BASE_URL

    @timed
    def fetch_images(self, limit: int = 1) -> List[CatImage]:
        headers = {"x-api-key": self._api_key} if self._api_key else {}
        params = {"limit": int(limit), "has_breeds": 1}
        data = self._session.get(self._BASE_URL, headers=headers, params=params, timeout=30).json()

        images: List[CatImage] = []
        for item in data:
            url = item["url"]
            breed = (item.get("breeds", []) or [{"name": "unknown"}])[0]["name"]
            img_bytes = self._session.get(url, timeout=30).content
            arr = np.frombuffer(img_bytes, np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            images.append(CatImage(rgb, url, breed))
        return images

    @timed
    def process_and_save(self, images: List[CatImage], out_dir: str, threshold: float = 100.0) -> None:
        os.makedirs(out_dir, exist_ok=True)
        for idx, ci in enumerate(images, 1):
            prefix = f"{idx}_{ci.breed}"
            self._save_png(ci.image_rgb, os.path.join(out_dir, f"{prefix}_original.png"))
            self._save_png(ci.edge_detection_cv(self._ip), os.path.join(out_dir, f"{prefix}_edges_cv.png"))
            self._save_png(ci.edge_detection_manual(self._ip, threshold), os.path.join(out_dir, f"{prefix}_edges_manual.png"))
            print(f"[SAVE] {prefix}: original / edges_cv / edges_manual")

    @staticmethod
    def _save_png(image: np.ndarray, path: str) -> None:
        if image.ndim == 3 and image.shape[2] == 3:
            cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(path, image)
