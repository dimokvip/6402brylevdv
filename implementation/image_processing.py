"""
Модуль image_processing.py

Реализация интерфейса IImageProcessing с использованием библиотеки OpenCV.

Содержит класс ImageProcessing, предоставляющий методы для обработки изображений:
- свёртка изображения с ядром
- преобразование RGB-изображения в оттенки серого
- гамма-коррекция
- обнаружение границ (оператор Кэнни)
- обнаружение углов (алгоритм Харриса)
- обнаружение окружностей (метод пока не реализован)

Модуль предназначен для учебных целей (лабораторная работа по курсу "Технологии программирования на Python").
"""
import time

import cv2

import interfaces

import numpy as np


class ImageProcessing(interfaces.IImageProcessing):
    """
    Реализация интерфейса IImageProcessing с использованием библиотеки OpenCV.

    Предоставляет методы для обработки изображений, включая свёртку, преобразование
    в оттенки серого, гамма-коррекцию, а также обнаружение границ, углов и окружностей.

    Методы:
        _convolution(image, kernel): Выполняет свёртку изображения с ядром.
        _rgb_to_grayscale(image): Преобразует RGB-изображение в оттенки серого.
        _gamma_correction(image, gamma): Применяет гамма-коррекцию.
        edge_detection(image): Обнаруживает границы (Canny).
        corner_detection(image): Обнаруживает углы (Harris).
        circle_detection(image): Обнаруживает окружности (HoughCircles).
    """

    def _convolution(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        Использует функцию cv2.filter2D для применения ядра к изображению.

        Args:
            image (np.ndarray): Входное изображение (может быть цветным или чёрно-белым).
            kernel (np.ndarray): Ядро свёртки (матрица).

        Returns:
            np.ndarray: Изображение после применения свёртки.

        etime = time.time()
        m, n = kernel.shape

        if (m == n):

            y, x = image.shape[0], image.shape[1]
            y = y - m + 1
            x = x - m + 1
            new_image = np.zeros((y, x))
            for i in range(y):
                for j in range(x):
                    new_image[i][j] = np.sum(image[i:i + m, j:j + m] * kernel) - 1
        etime = time.time() - etime
        print(f"функция сработала за {etime} секунд.")
        return new_image
        """
        etime = time.time()
        kernel = np.array(kernel, dtype=np.float32)
        kx, ky = kernel.shape
        padix, padiy = kx // 2, ky // 2

        if image.ndim == 2:
            padded = np.pad(image.astype(np.float32), ((padix, padix), (padiy, padiy)), mode='reflect')
            result = np.zeros_like(image, dtype=np.float32)
            y, x = result.shape
            for i in range(y):
                for j in range(x):
                    result[i, j] = np.sum(padded[i:i + kx, j:j + ky] * kernel)
        elif image.ndim == 3:
            y, x, c = image.shape
            result = np.zeros((y, x, c), dtype=np.float32)
            for l in range(c):
                padded = np.pad(image[..., l].astype(np.float32), ((padix, padix), (padiy, padiy)), mode='reflect')
                for i in range(y):
                    for j in range(x):
                        result[i, j, l] = np.sum(padded[i:i + kx, j:j + ky] * kernel)
        etime = time.time() - etime
        print(f"Функция _convolution сработала за {etime:.3f} секунд.")
        return result
        # return cv2.filter2D(image, -1, kernel)

    def _rgb_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Использует функцию cv2.cvtColor для преобразования цветного изображения
        в чёрно-белое.

        Args:
            image (np.ndarray): Входное RGB-изображение.

        Returns:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """


        etime = time.time()
        y, x = image.shape[:2]
        gray = np.zeros((y, x), dtype=np.float32)
        for i in range(y):
            for j in range(x):
                gray[i, j] = 0.2989 * image[i, j, 0] + 0.5870 * image[i, j, 1] + 0.1140 * image[i, j, 2]

        etime = time.time() - etime
        print(f"Функция _rgb_to_grayscale сработала за {etime:.3f} секунд.")
        return gray

        # return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    def _gamma_correction(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Применяет гамма-коррекцию к изображению.

        Коррекция осуществляется с помощью таблицы преобразования значений пикселей.

        Args:
            image (np.ndarray): Входное изображение.
            gamma (float): Коэффициент гамма-коррекции (>0).

        Returns:
            np.ndarray: Изображение после гамма-коррекции.
        """
        inv_gamma = 1.0 / gamma
        etime = time.time()
        y, x = image.shape[0], image.shape[1]
        for i in range(y):
            for j in range(x):
                image[i][j] = 255 * (image[i][j] / 255) ** inv_gamma
        etime = time.time() - etime
        print(f"функция _gamma_correction сработала за {etime} секунд.")
        return image

        """
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255
                          for i in range(256)]).astype("uint8")
        return cv2.LUT(image, table)
        """

    def edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение границ на изображении.

        Использует оператор Кэнни (cv2.Canny) для выделения границ.
        Предварительно изображение преобразуется в оттенки серого.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Одноканальное изображение с выделенными границами.
        """
        etime = time.time()
        gray = self._rgb_to_grayscale(image)
        Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
        Gx = self._convolution(gray, Kx)
        Gy = self._convolution(gray, Ky)
        G = np.hypot(Gx, Gy)
        G = G / G.max() * 255
        edges = (G > 40).astype(np.uint8) * 255
        etime = time.time() - etime
        print(f"функция edge_detection сработала за {etime} секунд.")
        return edges

        """ gray = self._rgb_to_grayscale(image)
        edges = cv2.Canny(gray, 100, 200)
        return edges"""


    def corner_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение углов на изображении.

        Использует алгоритм Харриса (cv2.cornerHarris) для поиска углов.
        Углы выделяются красным цветом на копии исходного изображения.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Изображение с выделенными углами (красные точки).

        """
        etime = time.time()
        gray = self._rgb_to_grayscale(image)
        Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
        Ix = self._convolution(gray, Kx)
        Iy = self._convolution(gray, Ky)
        Ix2 = Ix * Ix
        Iy2 = Iy * Iy
        Ixy = Ix * Iy
        window_size = 7
        kernel = np.ones((window_size, window_size), dtype=np.float32)
        Sxx = self._convolution(Ix2, kernel)
        Syy = self._convolution(Iy2, kernel)
        Sxy = self._convolution(Ixy, kernel)
        k = 0.04
        det = (Sxx * Syy) - (Sxy ** 2)
        trace = Sxx + Syy
        R = det - k * (trace ** 2)
        Rmin, Rmax = R.min(), R.max()
        R_norm = (R - Rmin) / (Rmax - Rmin + 1e-12)
        pct = 99.0
        thr = np.percentile(R_norm, pct)
        cand = np.argwhere(R_norm >= thr)
        nms_off = 1
        peaks = []
        H, W = R_norm.shape
        for (y, x) in cand:
            y, x = int(y), int(x)
            y0, y1 = max(0, y - nms_off), min(H, y + nms_off + 1)
            x0, x1 = max(0, x - nms_off), min(W, x + nms_off + 1)
            if R_norm[y, x] >= R_norm[y0:y1, x0:x1].max():
                peaks.append((y, x, R_norm[y, x]))
        peaks = sorted(peaks, key=lambda t: t[2], reverse=True)
        min_distance = max(10, min(H, W) // 20)
        taken_mask = np.zeros_like(R_norm, dtype=bool)
        selected = []
        for (y, x, score) in peaks:
            if not taken_mask[y, x]:
                selected.append((y, x, score))
                y0 = max(0, y - min_distance);
                y1 = min(H, y + min_distance + 1)
                x0 = max(0, x - min_distance);
                x1 = min(W, x + min_distance + 1)
                taken_mask[y0:y1, x0:x1] = True
        result = image.copy()
        if result.ndim == 2:
            result = np.stack([result] * 3, axis=-1)
        for (y, x, _) in selected:
            r = 3
            y0 = max(0, y - r)
            y1 = min(result.shape[0], y + r + 1)
            x0 = max(0, x - r)
            x1 = min(result.shape[1], x + r + 1)
            result[y0:y1, x0:x1] = [255, 0, 0]

        etime = time.time() - etime
        print(f"функция _corner_detection сработала за {etime} секунд.")
        return result
    """

        gray = self._rgb_to_grayscale(image)
        gray = gray.astype(np.uint8)
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        dst = cv2.dilate(dst, None)
        result = image.copy()
        result[dst > 0.01 * dst.max()] = [255, 0, 0]
        return result
        """


    def circle_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение окружностей на изображении.

        Использует преобразование Хафа (cv2.HoughCircles) для поиска окружностей.
        Найденные окружности выделяются зелёным цветом, центры — красным.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Изображение с выделенными окружностями.
        """
        raise NotImplementedError("Метод обнаружения окружностей пока не реализован.")
