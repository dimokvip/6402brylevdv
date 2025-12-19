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
        """
        return cv2.filter2D(image, -1, kernel)

    def convolution_manual(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """
        Выполняет свёртку изображения с заданным ядром.

        Args:
            image (np.ndarray): Входное изображение (может быть цветным или чёрно-белым).
            kernel (np.ndarray): Ядро свёртки (матрица).

        Returns:
            np.ndarray: Изображение после применения свёртки.
        """

        etime = time.time()
        kernel = np.array(kernel, dtype=np.float32)
        kx, ky = kernel.shape
        padix, padiy = kx // 2, ky // 2

        if image.ndim == 2:
            padded = np.pad(image.astype(np.float32), ((padix, padix), (padiy, padiy)), mode='reflect')
            result = np.zeros_like(image, dtype=np.uint8)
            y, x = result.shape
            for i in range(y):
                for j in range(x):
                    result[i, j] = np.sum(padded[i:i + kx, j:j + ky] * kernel)
        elif image.ndim == 3:
            y, x, c = image.shape
            result = np.zeros((y, x, c), dtype=np.uint8)
            for l in range(c):
                padded = np.pad(image[..., l], ((padix, padix), (padiy, padiy)), mode='reflect')
                for i in range(y):
                    for j in range(x):
                        result[i, j, l] = np.sum(padded[i:i + kx, j:j + ky] * kernel)
        etime = time.time() - etime
        print(f"Функция _convolution_manual сработала за {etime:.3f} секунд.")
        return result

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
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    def rgb_to_grayscale_manual(self, image: np.ndarray) -> np.ndarray:
        """
        Преобразует RGB-изображение в оттенки серого.

        Args:
            image (np.ndarray): Входное RGB-изображение.

        Returns:
            np.ndarray: Одноканальное изображение в оттенках серого.
        """
        etime = time.time()
        gray_img = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])
        etime = time.time() - etime
        print(f"Функция _rgb_to_grayscale_manual сработала за {etime:.3f} секунд.")
        return gray_img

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
        table = np.array([(i / 255.0) ** inv_gamma * 255
                          for i in range(256)]).astype("uint8")
        return cv2.LUT(image, table)

    def gamma_correction_manual(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """
        Применяет гамма-коррекцию к изображению.

        Коррекция осуществляется с помощью таблицы преобразования значений пикселей.

        Args:
            image (np.ndarray): Входное изображение.
            gamma (float): Коэффициент гамма-коррекции (>0).

        Returns:
            np.ndarray: Изображение после гамма-коррекции.
        """

        etime = time.time()
        i = np.arange(256)
        normalized = i / 255.0
        inv_gamma = 1.0 / gamma
        corrected = normalized ** inv_gamma
        result = corrected * 255
        table = result.astype(np.uint8)
        output_image = table[image]
        etime = time.time() - etime
        print(f"Функция _gamma_correction_manual сработала за {etime:.3f} секунд.")
        return output_image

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
        gray = self._rgb_to_grayscale(image)
        edges = cv2.Canny(gray, 100, 200)
        return edges

    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    def edge_detection_manual(self, image: np.ndarray, threshold: float) -> np.ndarray:
        """
        Выполняет обнаружение границ на изображении.

        Args:
            image (np.ndarray): Входное изображение (RGB).
            threshold (float): .

        Returns:
            np.ndarray: Одноканальное изображение с выделенными границами.
        """
        etime = time.time()
        gray = self._rgb_to_grayscale(image)
        ix = self._convolution(gray, self.SOBEL_X)
        iy = self._convolution(gray, self.SOBEL_Y)
        mag = np.sqrt(ix.astype(np.float32) ** 2 + iy.astype(np.float32) ** 2)
        mag = (mag > threshold).astype(np.uint8) * 255
        etime = time.time() - etime
        print(f"функция edge_detection_manual сработала за {etime} секунд.")
        return np.clip(mag, 0, 255).astype(np.uint8)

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
        gray = self._rgb_to_grayscale(image)
        gray = np.float32(gray)
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        dst = cv2.dilate(dst, None)
        result = image.copy()
        result[dst > 0.01 * dst.max()] = [0, 0, 255]
        return result

    def corner_detection_manual(self, image: np.ndarray) -> np.ndarray:
        """
        Выполняет обнаружение углов на изображении.

        Использует алгоритм Харриса для поиска углов.
        Углы выделяются красным цветом на копии исходного изображения.

        Args:
            image (np.ndarray): Входное изображение (RGB).

        Returns:
            np.ndarray: Изображение с выделенными углами (красные точки).
        """
        etime = time.time()
        gray = self._rgb_to_grayscale_manual(image).astype(np.float32)
        ix = self._convolution_manual(gray, self.SOBEL_X).astype(np.float32)
        iy = self._convolution_manual(gray, self.SOBEL_Y).astype(np.float32)
        ixx = ix * ix
        ixy = ix * iy
        iyy = iy * iy
        gauss = np.array([[1, 2, 1],
                          [2, 4, 2],
                          [1, 2, 1]], dtype=np.float32) / 16.0

        Sxx = self._convolution_manual(ixx, gauss)
        Sxy = self._convolution_manual(ixy, gauss)
        Syy = self._convolution_manual(iyy, gauss)
        k = 0.005
        det = Sxx * Syy - Sxy ** 2
        trace = Sxx + Syy
        R = det - k * trace ** 2
        R_norm = (R - R.min()) / (R.max() - R.min() + 1e-8)
        corners = R_norm > 0.1
        result = image.copy()
        result[corners] = [0, 0, 255]
        etime = time.time() - etime
        print(f"Функция corner_detection_manual сработала за {etime} секунд.")
        return result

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
