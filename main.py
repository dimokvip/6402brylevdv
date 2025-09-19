"""
main.py

Пример лабораторной работы по курсу "Технологии программирования на Python".

Модуль предназначен для демонстрации работы с обработкой изображений с помощью библиотеки OpenCV.
Реализован консольный интерфейс для применения различных методов обработки к изображению:
- обнаружение границ (edges)
- обнаружение углов (corners)
- обнаружение окружностей (circles)

Запуск:
    python main.py <метод> <путь_к_изображению> [-o путь_для_сохранения]

Аргументы:
    метод: edges | corners | circles
    путь_к_изображению: путь к входному изображению
    -o, --output: путь для сохранения результата (по умолчанию: <имя_входного_файла>_result.png)

Пример:
    python main.py edges input.jpg
    python main.py corners input.jpg -o corners_result.png

Автор: [Ваше имя]
"""

import argparse

import os

import cv2

from implementation import ImageProcessing

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Обработка изображения с помощью методов ImageProcessing (OpenCV).",
    )
    parser.add_argument(
        "method",
        choices=[
            "edges",
            "edges_c",
            "corners",
            "corners_c",
            "circles",
            "gamma",
            "gamma_c",
            "convolution",
            "convolution_c",
            "grayscale",
            "grayscale_c"
        ],
        help="Метод обработки: edges, corners, circles",
    )
    parser.add_argument(
        "input",
        help="Путь к входному изображению",
    )
    parser.add_argument(
        "-o", "--output",
        help="Путь для сохранения результата (по умолчанию: <input>_result.png)",
    )

    args = parser.parse_args()

    # Загрузка изображения
    image = cv2.imread(args.input)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {args.input}")
        return

    processor = ImageProcessing()

    # Выбор метода
    if args.method == "edges":
        result = processor.edge_detection(image)
    elif args.method == "corners":
        result = processor.corner_detection(image)
    elif args.method == "circles":
        result = processor.circle_detection(image)
    elif args.method == "gamma":
        result = processor._gamma_correction(image, 0.1)
    elif args.method == "gamma_c":
        result = processor._gamma_correction_custom(image, 5)
    elif args.method == "convolution":
        result = processor._convolution(image)
    elif args.method == "convolution_c":
        result = processor._convolution_custom(image)
    elif args.method == "grayscale":
        result = processor._rgb_to_grayscale(image)
    elif args.method == "grayscale_c":
        result = processor._rgb_to_grayscale_custom(image)
    elif args.method == "edges_c":
        result = processor.edge_detection_custom(image, 110)
    elif args.method == "corners_c":
        result = processor.corner_detection_custom(image)
    else:
        print("Ошибка: неизвестный метод")
        return

    # Определение пути для сохранения
    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(args.input)
        output_path = f"{base}_result.png"

    # Сохранение результата
    cv2.imwrite(output_path, result)
    print(f"Результат сохранён в {output_path}")


if __name__ == "__main__":
    main()
