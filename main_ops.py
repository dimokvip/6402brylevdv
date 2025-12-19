import argparse
import os
from dotenv import load_dotenv

from implementation.cat_processor import CatImageProcessor, CatImage


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Проверка перегрузок"
    )
    parser.add_argument("out_dir", help="Папка, куда сохранить sum.png и diff.png")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    api_key = os.getenv("API_KEY", "")
    processor = CatImageProcessor(api_key=api_key)

    cats = processor.fetch_images(limit=2)

    a, b = cats[0], cats[1]

    a_orig_path = os.path.join(args.out_dir, f"1_{a.breed}_original.png")
    b_orig_path = os.path.join(args.out_dir, f"2_{b.breed}_original.png")
    CatImageProcessor._save_png(a.image_rgb, a_orig_path)
    CatImageProcessor._save_png(b.image_rgb, b_orig_path)

    s = a + b
    d = a - b

    sum_path = os.path.join(args.out_dir, "sum.png")
    diff_path = os.path.join(args.out_dir, "diff.png")
    CatImageProcessor._save_png(s.image_rgb, sum_path)
    CatImageProcessor._save_png(d.image_rgb, diff_path)

    print(a)
    print(b)
    print(f"[OK] Сохранено: {sum_path}, {diff_path}")


if __name__ == "__main__":
    main()
