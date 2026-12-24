import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser(prog="temple_helper", description="Подсказчик по храму Ваал (PoE 2)")
    ap.add_argument("--image", help="разобрать готовый скриншот вместо экрана")
    ap.add_argument("--out", default="result.png", help="куда сохранить картинку с подсказками")
    args = ap.parse_args()
    from . import app
    return app.annotate(args.image, args.out) if args.image else app.run_overlay()


if __name__ == "__main__":
    sys.exit(main())
