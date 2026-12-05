"""Command line: ketab-ocr line1.png line2.png"""
import argparse

from . import __version__
from .ocr import DEFAULT_VERSION, KetabOCR


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ketab-ocr", description="Read printed Persian text line images.")
    parser.add_argument("images", nargs="+", help="images of single text lines")
    parser.add_argument("--version", default=DEFAULT_VERSION, help=f"model version (default: {DEFAULT_VERSION})")
    parser.add_argument("--model", help="path to a local .onnx model instead of downloading one")
    parser.add_argument("--no-crop", action="store_true", help="do not cut oversized blank margins")
    parser.add_argument("-V", action="version", version=f"ketab-ocr {__version__}")
    args = parser.parse_args(argv)

    ocr = KetabOCR(args.model) if args.model else KetabOCR.from_hub(args.version)
    texts = ocr.read_many(args.images, crop=not args.no_crop)
    for path, text in zip(args.images, texts):
        print(text if len(args.images) == 1 else f"{path}\t{text}")


if __name__ == "__main__":
    main()
