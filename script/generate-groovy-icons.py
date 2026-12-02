#!/usr/bin/env python3
"""Export the supplied Groovy tile using Pillow 12.3.0."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import PIL
from PIL import Image, ImageChops

from product_icon_assets import connected_region, native_icon_containers, png_bytes, svg

ASSETS = Path(__file__).resolve().parents[1] / "assets/product_flavors/jvm"
SOURCE = "source/groovy-mascot-tile-original.png"
SOURCE_HASH = "2e9e94416fa0a04a4584b364f1307fe1835f4852026c7d0d5e26d130ebfdde12"
SIZES = (16, 24, 32, 48, 64, 128, 256, 512, 1024)
CROP = (24, 18, 1230, 1224)


def exports():
    if PIL.__version__ != "12.3.0":
        raise RuntimeError("Use Pillow 12.3.0 for reproducible Groovy exports")
    original = (ASSETS / SOURCE).read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_HASH:
        raise RuntimeError("Original Groovy artwork differs from the supplied image")
    with Image.open(io.BytesIO(original)) as image:
        if image.size != (1254, 1254) or image.mode != "RGB":
            raise RuntimeError("Unexpected original Groovy artwork format")
        source = image.convert("RGBA")
        bright = Image.new("L", image.size)
        bright.putdata([
            255 if max(pixel) >= 45 else 0 for pixel in image.get_flattened_data()
        ])
    # A dark pixel inside the tile belongs to the mascot. Remove only the dark
    # region that connects to the corner of the source image.
    tile = ImageChops.invert(connected_region(ImageChops.invert(bright), (0, 0)))
    if any(tile.getpixel(point) != 0 for point in ((0, 0), (1253, 0), (0, 1253), (1253, 1253))):
        raise RuntimeError("The tile mask retained exterior corners")
    if any(tile.getpixel(point) != 255 for point in ((475, 280), (620, 550), (625, 800))):
        raise RuntimeError("The tile mask removed pixels inside the mascot")
    bounds = tile.getbbox()
    if bounds is None or not (CROP[0] < bounds[0] < bounds[2] < CROP[2]
                              and CROP[1] < bounds[1] < bounds[3] < CROP[3]):
        raise RuntimeError("The crop clips Groovy's tile")
    source.putalpha(tile)
    cropped = source.crop(CROP)
    applications = {
        size: cropped.resize((size, size), Image.Resampling.LANCZOS) for size in SIZES
    }
    result = {
        f"icons/app-icon-{size}.png": png_bytes(image)
        for size, image in applications.items()
    }
    result["app-icon.png"] = result["icons/app-icon-512.png"]
    result["app-icon@2x.png"] = result["icons/app-icon-1024.png"]
    result["app-icon.svg"] = svg(applications[1024], "Groovy")
    native_icon_containers(applications, result)
    manifest = {
        "source": SOURCE,
        "source_sha256": SOURCE_HASH,
        "source_dimensions": list(source.size),
        "application_crop": list(CROP),
        "tile_bounds": list(bounds),
        "mask_method": "remove only the corner-connected dark exterior",
        "resampling": "single-pass alpha-aware Lanczos",
        "pillow_version": PIL.__version__,
        "exports": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in sorted(result.items())
        },
    }
    result["generated-icons.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    for name, data in exports().items():
        destination = ASSETS / name
        if arguments.check:
            if not destination.is_file() or destination.read_bytes() != data:
                raise SystemExit(f"Stale Groovy artwork: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)


if __name__ == "__main__":
    main()
