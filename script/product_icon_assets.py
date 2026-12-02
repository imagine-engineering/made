"""Raster export operations shared by Copper and Groovy."""

import base64
from collections import deque
import io
import struct

from PIL import Image


def png_bytes(image):
    stream = io.BytesIO()
    image.save(stream, "PNG", optimize=False, compress_level=9)
    return stream.getvalue()


def svg(image, title):
    encoded = base64.b64encode(png_bytes(image)).decode()
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" '
        'viewBox="0 0 1024 1024">\n'
        f'  <title>{title}</title>\n'
        '  <image width="1024" height="1024" '
        f'href="data:image/png;base64,{encoded}"/>\n</svg>\n'
    ).encode()


def connected_region(mask, seed):
    width, height = mask.size
    values = mask.tobytes()
    selected = bytearray(len(values))
    start = seed[1] * width + seed[0]
    if not values[start]:
        raise RuntimeError("Artwork mask seed is outside the expected region")
    selected[start] = 255
    pending = deque([start])
    while pending:
        current = pending.popleft()
        column, row = current % width, current // width
        for neighbor in (
            current - 1 if column else -1,
            current + 1 if column + 1 < width else -1,
            current - width if row else -1,
            current + width if row + 1 < height else -1,
        ):
            if neighbor >= 0 and values[neighbor] and not selected[neighbor]:
                selected[neighbor] = 255
                pending.append(neighbor)
    return Image.frombytes("L", mask.size, bytes(selected))


def native_icon_containers(applications, result):
    sizes = sorted(applications)
    icon = io.BytesIO()
    applications[256].save(
        icon, "ICO", sizes=[(size, size) for size in sizes if size <= 256],
        append_images=[applications[size] for size in sizes if size < 256],
    )
    result["app-icon.ico"] = icon.getvalue()
    # Explicit PNG representations avoid an ICNS writer silently resampling the
    # already size-specific exports. icp4 also supplies the native 16px slot.
    chunks = []
    for kind, size in ((b"icp4", 16), (b"icp5", 32), (b"icp6", 64),
                       (b"ic07", 128), (b"ic08", 256), (b"ic09", 512),
                       (b"ic10", 1024), (b"ic11", 32), (b"ic12", 64),
                       (b"ic13", 256), (b"ic14", 512)):
        contents = result[f"icons/app-icon-{size}.png"]
        chunks.append(kind + struct.pack(">I", len(contents) + 8) + contents)
    contents = b"".join(chunks)
    result["app-icon.icns"] = b"icns" + struct.pack(">I", len(contents) + 8) + contents
