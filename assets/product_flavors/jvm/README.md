# Groovy artwork

`source/groovy-mascot-tile-original.png` is the 1254 × 1254 PNG created
from scratch and supplied by Ahmad Vegah on 2026-12-01 for Groovy's
app icon and public release. The creator confirmed permission to use it
without external credit and confirmed that it uses no third-party source
asset. The original is retained byte for byte.

Source SHA-256
`2e9e94416fa0a04a4584b364f1307fe1835f4852026c7d0d5e26d130ebfdde12`.

Regenerate and verify with Python 3 and Pillow 12.3.0:

```sh
python3 script/generate-groovy-icons.py
python3 script/generate-groovy-icons.py --check
```

The export removes the dark background connected to the outer corner and
keeps the blue tile and its interior opaque. A square crop and a single
alpha-aware Lanczos resize produce each PNG size. The ICO and ICNS store the
corresponding size-specific PNGs. The SVG wraps the 1024 px raster. The
export manifest records the crop, generator version and SHA-256 of each file.

About, onboarding and Welcome use the shared in-app product image.
The Windows editor and installer use the ICO. The Linux window uses the
256 px PNG and the desktop entry points to the archive's hicolor images.
macOS uses the ICNS for the app and its document type.
