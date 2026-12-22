"""Build the koi for the pond: one mesh, four colour maps and one relief map.

Run from any directory:

    blender -b --factory-startup -P blender/koi.py
    blender -b --factory-startup -P blender/koi_check.py -- OUT_DIR

The script needs no downloaded assets. It calls the system python3 with Pillow
to write WebP files. Pillow can keep the colour under clear texels, so the lossy
format adds no fringe at the fin edges.

The painter works at 2048 pixels. The longest koi covers about 570 pixels on
screen, so the files hold half of that size and save three quarters of the memory.

Options after "--":
    --draft        paint at final size without supersampling
    --mesh-only    write koi.bin and keep the textures
    --fish LIST    paint only these varieties
"""

import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

import koi_mesh
import koi_paint

ART = os.path.join(os.path.dirname(HERE), "public", "art")

ENCODE = """
import sys
from PIL import Image
raw, mode, out, quality, alpha = sys.argv[1:]
image = Image.frombytes(mode, (1024, 512), open(raw, "rb").read())
image.save(out, "WEBP", quality=int(quality), alpha_quality=int(alpha), method=6, exact=True)
"""


# Use the system Python, not the one inside Blender.
ENV = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}


def encode(pixels, name, quality, alpha=80):
    path = os.path.join(ART, name)
    h, w = pixels.shape[0] // 2, pixels.shape[1] // 2
    pixels = pixels.reshape(h, 2, w, 2, -1).mean((1, 3)).round().astype("uint8").squeeze()
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as raw:
        raw.write(pixels.tobytes())
    try:
        mode = "RGBA" if pixels.ndim == 3 else "L"
        subprocess.run(["python3", "-c", ENCODE, raw.name, mode, path, str(quality), str(alpha)], check=True, env=ENV)
    finally:
        os.unlink(raw.name)
    print(name, os.path.getsize(path), "bytes")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--draft", action="store_true")
    args.add_argument("--mesh-only", action="store_true")
    args.add_argument("--fish", default="kohaku,ogon,sanke,tancho")
    args = args.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

    if not args.mesh_only:
        # Stop before the long work when Pillow is missing.
        subprocess.run(["python3", "-c", "import PIL"], check=True, env=ENV)
    mesh = koi_mesh.build()
    koi_mesh.bake_occlusion(mesh)
    path = os.path.join(ART, "koi.bin")
    vertices, indices = koi_mesh.write(mesh, path)
    print("koi.bin", os.path.getsize(path), "bytes,", vertices, "vertices,", indices, "indices")
    if args.mesh_only:
        return
    maps = koi_paint.paint(1 if args.draft else 2, args.fish.split(","))
    encode(maps.pop("detail"), "koi-detail.webp", 90)
    for name, pixels in maps.items():
        encode(pixels, f"koi-{name}.webp", 87)


main()
