"""Build the koi for the pond: one mesh, four colour maps and one relief map.

Run from any directory:

    blender -b --factory-startup -P blender/koi.py
    blender -b --factory-startup -P blender/koi_check.py -- OUT_DIR

The script needs no downloaded assets. It calls the system python3 with Pillow
to write WebP files. Pillow can keep the colour under clear texels, so mipmaps
show no fringe at the fin edges.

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
image = Image.frombytes(mode, (2048, 1024), open(raw, "rb").read())
image.save(out, "WEBP", quality=int(quality), alpha_quality=int(alpha), method=6, exact=True)
"""


def encode(pixels, name, quality, alpha=80):
    path = os.path.join(ART, name)
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as raw:
        raw.write(pixels.tobytes())
    try:
        mode = "RGBA" if pixels.ndim == 3 else "L"
        # Use the system Python, not the one inside Blender.
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        subprocess.run(["python3", "-c", ENCODE, raw.name, mode, path, str(quality), str(alpha)], check=True, env=env)
    finally:
        os.unlink(raw.name)
    print(name, os.path.getsize(path), "bytes")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--draft", action="store_true")
    args.add_argument("--mesh-only", action="store_true")
    args.add_argument("--fish", default="kohaku,ogon,sanke,tancho")
    args = args.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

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
