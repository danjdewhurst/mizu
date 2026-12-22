"""Pack the rendered lily cells into WebP atlases.

Run: python3 blender/lilies_pack.py WORK_DIR OUT_DIR. Needs Pillow and numpy.
"""

import io
import os
import sys

import numpy as np
from PIL import Image

LAYOUT = {'a': (0, 0, 1024), 'b': (1024, 0, 1024)}
LAYOUT.update({str(i + 1): (512 * (i % 4), 1024 + 512 * (i // 4), 512) for i in range(8)})


def spread(px):
    """Fill clear texels with nearby plant colour. Mipmaps then show no dark fringe."""
    a = px[..., 3:] / 255.0
    trust = np.clip((a - 0.35) / 0.5, 0, 1)
    levels = [(px[..., :3] * trust, trust)]
    while min(levels[-1][0].shape[:2]) > 1:
        c, w = levels[-1]
        h, v = c.shape[0] // 2, c.shape[1] // 2
        levels.append(tuple(x.reshape(h, 2, v, 2, -1).mean((1, 3)) for x in (c, w)))
    out = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)
    for c, w in levels[-2::-1]:
        up = np.asarray([np.asarray(Image.fromarray(out[..., k].astype(np.float32)).resize(c.shape[1::-1], Image.BILINEAR))
                         for k in range(3)]).transpose(1, 2, 0)
        t = np.clip(w * 4, 0, 1)
        out = up * (1 - t) + c / np.maximum(w, 1e-6) * t
    keep = np.clip((a - 0.1) / 0.6, 0, 1)
    rgb = px[..., :3] * keep + out * (1 - keep)
    return np.concatenate([np.clip(rgb + 0.5, 0, 255), px[..., 3:]], -1).astype(np.uint8)


def load(path, size, margin=10):
    im = Image.open(path).convert('RGBA')
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    px = np.asarray(im).astype(np.float32)
    px[..., 3] = np.where(px[..., 3] < 3, 0, px[..., 3])
    box = Image.fromarray(px[..., 3].astype(np.uint8)).getbbox()
    gaps = (box[0], box[1], size[0] - box[2], size[1] - box[3])
    if min(gaps) < margin:
        raise SystemExit('%s leaves a margin of %s px.' % (path, gaps))
    return px


def moonlit(px):
    """The eye sees less colour at night. Cool the greys a little."""
    grey = px[..., :3] @ np.array([0.25, 0.65, 0.10], np.float32)
    cool = grey[..., None] * np.array([0.93, 1.0, 1.10], np.float32)
    px[..., :3] = 0.74 * px[..., :3] + 0.26 * cool
    return px


def save(px, path, budget, best=92):
    """Use the highest quality that fits the budget in kilobytes."""
    im = Image.fromarray(px, 'RGBA')
    for q in range(best, 40, -2):
        buf = io.BytesIO()
        im.save(buf, 'WEBP', quality=q, alpha_quality=90, method=6, exact=True)
        if buf.tell() <= budget * 1024:
            break
    with open(path, 'wb') as f:
        f.write(buf.getvalue())
    print('%s: quality %d, %d KB' % (path, q, buf.tell() // 1024))


def main(work, out):
    for mode, name in (('day', 'lilies.webp'), ('night', 'lilies-night.webp')):
        paths = {k: os.path.join(work, '%s-%s.png' % (k, mode)) for k in LAYOUT}
        if not all(map(os.path.exists, paths.values())):
            print('Skip %s. Some cells are missing.' % name)
            continue
        sheet = np.zeros((2048, 2048, 4), np.uint8)
        for k, (x, y, s) in LAYOUT.items():
            cell = load(paths[k], (s, s))
            sheet[y:y + s, x:x + s] = spread(moonlit(cell) if mode == 'night' else cell)
        save(sheet, os.path.join(out, name), 700)
    path = os.path.join(work, 'bits-day.png')
    if os.path.exists(path):
        im = np.asarray(Image.open(path).convert('RGBA').resize((512, 256), Image.LANCZOS)).astype(np.float32)
        sheet = np.zeros((256, 512, 4), np.uint8)
        for i in range(8):
            y, x = 128 * (i // 4), 128 * (i % 4)
            sheet[y:y + 128, x:x + 128] = spread(im[y:y + 128, x:x + 128])
        save(sheet, os.path.join(out, 'bits.webp'), 60, 96)


if __name__ == '__main__':
    main(*sys.argv[1:3])
