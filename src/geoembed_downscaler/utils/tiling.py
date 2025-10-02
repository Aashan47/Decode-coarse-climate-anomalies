
import numpy as np

def gen_tiles(H, W, tile, overlap):
    step = tile - 2*overlap
    ys = list(range(0, max(1, H - tile + 1), max(1, step)))
    xs = list(range(0, max(1, W - tile + 1), max(1, step)))
    if ys[-1] != H - tile:
        ys.append(max(0, H - tile))
    if xs[-1] != W - tile:
        xs.append(max(0, W - tile))
    for y in ys:
        for x in xs:
            yield y, x

def stitch(out, counts, y, x, patch, overlap):
    H, W = out.shape[-2:]
    yy = slice(y, min(y+patch.shape[-2], H))
    xx = slice(x, min(x+patch.shape[-1], W))
    out[..., yy, xx] += patch[..., :yy.stop-yy.start, :xx.stop-xx.start]
    counts[..., yy, xx] += 1
    return out, counts
