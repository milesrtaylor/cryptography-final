from __future__ import annotations
import argparse
import cv2
import json
import numpy as np
import os
import pywt
from scipy.fft import dctn, irfft2, rfft2
import sys

from watermark import (BS, K_VARIANTS, NBITS, NCELL, TILE, Keys, blocks,
                        canvas, cells, material, project)


# STEP 2: synchronization (find translation using the keyed template)
def highpass(y: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Remove smooth image content so the fine-grained template stands out."""
    return y - cv2.GaussianBlur(y, (0, 0), sigma)


def fold(y: np.ndarray) -> np.ndarray:
    """Average an image into a single TILE x TILE periodic tile.

    Pixel (i, j) contributes to tile cell (i % TILE, j % TILE). Image content
    averages toward zero (after high-pass); the repeating template adds up.
    """
    H, W = y.shape
    Hp, Wp = -(-H // TILE) * TILE, -(-W // TILE) * TILE
    acc = np.zeros((Hp, Wp), np.float64)
    cnt = np.zeros((Hp, Wp), np.float64)
    acc[:H, :W], cnt[:H, :W] = y, 1.0
    s = acc.reshape(Hp // TILE, TILE, Wp // TILE, TILE).sum((0, 2))
    c = cnt.reshape(Hp // TILE, TILE, Wp // TILE, TILE).sum((0, 2))
    return (s / np.maximum(c, 1)).astype(np.float32)


def find_sync(yc: np.ndarray, mat):
    """Locate the template. Returns ((dy, dx), z) where (dy, dx) is how far the
    observed canvas is shifted relative to the embedder's canvas (mod TILE) and
    z is the peak's z-score (how far the best match stands above the rest)."""
    f = fold(highpass(yc))
    f -= f.mean()
    # mat.tf is conj(FFT(template)), so this is circular cross-correlation.
    corr = irfft2(rfft2(f) * mat.tf, s=(TILE, TILE))
    k = np.unravel_index(int(np.argmax(corr)), corr.shape)
    z = float((corr[k] - corr.mean()) / (corr.std() + 1e-12))
    shift = ((-k[0]) % TILE, (-k[1]) % TILE)  # peak lag is minus the image shift
    return shift, z


def align(yc: np.ndarray, h: int, w: int, shift):
    """Crop the canvas so its block grid matches the embedder's.

    Returns (aligned luma, ci0, cj0) where ci0/cj0 are the cell-grid offsets of
    the first kept block. Only blocks lying fully inside the real image
    (not the reflected padding) are kept.
    """
    dy, dx = shift
    r, c = (-dy) % BS, (-dx) % BS                 # rows/cols to drop to hit a block edge
    ci0 = ((r + dy) % TILE) // BS                 # original block-row index mod 8
    cj0 = ((c + dx) % TILE) // BS
    nbi, nbj = (h - r) // BS, (w - c) // BS
    return yc[r:r + nbi * BS, c:c + nbj * BS], ci0, cj0


# STEPS 3+4: decode bits and compute the detection statistic
def decode(sub: np.ndarray, mat, ci0: int, cj0: int):
    """Project aligned blocks onto the keyed patterns and decode per-cell bits."""
    nbi, nbj = sub.shape[0] // BS, sub.shape[1] // BS
    if nbi < 8 or nbj < 8:
        raise ValueError("image too small to decode")
    ll, _ = pywt.dwt2(sub, "haar")
    C = dctn(blocks(ll, nbi, nbj), axes=(1, 2), norm="ortho")
    cell = cells(nbi, nbj, ci0, cj0)
    x = project(C, mat.pn[cell], mat.idx).astype(np.float64)  # (N blocks, G groups)

    N, G = x.shape
    n_c = np.bincount(cell, minlength=NCELL).astype(np.float64)       # blocks per cell
    m = np.stack([np.bincount(cell, weights=x[:, g], minlength=NCELL) / n_c
                  for g in range(G)], axis=1)                         # (cells, G) means

    # per-group noise variance from the spread of blocks around their cell mean
    # groups 1-2 had part of the host signal cancelled at embed time, so they are
    # quieter, inverse-variance weights let the cleaner groups count for more
    var = ((x - m[cell]) ** 2).sum(0) / max(N - NCELL, 1) + 1e-12
    w = 1.0 / var
    soft = m @ w                                    # combined score per cell
    se = np.sqrt(w.sum() / n_c)                     # its standard error under H0
    t = soft / se                                   # z-score per cell

    score = float(np.median(np.abs(t)))             # robust detection statistic
    frac = float((np.abs(t) > 2.0).mean())          # share of cells showing signal

    bits = np.zeros(NBITS, np.uint8)
    conf = np.zeros(NBITS)
    bits[mat.bit_of_cell] = soft > 0                # cell c carries bit bit_of_cell[c]
    conf[mat.bit_of_cell] = np.abs(t)
    return {"score": score, "frac": frac, "bits": bits, "conf": conf}


def detect(rgb: np.ndarray, master: bytes, variants=None, threshold: float = 2.5):
    """Run the full detector. Returns a result dict (see main for the fields)."""
    # STEP 1: rebuild canonical canvas used by decoder
    keys = Keys(master)
    variants = list(range(K_VARIANTS)) if variants is None else list(variants)
    yc, (h, w) = canvas(rgb)

    best, n_tests = None, 0
    for v in variants:
        mat = material(keys, v)
        shift, sync_z = find_sync(yc, mat)
        # try the sync-derived alignment, plus "no shift" in case the template was too degraded to find (e.g. heavy compression)
        cands = [("sync", shift)]
        if shift != (0, 0):
            cands.append(("none", (0, 0)))
        for name, sh in cands:
            n_tests += 1
            try:
                sub, ci0, cj0 = align(yc, h, w, sh)
                res = decode(sub, mat, ci0, cj0)
            except ValueError:
                continue
            res.update(variant=v, alignment=name, shift=sh, sync_z=sync_z)
            if best is None or res["score"] > best["score"]:
                best = res
    if best is None:
        raise ValueError("image too small to analyse")

    best["tests"] = n_tests
    best["detected"] = bool(best["score"] > threshold)
    return best


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Detect and decode a watermark made by watermark.py.")
    ap.add_argument("input", help="image to examine")
    kk = ap.add_mutually_exclusive_group()
    kk.add_argument("--key", help="master key as text (prefer $WATERMARK_KEY)")
    kk.add_argument("--key-hex", help="master key as hex")
    ap.add_argument("--variant", type=int, default=None,
                    help=f"test only this variant (0..{K_VARIANTS - 1}); default tests all")
    ap.add_argument("--threshold", type=float, default=2.5,
                    help="detect if median |z| over the 64 cells exceeds this "
                         "(unmarked/wrong-key images score ~0.5-1.5; marked ones >= ~4)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    if args.key_hex:
        try:
            key = bytes.fromhex(args.key_hex)
        except ValueError:
            print("error: --key-hex is not valid hex", file=sys.stderr)
            return 2
    elif args.key:
        key = args.key.encode()
    elif os.environ.get("WATERMARK_KEY"):
        key = os.environ["WATERMARK_KEY"].encode()
    else:
        print("error: provide --key, --key-hex or $WATERMARK_KEY", file=sys.stderr)
        return 2

    if args.variant is not None and not 0 <= args.variant < K_VARIANTS:
        print(f"error: --variant must be in [0, {K_VARIANTS - 1}]", file=sys.stderr)
        return 2

    from PIL import Image
    try:
        rgb = np.array(Image.open(args.input).convert("RGB"))
    except Exception as exc:  # noqa: BLE001
        print(f"error: cannot read {args.input}: {exc}", file=sys.stderr)
        return 2

    try:
        r = detect(rgb, key, None if args.variant is None else [args.variant], args.threshold)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    raw = bits_to_bytes(r["bits"])
    text = raw.rstrip(b"\0").decode("ascii", "replace") if all(
        32 <= b < 127 or b == 0 for b in raw) and raw.strip(b"\0") else None
    out = {
        "detected": r["detected"],
        "score": round(r["score"], 2),
        "cells_with_signal": round(r["frac"], 2),
        "variant": r["variant"],
        "alignment": r["alignment"],
        "shift": [int(r["shift"][0]), int(r["shift"][1])],
        "sync_z": round(r["sync_z"], 1),
        "payload_hex": raw.hex(),
        "payload_bits": "".join(map(str, r["bits"])),
        "payload_text": text,
        "weakest_bit_z": round(float(r["conf"].min()), 2),
    }
    if args.json:
        print(json.dumps(out, indent=2))
    elif r["detected"]:
        print("WATERMARK DETECTED")
        print(f"  score        : median |z| = {out['score']} (threshold {args.threshold}), "
              f"{out['cells_with_signal']:.0%} of cells show signal")
        print(f"  variant      : {out['variant']}   alignment: {out['alignment']} "
              f"shift={tuple(out['shift'])}  sync z={out['sync_z']}")
        print(f"  payload (hex): {out['payload_hex']}")
        if text is not None:
            print(f"  payload (txt): {text!r}")
        print(f"  weakest bit  : z = {out['weakest_bit_z']} (low values mean unreliable bits)")
    else:
        print("No watermark detected for this key "
              f"(best median |z| = {out['score']}, threshold {args.threshold}).")
    return 0 if r["detected"] else 1


if __name__ == "__main__":
    sys.exit(main())