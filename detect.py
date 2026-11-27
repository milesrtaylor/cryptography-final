from __future__ import annotations
import argparse
import cv2
import json
import numpy as np
import os
import pywt
from scipy.fft import dctn, irfft2, rfft2
import sys

from watermark import (BS, G, K_VARIANTS, NBITS, NCELL, TILE, Keys, blocks,
                        canvas, cells, material, project, ac_energy)

DEFAULT_THRESHOLD = 2.5
HOST_EPS = 100.0    # noise floor in block weights (block AC energy units)
MIN_MARGIN = 1.75   # best variant must beat runner-up by this factor
SCALE_MIN = 0.30    # smallest crop of original img's longest side that is searched
SCALE_STEP = 0.0075 # geometric step of the coarse scale grid
N_SCALE_CAND = 8    # scale candidates verified by a full decode
N_BLIND_CAND = 6    # alignment candidates verified by a full decode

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


def whiten_fold(yc: np.ndarray) -> np.ndarray:
    """Fold the canvas into one tile and whiten its spectrum."""
    F = fold(yc)
    FF = rfft2(F - F.mean())
    P = np.abs(FF) ** 2
    N = cv2.GaussianBlur(P.astype(np.float32), (0,0), 1.5) + 0.01 * P.mean()
    return FF / N


def sync_peak(FFw: np.ndarray, mat):
    """Locate the template using folded tile. Returns ((dy, dx), z) where (dy, dx) is how far the
    observed canvas is shifted relative to the embedder's canvas (mod TILE) and
    z is the peak's z-score (how far the best match stands above the rest)."""
    corr = irfft2(FFw * mat.tf, s=(TILE,TILE))  # circular cross-correlation
    k = np.unravel_index(int(np.argmax(corr)), corr.shape)
    z = float((corr[k] - corr.mean()) / (corr.std() + 1e-12))
    return ((-k[0]) % TILE, (-k[1]) % TILE), z  # peak lag is minus the image shift


def find_sync(yc: np.ndarray, mat):
    return sync_peak(whiten_fold(yc), mat)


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

    e = ac_energy(C).astype(np.float64)
    wb = 1.0 / (e ** 2 + HOST_EPS ** 2)

    N = x.shape[0]
    n_c = np.bincount(cell, weights=wb, minlength=NCELL)    # total weight per cell
    m = np.stack([np.bincount(cell, weights=wb * x[:, g], minlength=NCELL) / n_c
                  for g in range(G)], axis=1)               # weighted cell means

    # per-group noise variance from the spread of blocks around their cell mean
    # groups 1-2 had part of the host signal cancelled at embed time, so they are
    # quieter, inverse-variance weights let the cleaner groups count for more
    kap = (wb[:, None] * (x - m[cell]) ** 2).sum(0) / max(N - NCELL, 1) + 1e-18
    wg = 1.0 / kap
    soft = m @ wg                                   # combined score per cell
    t = soft / np.sqrt(wg.sum() / n_c)              # z-score per cell (std error under H0)

    bits = np.zeros(NBITS, np.uint8)
    conf = np.zeros(NBITS)
    bits[mat.bit_of_cell] = soft > 0                # cell c carries bit bit_of_cell[c]
    conf[mat.bit_of_cell] = np.abs(t)
    return {"score": float(np.median(np.abs(t))),
            "frac": float((np.abs(t) > 2.0).mean()),
            "bits": bits, "conf": conf}


class View:
    """The image resampled onto a canvas at one scale (scale 1 = nominal)."""
    def __init__(self, yc, h, w, scale=1.0):
        self.yc, self.h, self.w, self.scale = yc, h, w, scale

    def try_shift(self, mat, shift, how, sync_z=0.0):
        """Decode at one alignment, returns a result dict or None if the view is too small."""
        try:
            sub, ci0, cj0 = align(self.yc, self.h, self.w, shift)
            res = decode(sub, mat, ci0, cj0)
        except ValueError:
            return None
        res.update(variant=mat.variant, alignment=how, shift=(int(shift[0]), int(shift[1])),
                   sync_z=sync_z, scale=self.scale, view=self)
        return res

    def refine(self, mat, res, radius=1):
        """Sub-block alignment polish re-decode around res by +/- radius px (the
        sync peak can be a pixel off after resampling, a 1-px error costs signal)."""
        best = res
        dy, dx = res["shift"]
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                if di or dj:
                    r2 = self.try_shift(mat, ((dy + di) % TILE, (dx + dj) % TILE), res["alignment"], res["sync_z"])
                    if r2 is not None and r2["score"] > best["score"]:
                        best = r2
        return best


def rescale(yb: np.ndarray, c: float) -> View:
    """Resample the nominal (unpadded) canvas by factor c and pad to the block grid."""
    h0, w0 = yb.shape
    h, w = max(BS, round(h0 * c)), max(BS, round(w0 * c))
    y = cv2.resize(yb, (w, h), interpolation=cv2.INTER_AREA if c < 1 else cv2.INTER_CUBIC)
    Hc, Wc = -(-h // BS) * BS, -(-w // BS) * BS
    if (Hc, Wc) != (h, w):
        y = cv2.copyMakeBorder(y, 0, Hc - h, 0, Wc - w, cv2.BORDER_REFLECT_101)
    return View(y, h, w, c)


def scan_sync(view: View, keys: Keys, variants):
    """Nominal-scale check, align each variant with its sync template (plus the
    unshifted grid as a fallback) and keep the best decode."""
    best = None
    FFw = whiten_fold(view.yc)
    for v in variants:
        mat = material(keys, v)
        shift, z = sync_peak(FFw, mat)
        for how, sh in [("sync", shift)] + ([("none", (0, 0))] if shift != (0, 0) else []):
            res = view.try_shift(mat, sh, how, z)
            if res is not None and (best is None or res["score"] > best["score"]):
                best = res
    if best is not None:
        best = view.refine(material(keys, best["variant"]), best)
    return best


_OFFSET_CELLS = None


def _offset_cells():
    """(64 offsets, 64 blocks) the cell id of block k under cell-grid offset (a, b)."""
    global _OFFSET_CELLS
    if _OFFSET_CELLS is None:
        i, j = np.divmod(np.arange(64), 8)
        a, b = np.divmod(np.arange(64), 8)
        _OFFSET_CELLS = ((a[:, None] + i[None, :]) % 8) * 8 + ((b[:, None] + j[None, :]) % 8)
    return _OFFSET_CELLS


def blind_search(view: View, keys: Keys, variants):
    """Template-free alignment search: read the mark starting at ANY point inside a block."""
    F = fold(view.yc)
    F = F - F.mean()
    off = _offset_cells()
    ar = np.arange(64)[None, :]
    mats = {v: material(keys, v) for v in variants}
    wg = (0.15, 1.0, 1.0)             # group 0 is the noisiest (no host cancellation)
    hyp = []                          # (score, variant, r, c, a, b)
    for r in range(BS):
        for c in range(BS):
            T = np.roll(F, (-r, -c), (0, 1))
            ll, _ = pywt.dwt2(T, "haar")
            Cb = dctn(blocks(ll, 8, 8), axes=(1, 2), norm="ortho")      # (64 blocks, 8, 8)
            for v, mat in mats.items():
                P = sum(wg[g] * (Cb[:, i[0], i[1]] @ mat.pn[:, g, :].T) for g, i in enumerate(mat.idx))
                S = np.median(np.abs(P[ar, off]), axis=1)               # score per cell offset
                k = int(np.argmax(S))
                hyp.append((S[k], v, r, c, k // 8, k % 8))
    hyp.sort(key=lambda t: -t[0])
    best = None
    for sc, v, r, c, a, b in hyp[:N_BLIND_CAND]:
        shift = ((16 * a - r) % TILE, (16 * b - c) % TILE)
        res = view.try_shift(mats[v], shift, "blind")
        if res is not None and (best is None or res["score"] > best["score"]):
            best = res
    return best


def crop_search(yb: np.ndarray, keys: Keys, variants):
    """Recover the scale of a cropped image, then align and decode it."""
    cs, c = [], 1.0 - SCALE_STEP
    while c >= SCALE_MIN:
        cs.append(c)
        c *= 1.0 - SCALE_STEP
    mats = {v: material(keys, v) for v in variants}
    Z = np.full((len(variants), len(cs)), -1.0)
    for ci, c in enumerate(cs):
        view = rescale(yb, c)
        if min(view.h, view.w) < 8 * BS:
            break
        FFw = whiten_fold(view.yc)
        for vi, v in enumerate(variants):
            Z[vi, ci] = sync_peak(FFw, mats[v])[1]
    cands = []
    for _ in range(N_SCALE_CAND):                 # strongest peaks, with local suppression
        vi, ci = np.unravel_index(int(np.argmax(Z)), Z.shape)
        if Z[vi, ci] < 0:
            break
        cands.append((variants[vi], cs[ci]))
        Z[vi, max(0, ci - 4):ci + 5] = -1.0
    best = None
    for v, c0 in cands:
        mat = mats[v]
        cand = None
        for d in (-0.006, -0.004, -0.002, 0.0, 0.002, 0.004, 0.006):
            view = rescale(yb, c0 * (1 + d))
            if min(view.h, view.w) < 8 * BS:
                continue
            shift, z = find_sync(view.yc, mat)
            res = view.try_shift(mat, shift, "crop", z)
            if res is not None and (cand is None or res["score"] > cand["score"]):
                cand = res
        if cand is not None:
            cand = cand["view"].refine(mat, cand)
            if best is None or cand["score"] > best["score"]:
                best = cand
    return best


def verdict(res, keys, threshold):
    """Specificity check against cross-key leakage, then the final decision."""
    view = res["view"]
    sub, ci0, cj0 = align(view.yc, view.h, view.w, res["shift"])
    decoys = []
    for v in range(K_VARIANTS):
        if v != res["variant"]:
            try:
                decoys.append(decode(sub, material(keys, v), ci0, cj0)["score"])
            except ValueError:
                pass
    res["runner_up"] = float(max(decoys)) if decoys else 0.0
    res["margin"] = res["score"] / max(res["runner_up"], 1e-9)
    res["detected"] = bool(res["score"] > threshold and res["margin"] >= MIN_MARGIN)
    res["threshold"] = threshold
    return res


def detect(rgb: np.ndarray, master: bytes, variants=None, threshold: float = DEFAULT_THRESHOLD):
    """Run the full detector [template -> blind -> scale search], returns the best result as a dict."""
    keys = Keys(master)
    variants = list(range(K_VARIANTS)) if variants is None else list(variants)
    yc, (h, w) = canvas(rgb)
    nominal = View(yc, h, w, 1.0)

    best = None
    for stage in (lambda: scan_sync(nominal, keys, variants),
                  lambda: blind_search(nominal, keys, variants),
                  lambda: crop_search(yc[:h, :w], keys, variants)):
        res = stage()
        if res is None:
            continue
        res = verdict(res, keys, threshold)
        if res["detected"]:
            return res
        if best is None or res["score"] > best["score"]:
            best = res
    if best is None:
        raise ValueError("image too small to analyse")
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Detect and decode a watermark made by watermark.py.")
    ap.add_argument("input", help="image to examine")
    kk = ap.add_mutually_exclusive_group()
    kk.add_argument("--key", help="master key as text (prefer $WATERMARK_KEY)")
    kk.add_argument("--key-hex", help="master key as hex")
    ap.add_argument("--variant", type=int, default=None,
                    help=f"test only this variant (0..{K_VARIANTS - 1}); default tests all")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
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

    raw = np.packbits(r["bits"]).tobytes()
    printable = raw.strip(b"\0") and all(32 <= b < 127 or b == 0 for b in raw)
    text = raw.rstrip(b"\0").decode("ascii") if printable else None
    out = {
        "detected": r["detected"],
        "score": round(r["score"], 2),
        "threshold": r["threshold"],
        "cells_with_signal": round(r["frac"], 2),
        "variant": r["variant"],
        "variant_margin": round(r["margin"], 2),
        "alignment": r["alignment"],
        "crop_scale": round(float(r["scale"]), 3),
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
        print(f"  score        : median |z| = {out['score']} (threshold {r['threshold']}), "
              f"{out['cells_with_signal']:.0%} of cells show signal")
        print(f"  variant      : {out['variant']} ({out['variant_margin']}x stronger than the next-best variant)")
        print(f"  alignment    : {out['alignment']}, shift={tuple(out['shift'])} px, sync z={out['sync_z']}")
        if r["scale"] < 0.999:
            print(f"  crop         : looks like a crop spanning about {r['scale']:.0%} of the original's longest side")
        print(f"  payload (hex): {out['payload_hex']}")
        if text is not None:
            print(f"  payload (txt): {text!r}")
        print(f"  weakest bit  : z = {out['weakest_bit_z']} (low values mean unreliable bits)")
    else:
        why = ""
        if r["score"] > r["threshold"]:
            why = (f" The score is above threshold but only {out['variant_margin']}x the next-best "
                   f"variant (need {MIN_MARGIN}x): this looks like another key's watermark, not yours.")
        print("No watermark detected for this key "
              f"(best median |z| = {out['score']}, threshold {r['threshold']}).{why}")
    return 0 if r["detected"] else 1


if __name__ == "__main__":
    sys.exit(main())