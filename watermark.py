from __future__ import annotations
import argparse
import cv2
from dataclasses import dataclass
import hashlib
import hmac
import numpy as np
import os
import pywt
from scipy.fft import dctn, idctn, rfft2
import sys

BS = 16         # canvas block size (after DWT this is an 8x8 LL block)
CANON = 512     # longest side of canonical working canvas (in pixels)
G = 3           # coefficient groups per block (low/mid/high freq)
K_VARIANTS = 16 # number of distinct keyed pattern variants (valid: 0..15)
NBITS = 64      # payload length (in bits)
NCELL = 64      # number of cells (8x8 grid of block positions mod 8)
NPOS = 6        # DCT coefficient positions used per group
TILE = 128      # side of the tiled synchronization template (in pixels)

# per-group host inference cancellation weight
# 0 = group adds pattern, 0.6 = 60% of host's existing projection onto the pattern is subtracted first (easier to detect)
LAMS = np.array([0.0, 0.6, 0.6], np.float32)

# Rec. 601 luma weights applied to gamma-encoded RGB
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def pool(lo, hi):
    """All 8x8 DCT coordinates (u, v) whose frequency index u+v is in [lo, hi]."""
    return [(u, v) for u in range(8) for v in range(8) if lo <= u + v <= hi]

# frequency bands (overlapping) from which each group draws coefficients
# mid-frequency bands balance invisibility against robustness
POOLS = [pool(3, 5), pool(5, 7), pool(6, 8)]

def hkdf(master: bytes, info: bytes, length: int = 32, salt: bytes = b"test") -> bytes:
    """Performs HKDF-SHA256 (with HMAC) to produce fixed-length pseudorandom key (prk)
    default salt is a placeholder, TODO might want to randomize it"""
    prk = hmac.new(salt, master, hashlib.sha256).digest()
    out, block, ctr = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([ctr]), hashlib.sha256).digest()
        out += block
        ctr += 1
    return out[:length]


class Keys:
    """Holds master key (kept secret) and derives everything else"""
    def __init__(self, master: bytes):
        if len(master) < 16:
            raise ValueError("Master key must be >= 16 bytes")
        self.mk = master
        self.mats: dict[int, "Material"] = {} # cache of per-variant key material

    def seed(self, label: str) -> int:
        # derive a deterministic 64-bit RNG seed for labelling
        return int.from_bytes(hkdf(self.mk, label.encode(), 8), "big")


@dataclass
class Params:
    """Tunable embedding parameters"""
    alpha: float = 16.0         # base embedding strength (DCT-domain units)
    cmax: float = 90.0          # hard cap on any per-block coefficient change
    mask_lo: float = 0.7        # min perceptual-mask multiplier (flat blocks)
    mask_hi: float = 1.5        # max perceptual-mask multiplier (textured blocks)
    sync_amp: float = 1.0       # amplitude of the sync template (luma levels)
    mask_gamma: float = 0.5     # higher = stronger contrast between busy and flat blocks
    mask_ref_floor: float = 200.0       # absolute floor for texture level
    group_gain: tuple = (0.5, 1.0, 1.0) # strength multiplier per coefficient group
    flat_e0: float = 4.0        # blocks with AC energy below e0 are solid colors/flat blocks
    flat_e1: float = 24.0       # ramp up to full strength at e1 (varied blocks)
    flat_floor: float = 0.35    # strength factor floor for flat blocks
    sync_tex_ref: float = 6.0   # sync template is scaled by local texture (lessens impact for flat areas)


class Material:
    """All key-derived material for one pattern variant"""
    def __init__(self, keys: Keys, variant: int):
        self.variant = variant
        rng = np.random.default_rng(keys.seed(f"variant{variant}"))
        
        # choose per-group NPOS coefficient positions without reusing positions across groups
        used, self.pos = set(), []
        for pool in POOLS:
            avail = [p for p in pool if p not in used]
            sel = [avail[i] for i in rng.permutation(len(avail))[:NPOS]]
            used.update(sel)
            self.pos.append(sel)
        self.idx = [tuple(np.array(p).T) for p in self.pos] # convert to (row,col) tuples for indexing
        
        # pseudo-noise: a +/-1 pattern per (cell, group, position),
        # normalized to unit energy so a group's total change equals delta.
        self.pn = (rng.choice([-1.0, 1.0], size=(NCELL, G, NPOS)) / np.sqrt(NPOS)).astype(np.float32)
        self.bit_of_cell = rng.permutation(NCELL) # keyed assignment: which payload bit each cell carries
        
        # sync template
        t = rng.normal(size=(TILE, TILE))
        f = np.fft.fftfreq(TILE)
        fx, fy = np.meshgrid(f, f)
        t = np.real(np.fft.ifft2(np.fft.fft2(t) * np.exp(-2 * np.pi ** 2 * (fx ** 2 + fy ** 2))))
        t -= t.mean()
        self.template = (t / t.std()).astype(np.float32)
        
        # conjugate spectrum, precomputed for fast cross-correlation (for detection)
        self.tf = np.conj(rfft2(self.template))


def material(keys: Keys, k: int) -> Material:
    """Gets and caches the key material for variant k"""
    if not 0 <= k < K_VARIANTS:
        raise ValueError(f"variant must be in [0, {K_VARIANTS - 1}]")
    if k not in keys.mats:
        keys.mats[k] = Material(keys, k)
    return keys.mats[k]


def luma(rgb):
    """Applies gamma-encoded luma to survive compression"""
    return rgb.astype(np.float32) @ LUMA if rgb.ndim == 3 else rgb.astype(np.float32)


def canvas(rgb):
    """Builds canonical working canvas
    Aspect-preserving resize (longest side set to CANON=512), reflect-padded to multiples of BS=16
    Returns (padded luma, (h, w) of unpadded content)"""
    y = luma(rgb)
    H, W = y.shape
    r = CANON / max(H, W)
    h, w = max(BS, round(H * r)), max(BS, round(W * r))
    # cv2 takes dsize as (width, height)
    # use area interpolation for shrinking, cubic for enlarging
    yc = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC)
    Hc, Wc = -(-h // BS) * BS, -(-w // BS) * BS
    if (Hc, Wc) != (h, w):
        yc = cv2.copyMakeBorder(yc, 0, Hc - h, 0, Wc - w, cv2.BORDER_REFLECT_101)
    return yc, (h, w)


def blocks(ll, nbi, nbj):
    """Reshape an (nbi*8, nbj*8) image into a stack of (nbi*nbj, 8, 8) blocks (row-major)"""
    return ll.reshape(nbi, 8, nbj, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def unblocks(b, nbi, nbj):
    """Inverse of blocks"""
    return b.reshape(nbi, nbj, 8, 8).transpose(0, 2, 1, 3).reshape(nbi * 8, nbj * 8)


def cells(nbi, nbj, ci0 = 0, cj0 = 0):
    """Assigns cell id (0..63) for every block: its (row mod 8, col mod 8) position in an 8x8 tiling
    ci0/cj0 are grid offsets (useful for a detector searching for alignment)"""
    return ((((ci0 + np.arange(nbi)) % 8)[:, None]) * 8 + (((cj0 + np.arange(nbj)) % 8)[None, :])).ravel()


def project(C, pn, idx):
    """Project each block's DCT coefficients onto the pattern, per group
        C: (N, 8, 8) DCT blocks
        pn: (N, G, NPOS) patterns
        idx: per-group index tuples
    Returns an (N, G) array of correlation values"""
    return np.stack([(C[:, i[0], i[1]] * pn[:, g]).sum(1) for g, i in enumerate(idx)], axis=1)


def flat_gate(e, e0, e1, floor=0.0):
    """Gate on AC block energy: floor below e0, 1 above e1 (all ones if disabled)"""
    if e1 <= e0:
        return np.ones_like(e, dtype=np.float64)
    t = np.clip((np.asarray(e, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return floor + (1.0 - floor) * t * t * (3 - 2 * t)


def ac_energy(C):
    """AC energy of each block = a texture-strength measure"""
    return np.sqrt(np.maximum((C ** 2).sum((1, 2)) - C[:, 0, 0] ** 2, 0))


def embed(rgb, master_key: bytes, payload_bits, variant: int, params: Params = Params()):
    """Embed payload_bits (NBITS 0/1 values) into an RGB uint8 image.
    Returns (watermarked uint8 image at the original resolution, {"psnr": dB})."""
    keys = Keys(master_key)
    mat = material(keys, variant)
    bits = np.asarray(payload_bits, np.uint8)
    if bits.shape != (NBITS,):
        raise ValueError(f"payload must have exactly {NBITS} bits") 

    yc, (h, w) = canvas(rgb)        # luma on canonical canvas
    Hc, Wc = yc.shape               # canvas size after padding
    ll, det = pywt.dwt2(yc, "haar") # low-pass approximation + (H, V, D) detail bands
    nbi, nbj = Hc // BS, Wc // BS   # block-grid dimensions

    # 8x8 DCT of every LL block (orthonomal, preserves energy)
    C = dctn(blocks(ll, nbi, nbj), axes=(1,2), norm="ortho")

    cell = cells(nbi, nbj)  # cell id of each block
    pn = mat.pn[cell]       # (N, G, NPOS) pseudo-noise for each block
    sgn = 2.0 * bits[mat.bit_of_cell[cell]] - 1.0 # maps bit carried by each block to a sign (-1/+1)

    # perceptual mask: blocks with above-median texture get a stronger mark,
    # smooth blocks get a weaker mark (exponent 0.3 keeps the effect gentle)
    e = ac_energy(C)
    ref = max(float(np.median(e)), params.mask_ref_floor) + 1e-6
    mask = np.clip((e / ref) ** params.mask_gamma, params.mask_lo, params.mask_hi)
    # attenuate flat blocks
    mask = mask * flat_gate(e, params.flat_e0, params.flat_e1, params.flat_floor)

    x = project(C, pn, mat.idx) # how strongly the host already correlates with each pattern

    # target change per (block, group), push projection toward +/- alpha*mask
    gg = np.asarray(params.group_gain, np.float32)[None, :]
    delta = np.clip(params.alpha * gg * mask[:, None] * sgn[:, None] - LAMS[None, :] * x,
        -params.cmax, params.cmax)
    # apply the change along the pattern direction in each group's coefficients
    for g, i in enumerate(mat.idx):
        C[:, i[0], i[1]] += delta[:, g:g+1] * pn[:, g]
    
    # inverting functions
    ll2 = unblocks(idctn(C, axes=(1,2), norm="ortho"), nbi, nbj)
    yw = pywt.idwt2((ll2, det), "haar")

    # add the tiled sync template (cropped to the canvas size)
    tmpl = np.tile(mat.template, (Hc // TILE + 1, Wc // TILE + 1))[:Hc, :Wc] * params.sync_amp
    if params.sync_tex_ref > 0:
        m1 = cv2.GaussianBlur(yc, (0,0), 3.0)
        sd = np.sqrt(np.maximum(cv2.GaussianBlur(yc * yc, (0,0), 3.0) - m1 * m1, 0.0))
        tmpl = tmpl * cv2.GaussianBlur(np.clip(sd / params.sync_tex_ref, 0, 1), (0,0), 3.0)
    yw = yw + tmpl

    # residual on the unpadded canvas region
    # upscaled/downscaled back to the original resolution and added equally to R, G, B
    resid = (yw - yc)[:h, :w].astype(np.float32)
    H, W = rgb.shape[:2]
    resid = cv2.resize(resid, (W, H), interpolation=cv2.INTER_CUBIC)

    out = np.clip(np.rint(rgb.astype(np.float32) + resid[..., None]), 0, 255).astype(np.uint8)
    mse = float(np.mean((out.astype(np.float32) - rgb.astype(np.float32)) ** 2))
    return out, {"psnr": 10 * np.log10(255 ** 2 / max(mse, 1e-9))}


def bits_from_bytes(data: bytes) -> np.ndarray:
    """Bytes -> array of bits, most significant bit first"""
    return np.unpackbits(np.frombuffer(data, np.uint8))


def parse_payload(args) -> np.ndarray:
    """Turn whichever --payload-* option was given into a NBITS-long bit array"""
    nbytes = NBITS // 8
    if args.payload_hex is not None:
        try:
            raw = bytes.fromhex(args.payload_hex)
        except ValueError:
            sys.exit("error: --payload-hex is not valid hexadecimal")
        if len(raw) != nbytes:
            sys.exit(f"error: --payload-hex must be {nbytes * 2} hex digits ({NBITS} bits)")
        return bits_from_bytes(raw)
    if args.payload_bits is not None:
        s = args.payload_bits
        if len(s) != NBITS or set(s) - {"0", "1"}:
            sys.exit(f"error: --payload-bits must be exactly {NBITS} characters of 0/1")
        return np.array([int(c) for c in s], np.uint8)
    raw = args.payload_text.encode("utf-8")
    if len(raw) > nbytes:
        sys.exit(f"error: --payload-text is {len(raw)} bytes; max is {nbytes}")
    return bits_from_bytes(raw.ljust(nbytes, b"\0")) # zero-pad short messages
 
 
def parse_key(args) -> bytes:
    """Resolve the master key from --key-hex, --key, or $WATERMARK_KEY"""
    if args.key_hex:
        try:
            return bytes.fromhex(args.key_hex)
        except ValueError:
            sys.exit("error: --key-hex is not valid hexadecimal")
    if args.key:
        return args.key.encode("utf-8")
    env = os.environ.get("WATERMARK_KEY")
    if env:
        return env.encode("utf-8")
    sys.exit("error: provide a key via --key, --key-hex, or the WATERMARK_KEY env variable")
 
 
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Embed an invisible 64-bit watermark into an image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", help="path of the image to watermark")
    p.add_argument("output", help="path to write the result (PNG recommended)")
 
    k = p.add_argument_group("key (a secret of at least 16 bytes)")
    kk = k.add_mutually_exclusive_group()
    kk.add_argument("--key", help="master key as text (visible in shell history/ps; prefer the env var)")
    kk.add_argument("--key-hex", help="master key as hex")
 
    pl = p.add_argument_group("payload (exactly one, 64 bits total)")
    g = pl.add_mutually_exclusive_group(required=True)
    g.add_argument("--payload-text", help="up to 8 bytes of text (zero-padded)")
    g.add_argument("--payload-hex", help="16 hex digits")
    g.add_argument("--payload-bits", help="64 characters of 0/1")
 
    p.add_argument("--variant", type=int, default=0,
                   help=f"pattern variant, 0..{K_VARIANTS - 1}")
 
    t = p.add_argument_group("tuning")
    d = Params()
    t.add_argument("--alpha", type=float, default=d.alpha, help="embedding strength")
    t.add_argument("--cmax", type=float, default=d.cmax, help="max coefficient change per block")
    t.add_argument("--mask-lo", type=float, default=d.mask_lo, help="min perceptual-mask gain")
    t.add_argument("--mask-hi", type=float, default=d.mask_hi, help="max perceptual-mask gain")
    t.add_argument("--sync-amp", type=float, default=d.sync_amp, help="sync template amplitude")
    return p
 
 
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
 
    if not 0 <= args.variant < K_VARIANTS:
        sys.exit(f"error: --variant must be in [0, {K_VARIANTS - 1}]")
    key = parse_key(args)
    bits = parse_payload(args)
 
    # Load with OpenCV-independent PIL so we handle palettes, alpha, 16-bit etc.
    from PIL import Image
    try:
        img = Image.open(args.input)
        img.load()
    except Exception as exc:  # noqa: BLE001 - report any decode failure cleanly
        sys.exit(f"error: cannot read {args.input}: {exc}")
 
    # The watermark only touches color; carry any alpha channel through unchanged.
    alpha = np.array(img.getchannel("A")) if "A" in img.getbands() else None
    rgb = np.array(img.convert("RGB"))
 
    params = Params(alpha=args.alpha, cmax=args.cmax, mask_lo=args.mask_lo,
                    mask_hi=args.mask_hi, sync_amp=args.sync_amp)
    try:
        out, info = embed(rgb, key, bits, args.variant, params)
    except ValueError as exc:
        sys.exit(f"error: {exc}")
 
    result = Image.fromarray(out)
    if alpha is not None:
        result.putalpha(Image.fromarray(alpha))
    ext = os.path.splitext(args.output)[1].lower()
    if ext in (".jpg", ".jpeg") and alpha is not None:
        result = result.convert("RGB")  # JPEG has no alpha
    result.save(args.output)
 
    print(f"Wrote {args.output}  (variant {args.variant}, PSNR {info['psnr']:.2f} dB)")
    if ext in (".jpg", ".jpeg"):
        print("note: JPEG output is lossy; PNG is recommended.", file=sys.stderr)
    return 0
 
 
if __name__ == "__main__":
    sys.exit(main())