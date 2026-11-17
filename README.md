## Setup

`python -m pip install -r requirements.txt`

`export WATERMARK_KEY="[any secret of at least 16 bytes]"`

To test encoder:

`python watermark.py in.jpg out.png --payload-text "OWNER001" --variant 3`

`python watermark.py in.png out.png --key-hex <hex> --payload-hex 0123456789abcdef`

To see all possible options:

`python watermark.py --help`

To test decoder:

`python detect.py suspect.png`

`python detect.py suspect.jpg --variant 3 --json`

## Encoder Architecture

1. Convert the image to luma and resample it onto a canonical canvas (longest side = 512 px, padded to a multiple of 16).
2. Perform one-level Haar DWT, the watermark lives in the low-pass (LL) band, which is the part of the image most robust to compression and resizing.
3. Split LL into 8x8 blocks and take a 2D DCT of each block.
4. Each block belongs to one of NCELL=64 "cells" (tiled 8x8 across the block grid). Each cell carries one payload bit (via a keyed permutation), spread over G=3 groups of NPOS=6 mid-frequency DCT coefficients using keyed +/-1 pseudo-noise patterns.
5. Embedding strength is modulated per block by a texture-based perceptual mask (busier blocks tolerate a stronger mark).
6. Inverse DCT / DWT, then add a keyed low-pass noise "sync template" tiled across the canvas; a detector can use it to re-align a cropped/scaled image.
7. Only the residual (watermarked - original luma) is resized back to the original resolution and added to all RGB channels, so the original colors and resolution are preserved.

## Decoder Architecture

Goes through a four-step process:

1. Rebuilds the same canonical canvas the embedder used, so uniform resizing / re-compression of the whole image is undone automatically.
2. High-passes the canvas, folds it into one 128x128 tile (averaging all repeats, which suppresses image content) and cross-correlates it with the encoder's sync template via FFT.
3. Takes the Haar LL band, 8x8 block DCTs, and projects each block's coefficients onto that block's keyed pseudo-noise pattern (identical to what the embedder did). Projections are averaged per cell and converted to a z-score with sign = bit, size = confidence.
4. Uses median to determine whether watermark is present (may need to adjust threshold, current |z| = 2.5 and the results I got from testing so far are pretty satisfactory)