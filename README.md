## Setup

`python -m pip install -r requirements.txt`

`export WATERMARK_KEY="[any secret of at least 16 bytes]"`

Test:

`python watermark.py in.jpg out.png --payload-text "OWNER001" --variant 3`

`python watermark.py in.png out.png --key-hex <hex> --payload-hex 0123456789abcdef`

To see all possible options:

`python watermark.py --help`

## Architecture

1. Convert the image to luma and resample it onto a canonical canvas (longest side = 512 px, padded to a multiple of 16).
2. Perform one-level Haar DWT, the watermark lives in the low-pass (LL) band, which is the part of the image most robust to compression and resizing.
3. Split LL into 8x8 blocks and take a 2D DCT of each block.
4. Each block belongs to one of NCELL=64 "cells" (tiled 8x8 across the block grid). Each cell carries one payload bit (via a keyed permutation), spread over G=3 groups of NPOS=6 mid-frequency DCT coefficients using keyed +/-1 pseudo-noise patterns.
5. Embedding strength is modulated per block by a texture-based perceptual mask (busier blocks tolerate a stronger mark).
6. Inverse DCT / DWT, then add a keyed low-pass noise "sync template" tiled across the canvas; a detector can use it to re-align a cropped/scaled image.
7. Only the residual (watermarked - original luma) is resized back to the original resolution and added to all RGB channels, so the original colors and resolution are preserved.

## Future Work

- A neural network based decoder to quickly test and detect images (would save a lot of time in gathering results)