# Sobel Edge Detection Implementation

## Algorithm Overview

Sobel edge detection estimates horizontal and vertical spatial image intensity derivatives using two fixed 3x3 convolution masks:

```
Gx = [ -1   0  +1 ]      Gy = [ -1  -2  -1 ]
     [ -2   0  +2 ]           [  0   0   0 ]
     [ -1   0  +1 ]           [ +1  +2  +1 ]
```

For each output pixel `(x, y)`, the gradient magnitude is computed as:

```
magnitude = clamp(sqrt(Gx^2 + Gy^2), 0, 255)
```

and rounded to the nearest 8-bit unsigned integer.

## Input Handling and Boundary Semantics

- **Supported input channels**: 1-channel grayscale, 3-channel BGR, and 4-channel BGRA.
- **Luminance conversion**: 3-channel BGR and 4-channel BGRA inputs are converted on-the-fly in floating point using ITU-R BT.601 weights (`0.299 * R + 0.587 * G + 0.114 * B`). The alpha channel in 4-channel BGRA inputs is ignored.
- **Single-channel output**: Regardless of input channel count, Sobel always produces a 1-channel edge magnitude image.
- **Boundary handling**: Coordinates outside `[0, width - 1]` and `[0, height - 1]` are clamped to the nearest edge pixel, avoiding artificial dark borders and supporting images smaller than 3x3 (including `1x1`, `1xN`, and `Nx1`).

## CLI Usage

```bash
./build/app/imgproc_cli \
  --op sobel \
  --backend cuda-baseline \
  --input input.png \
  --output sobel_edges.png
```

## Benchmarking

```bash
./build/app/benchmark_runner \
  --op sobel \
  --backend all \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase9/benchmark_sobel_t4.csv
```
