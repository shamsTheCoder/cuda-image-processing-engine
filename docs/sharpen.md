# Image Sharpening Implementation (Unsharp Masking)

## How Unsharp Masking Works

Unsharp masking enhances edges and fine detail by adding a scaled high-pass signal back to the original image:

```
sharpened = clamp(original + amount * (original - blurred), 0, 255)
```

- `original` is the input pixel channel value.
- `blurred` is the smooth Gaussian-blurred value at that same location.
- `original - blurred` isolates high-frequency edge and texture details.
- `amount` (`--amount`, default `1.0`) controls how strongly those details are amplified:
  - `amount = 0.0` leaves the image unchanged.
  - `amount = 1.0` adds standard sharpening.
  - Values above `1.0` produce crisper, higher-contrast edges (with clamping at `0` and `255`).

Both CPU and CUDA reuse the normalized 2D Gaussian kernel generator (`--kernel-size` in `{3, 5, 7}`, `--sigma > 0`) and clamp-to-edge boundaries. Computing `blurred` in floating point before applying `amount` avoids intermediate 8-bit quantization loss. On 4-channel BGRA images, B, G, and R channels are sharpened while alpha is preserved untouched.

## CLI Usage

```bash
./build/app/imgproc_cli \
  --op sharpen \
  --backend cuda-baseline \
  --amount 1.5 \
  --kernel-size 5 \
  --sigma 1.0 \
  --input input.png \
  --output sharpened.png
```

## Benchmarking

```bash
./build/app/benchmark_runner \
  --op sharpen \
  --backend all \
  --amount 1.0 \
  --kernel-size 5 \
  --sigma 1.0 \
  --warmup 3 \
  --iterations 10 \
  --csv results/phase8/benchmark_sharpen_a1_t4.csv
```
