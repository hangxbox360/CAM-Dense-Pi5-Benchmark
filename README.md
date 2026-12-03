# Video Violence Detection on a Raspberry Pi 5

Accuracy, model size and speed of **CPS-Net**, a video violence-detection model, running on the CPU of a Raspberry Pi 5 with ONNX Runtime.

**Result:** mixed-precision INT8 quantization made the model **1.7x faster** (1030 → 619 ms per clip) and cut the file size **by half** (44.1 → 21.3 MB). Test accuracy was 88.5%, against 88.0% before quantization, which is not a significant difference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/comparison-dark.svg">
  <img src="assets/comparison-light.svg" alt="Accuracy, Raspberry Pi 5 latency and parameter count of five models. The values are in the table below." width="100%">
</picture>

## Comparison

| Model | Accuracy (%) | F1 (%) | Parameters (M) | File (MB) | Latency on Pi 5 (ms/clip) | Clips/s |
|:--|--:|--:|--:|--:|--:|--:|
| **CPS-Net, INT8 (k4)** | **88.50** | 88.61 | 8.73 | **21.3** | **619** | **1.62** |
| CPS-Net, INT8 (k6) | 88.75 | 88.94 | 8.73 | 21.4 | 641 | 1.56 |
| CPS-Net, FP32 | 88.00 | 88.52 | 8.73 | 44.1 | 1030 | 0.97 |
| CPS-Net, FP32, 8 frames | 84.00 | 85.32 | 8.73 | 44.1 | 646 | 1.55 |
| CAM-GDT, FP32 | 85.25 | 85.29 | 4.86 | 28.9 | 1141 | 0.88 |

k4 and k6 keep the 4 or 6 most quantization-sensitive layer groups of the encoder in FP32. k4 is the selected model; it was chosen on validation data, not on these test results.

### What the numbers show

- **Quantization is the better way to save time.** INT8 (k4) and the 8-frame FP32 model are about equally fast, but INT8 scores 4.5 points higher.
- **INT8 shifts the balance of errors.** k4 raises fewer false alarms than FP32 (25 vs 33) but misses more violent clips (21 vs 15).
- **Fewer parameters did not mean faster.** CAM-GDT has 44% fewer parameters than CPS-Net but is 11% slower at 4 threads.
- **Speed holds under load.** In 30 minutes of continuous inference per model (FP32 and INT8 k4), latency changed by less than 0.5%. The peak was 67 °C with a fan, without throttling.

### Speed of published baselines

Latency on the same Pi 5. Their accuracy was not measured in this test, so they are not ranked against the models above.

| Model | Parameters (M) | Latency on Pi 5 (ms/clip) |
|:--|--:|--:|
| SepConvLSTM-M | 0.31 | 190 |
| Kang et al. | 5.27 | 364 |
| KianNet | 29.27 | 1788 |

## How it was measured

| | |
|:--|:--|
| Hardware | Raspberry Pi 5, 8 GB, with fan; CPU only, 4 threads |
| Software | ONNX Runtime 1.32.0, Python 3.13, 64-bit Linux |
| Input | 16 RGB frames, 224 × 224, per clip |
| Accuracy | RWF-2000 official validation set used as the test set: 400 clips, 200 violent and 200 non-violent |
| Latency | Median of 3 rounds with up to 20 timed runs each, after warm-up |

- CPS-Net FP32 and both INT8 models were scored on the Pi itself. The 8-frame model and CAM-GDT were scored on an x86 PC with the same clips.
- On the Pi, FP32 gave the same prediction as the x86 reference on all 400 clips.
- FP32 vs INT8 (k4): exact McNemar test, p = 0.83.

## Limits

- One training seed (42). With 400 clips, the 95% confidence interval is about ±3 points.
- Six test clips have identical copies in the dataset's training videos. Without them, accuracy is 87.8% (FP32), 88.3% (k4) and 88.6% (k6).
- Latency covers the model only, not video decoding or preprocessing.
- Parameters are counted from the exported ONNX files.

All values are in [`results.csv`](results.csv). Code, model weights and dataset clips are not part of this repository.

**Dataset:** M. Cheng, K. Cai and M. Li, "RWF-2000: An Open Large Scale Video Database for Violence Detection," ICPR 2020.
