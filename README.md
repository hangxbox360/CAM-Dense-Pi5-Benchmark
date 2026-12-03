# Video Violence Detection on a Raspberry Pi 5

Accuracy, model size and speed of nine video violence-detection models, all running on the CPU of one Raspberry Pi 5 with ONNX Runtime. **CPS-Net** is the proposed model; the others are comparison models and variants.

**Results in short**

- **CPS-Net had the highest accuracy of the models compared:** 88.5% with INT8 quantization, against 83.3% to 85.0% for the three published baselines.
- **Quantization made CPS-Net 1.7x faster** (1030 → 619 ms per clip) and halved its file size (44.1 → 21.3 MB), without a significant change in accuracy.
- **The trade-off:** SepConvLSTM-M is 3.3x faster than CPS-Net INT8 and has 28x fewer parameters, at 3.5 points lower accuracy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/comparison-dark.svg">
  <img src="assets/comparison-light.svg" alt="Accuracy, Raspberry Pi 5 latency and parameter count of nine models. The values are in the table below." width="100%">
</picture>

## Comparison

Sorted by accuracy. Every model was scored on the Pi with the same 400 test videos.

| Model | Accuracy (%) | F1 (%) | Recall (%) | Parameters (M) | File (MB) | Latency (ms/clip) |
|:--|--:|--:|--:|--:|--:|--:|
| CPS-Net, INT8 (k6) | 88.75 | 88.94 | 90.5 | 8.73 | 21.4 | 641 |
| **CPS-Net, INT8 (k4)**, selected | **88.50** | **88.61** | **89.5** | **8.73** | **21.3** | **619** |
| CPS-Net, FP32 | 88.00 | 88.52 | 92.5 | 8.73 | 44.1 | 1030 |
| EfficientNetV2-B2 (teacher) | 87.00 | 87.06 | 87.5 | 8.71 | 35.1 | 753 |
| CAM-GDT | 85.25 | 85.29 | 85.5 | 4.86 | 28.9 | 1141 |
| SepConvLSTM-M (Islam et al.) | 85.00 | 84.21 | 80.0 | 0.31 | 1.6 | 190 |
| KianNet | 84.75 | 85.16 | 87.5 | 29.27 | 117.3 | 1788 |
| CPS-Net, FP32, 8 frames | 84.00 | 85.32 | 93.0 | 8.73 | 44.1 | 646 |
| Kang et al. | 83.25 | 81.74 | 75.0 | 5.27 | 21.3 | 364 |

k4 and k6 keep the 4 or 6 most quantization-sensitive layer groups of the encoder in FP32. k4 was selected on validation data, not on these test results.

### What the numbers show

- **How sure is the accuracy lead?** Paired McNemar tests against CPS-Net INT8 (k4) give p = 0.015 for Kang et al., 0.044 for KianNet and 0.092 for SepConvLSTM-M, without correction for multiple tests. The lead over SepConvLSTM-M is not significant with 400 videos.
- **INT8 shifts the balance of errors.** k4 raises fewer false alarms than FP32 (25 vs 33) but misses more violent clips (21 vs 15).
- **Quantizing beats using fewer frames.** INT8 (k4) and the 8-frame model are about equally fast, but INT8 scores 4.5 points higher.
- **Fewer parameters did not always mean faster.** CAM-GDT has 44% fewer parameters than CPS-Net FP32 but is 11% slower.
- **Speed holds under load.** In 30 minutes of continuous inference per model (CPS-Net FP32 and INT8 k4), latency changed by less than 0.5%. The peak was 67 °C with a fan, without throttling.

## How it was measured

| | |
|:--|:--|
| Hardware | Raspberry Pi 5, 8 GB, with fan; CPU only, 4 threads |
| Software | ONNX Runtime 1.32.0, Python 3.13, 64-bit Linux |
| Test set | RWF-2000 official validation set: 400 videos, 200 violent and 200 non-violent |
| Input | 224 × 224 pixels; 16 or 17 frames per video, sampled and prepared with each model's own recipe |
| Latency | Model only; median of 3 rounds with up to 20 timed runs each, after warm-up |

- The comparison models were retrained by us on the same data split, so their accuracy can differ from the original papers.
- FP32 models gave the same predictions on the Pi as on an x86 PC wherever per-video references were available (CPS-Net and the three published baselines).

## Limits

- One training seed (42). With 400 videos, the 95% confidence interval is about ±3 to 4 points.
- Six test videos have identical copies in the dataset's training videos. Without them, every accuracy changes by less than 0.3 points.
- Latency excludes video decoding and preprocessing. It was measured with a fixed input; in the accuracy run on real videos, SepConvLSTM-M took 228 ms instead of 190 ms, while the others stayed within 2%.
- Parameters are counted from the exported ONNX files and can differ slightly from the training code.

All values, including 1- and 2-thread latency and memory, are in [`results.csv`](results.csv). Code, model weights and dataset videos are not part of this repository.

**Dataset:** M. Cheng, K. Cai and M. Li, "RWF-2000: An Open Large Scale Video Database for Violence Detection," ICPR 2020.
