# CAM_Dense Pi benchmark 20261203_123935
Raspberry Pi 5 Model B Rev 1.1 | Linux-6.18.39+rpt-rpi-2712-aarch64-with-glibc2.41

| model | 1 thr ms | 2 thr ms | 4 thr ms | peak MB | max logit diff |
|:--|--:|--:|--:|--:|--:|
| CAM_Dense N1A (final) | 2358 | 1369 | 1027 | 362 | 0.0000 |
| CAM-GDT (Ghost) | 2199 | 1392 | 1143 | 363 | 0.0000 |
| EfficientNetV2-B2 teacher | 1791 | 1017 | 754 | 258 | 0.0000 |
| CAM_Dense N1A, 8 frames | 1463 | 863 | 641 | 361 | 0.0000 |
| N1A INT8 mixed k4 | 1356 | 810 | 616 | 351 | 0.0472 |
| N1A INT8 mixed k6 | 1399 | 844 | 640 | 353 | 0.0436 |
| SepConvLSTM-M (Islam et al.) | 314 | 208 | 188 | 168 | 0.0000 |
| Kang et al. | 848 | 512 | 364 | 207 | 0.0000 |
| KianNet | 5055 | 2674 | 1794 | 397 | 0.0000 |
