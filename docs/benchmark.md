# Benchmark

Hardware: NVIDIA GeForce RTX 5070 Ti (compute capability 12.0), TensorRT 10.16.1.11, Python 3.11.

For `test_imgs/1_2d.jpg` (9314 x 8527) and `gold wire`, warmed TensorRT stage times were approximately: preprocessing 0.294 s, vision 0.253 s, cached text 0 s, decoder 0.043 s, postprocessing 0.452 s, total 1.041 s. Engine initialization was 1.56 s. The large original-size mask resize dominates CPU postprocessing.

The 10-run, three-image stability benchmark recorded 1.039 s warmed average, P50 1.078 s, P95 1.618 s, and 10.29 GB process-wide GPU use after engine loading. GPU use varied by 0 bytes during the latter five runs. Vision and decoder ran 10 times; the text engine ran twice for two distinct prompts.

Machine-readable results are in `outputs/tensorrt/metrics.json`, `outputs/tensorrt/stability_metrics.json`, and `outputs/comparisons/metrics.json`.
