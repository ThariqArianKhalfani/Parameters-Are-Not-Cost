<<T43>>
| Model | Mean accuracy (%) | Total training time (min) | Training time relative to v2002 (geometric mean) | GPU latency (ms) | CPU latency (ms) | MACs (M) | Parameters |
|---|---|---|---|---|---|---|---|
| PLS-Net v2028 | 80.81 | 22.4 | 2.43 | 1.73 | 1.62 | 22.7 | 114,098 |
| ECN | 80.54 | 332.3 | 33.77 | 9.36 | 9.29 | 52.8 | 108,762 |
| ResNet-tiny | 80.17 | 23.5 | 2.53 | 0.76 | 1.21 | 17.5 | 109,260 |
| RepNet | 80.13 | 22.7 | 2.49 | 0.63 | 0.93 | 15.3 | 113,230 |
| PLS-Net v2006 | 80.09 | 17.5 | 1.91 | 1.47 | 1.77 | 29.1 | 111,138 |
| PLS-Net v2002 | 79.86 | 9.5 | 1.00 | 1.45 | 1.08 | 19.4 | 108,522 |
| PLS-Net v1 | 79.76 | 13.5 | 1.50 | 1.48 | 1.52 | 24.2 | 113,162 |
| ResNet-8 | 79.31 | 10.4 | 1.06 | 0.87 | 0.80 | 12.2 | 75,050 |
| MobileNetV2 | 78.85 | 39.6 | 4.49 | 3.71 | 2.48 | 6.6 | 116,074 |
| ShuffleNetV2 | 78.69 | 22.8 | 2.53 | 4.71 | 3.03 | 4.2 | 115,420 |
| GhostNet | 78.03 | 48.4 | 5.61 | 7.55 | 5.49 | 1.8 | 112,486 |
| MobileNetV3-small | 77.21 | 15.5 | 1.98 | 4.23 | 2.11 | 1.7 | 87,274 |
<<T44>>
| PLS-Net | Rival | Accuracy difference (points) | p | Training-time ratio | p | Peak-memory ratio | p |
|---|---|---|---|---|---|---|---|
| v2002 | ResNet-tiny | −0.32 | 0.245 | 0.396† | <0.0001 | 0.791† | <0.0001 |
| v2002 | RepNet | −0.27 | 0.641 | 0.401† | <0.0001 | 0.822† | 0.0001 |
| v2002 | ResNet-8 | +0.55 | 0.058 | 0.942† | 0.0012 | 0.871† | 0.0002 |
| v2002 | MobileNetV3-small | +2.65† | <0.0001 | 0.504† | <0.0001 | 0.883† | 0.0003 |
| v2002 | MobileNetV2 | +1.00* | 0.049 | 0.223† | <0.0001 | 0.731† | <0.0001 |
| v2002 | ShuffleNetV2 | +1.17 | 0.076 | 0.396† | <0.0001 | 0.928* | 0.0037 |
| v2002 | GhostNet | +1.83† | <0.0001 | 0.178† | <0.0001 | 0.946* | 0.036 |
| v2002 | ECN | −0.69* | 0.014 | 0.030† | <0.0001 | 0.789† | <0.0001 |
| v2006 | ResNet-tiny | −0.08 | 1.000 | 0.755† | <0.0001 | 0.923† | <0.0001 |
| v2006 | RepNet | −0.04 | 0.165 | 0.764† | <0.0001 | 0.958 | 0.143 |
| v2006 | ResNet-8 | +0.78* | 0.027 | 1.796† | <0.0001 | 1.016 | 0.985 |
| v2006 | MobileNetV3-small | +2.88† | <0.0001 | 0.961 | 0.898 | 1.029 | 0.388 |
| v2006 | MobileNetV2 | +1.24* | 0.0023 | 0.424† | <0.0001 | 0.852† | <0.0001 |
| v2006 | ShuffleNetV2 | +1.40* | 0.033 | 0.754† | <0.0001 | 1.083* | 0.027 |
| v2006 | GhostNet | +2.06† | 0.0001 | 0.340† | <0.0001 | 1.103* | 0.0056 |
| v2006 | ECN | −0.46* | 0.025 | 0.056† | <0.0001 | 0.920 | 0.053 |
| v2028 | ResNet-tiny | +0.64* | 0.019 | 0.964 | 0.143 | 0.915† | <0.0001 |
| v2028 | RepNet | +0.68* | 0.0064 | 0.976* | 0.0056 | 0.950 | 0.083 |
| v2028 | ResNet-8 | +1.50† | <0.0001 | 2.294† | <0.0001 | 1.008 | 0.956 |
| v2028 | MobileNetV3-small | +3.61† | <0.0001 | 1.227* | 0.0073 | 1.021 | 0.729 |
| v2028 | MobileNetV2 | +1.96† | 0.0001 | 0.542† | <0.0001 | 0.845† | <0.0001 |
| v2028 | ShuffleNetV2 | +2.12† | <0.0001 | 0.963 | 0.083 | 1.074 | 0.143 |
| v2028 | GhostNet | +2.78† | 0.0001 | 0.434† | <0.0001 | 1.094* | 0.033 |
| v2028 | ECN | +0.27 | 0.709 | 0.072† | <0.0001 | 0.913* | 0.048 |
<<RESUMO>>
{"total": {"n": 72, "sig": 54, "menang": 46, "kalah": 8, "ns": 18, "menang_holm": 36, "kalah_holm": 2}, "por_variante": {"PLS-Net v2002": {"n": 24, "sig": 20, "menang": 19, "kalah": 1, "ns": 4, "menang_holm": 16, "kalah_holm": 0}, "PLS-Net v2006": {"n": 24, "sig": 17, "menang": 13, "kalah": 4, "ns": 7, "menang_holm": 10, "kalah_holm": 1}, "PLS-Net v2028": {"n": 24, "sig": 17, "menang": 14, "kalah": 3, "ns": 7, "menang_holm": 10, "kalah_holm": 1}}, "por_variante_eixo": {"PLS-Net v2002": {"acc": {"n": 8, "sig": 4, "menang": 3, "kalah": 1, "ns": 4, "menang_holm": 2, "kalah_holm": 0}, "min": {"n": 8, "sig": 8, "menang": 8, "kalah": 0, "ns": 0, "menang_holm": 8, "kalah_holm": 0}, "mem": {"n": 8, "sig": 8, "menang": 8, "kalah": 0, "ns": 0, "menang_holm": 6, "kalah_holm": 0}}, "PLS-Net v2006": {"acc": {"n": 8, "sig": 6, "menang": 5, "kalah": 1, "ns": 2, "menang_holm": 2, "kalah_holm": 0}, "min": {"n": 8, "sig": 7, "menang": 6, "kalah": 1, "ns": 1, "menang_holm": 6, "kalah_holm": 1}, "mem": {"n": 8, "sig": 4, "menang": 2, "kalah": 2, "ns": 4, "menang_holm": 2, "kalah_holm": 0}}, "PLS-Net v2028": {"acc": {"n": 8, "sig": 7, "menang": 7, "kalah": 0, "ns": 1, "menang_holm": 5, "kalah_holm": 0}, "min": {"n": 8, "sig": 6, "menang": 4, "kalah": 2, "ns": 2, "menang_holm": 3, "kalah_holm": 1}, "mem": {"n": 8, "sig": 4, "menang": 3, "kalah": 1, "ns": 4, "menang_holm": 2, "kalah_holm": 0}}}}
