| model                              | condition   |   accuracy_% |   precision_% |   recall_% |     f1 |   roc_auc |   eer_% |   TN |   FP |   FN |   TP |   emotion_acc_% |
|:-----------------------------------|:------------|-------------:|--------------:|-----------:|-------:|----------:|--------:|-----:|-----:|-----:|-----:|----------------:|
| LFCC-GMM (acoustic baseline)       | clean       |       100    |        100    |     100    | 1      |    1      |    0    |  240 |    0 |    0 |  256 |          nan    |
| LFCC-GMM (acoustic baseline)       | telephone   |        87.9  |         97.12 |      78.91 | 0.8707 |    0.971  |   10.29 |  234 |    6 |   54 |  202 |          nan    |
| AudioGuard acoustic-only           | clean       |        87.7  |        100    |      76.17 | 0.8647 |    0.9992 |    1.56 |  240 |    0 |   61 |  195 |           49.58 |
| AudioGuard acoustic-only           | telephone   |        94.56 |         99.14 |      90.23 | 0.9448 |    0.9969 |    2.02 |  238 |    2 |   25 |  231 |           49.17 |
| AudioGuard semantic-only           | clean       |        48.39 |          0    |       0    | 0      |    0.5    |   50    |  240 |    0 |  256 |    0 |          nan    |
| AudioGuard semantic-only           | telephone   |        48.39 |          0    |       0    | 0      |    0.5    |   50    |  240 |    0 |  256 |    0 |          nan    |
| AudioGuard multimodal fusion       | clean       |        87.5  |        100    |      75.78 | 0.8622 |    0.9992 |    1.21 |  240 |    0 |   62 |  194 |           49.58 |
| AudioGuard multimodal fusion       | telephone   |        94.35 |         99.14 |      89.84 | 0.9426 |    0.9971 |    1.82 |  238 |    2 |   26 |  230 |           48.75 |
| AudioGuard ensemble (v1+v2 fusion) | clean       |        98.99 |        100    |      98.05 | 0.9901 |    1      |    0.21 |  240 |    0 |    5 |  251 |          nan    |
| AudioGuard ensemble (v1+v2 fusion) | telephone   |        92.94 |         99.55 |      86.72 | 0.9269 |    0.998  |    1.63 |  239 |    1 |   34 |  222 |          nan    |