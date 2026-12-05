| model                        | condition   |   accuracy_% |   precision_% |   recall_% |     f1 |   roc_auc |   eer_% |   TN |   FP |   FN |   TP |   emotion_acc_% |
|:-----------------------------|:------------|-------------:|--------------:|-----------:|-------:|----------:|--------:|-----:|-----:|-----:|-----:|----------------:|
| LFCC-GMM (acoustic baseline) | clean       |        94.56 |        100    |      89.45 | 0.9443 |    1      |    0    |  240 |    0 |   27 |  229 |          nan    |
| LFCC-GMM (acoustic baseline) | telephone   |        48.39 |          0    |       0    | 0      |    0.971  |   10.29 |  240 |    0 |  256 |    0 |          nan    |
| AudioGuard acoustic-only     | clean       |        98.59 |         99.6  |      97.66 | 0.9862 |    0.9998 |    0.83 |  239 |    1 |    6 |  250 |           48.33 |
| AudioGuard acoustic-only     | telephone   |        78.83 |        100    |      58.98 | 0.742  |    0.9727 |   10    |  240 |    0 |  105 |  151 |           32.08 |
| AudioGuard semantic-only     | clean       |        48.39 |          0    |       0    | 0      |    0.5    |   50    |  240 |    0 |  256 |    0 |          nan    |
| AudioGuard semantic-only     | telephone   |        48.39 |          0    |       0    | 0      |    0.5    |   50    |  240 |    0 |  256 |    0 |          nan    |
| AudioGuard multimodal fusion | clean       |        98.79 |         99.21 |      98.44 | 0.9882 |    0.9998 |    0.83 |  238 |    2 |    4 |  252 |           47.92 |
| AudioGuard multimodal fusion | telephone   |        83.06 |        100    |      67.19 | 0.8037 |    0.9769 |   10    |  240 |    0 |   84 |  172 |           29.58 |