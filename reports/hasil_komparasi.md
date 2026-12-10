# Hasil komparasi (dibangkitkan run_all.py)

Seed: 1, 2, 3. Nilai adalah rerata ± simpangan baku sampel antarseed; satu seed ditulis tanpa simpangan baku.

## Ringkasan

| Jalur | Model | Seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mfcc_mean_std_random_forest | 1, 2, 3 | 0.9707 ± 0.0187 | 0.9746 ± 0.0159 | — | 44.8 ± 15.1 | cpu laptop |
| 122450048 | cnn | 1, 2, 3 | 0.9985 ± 0.0013 | 0.9987 ± 0.0012 | — | 379.5 ± 13.6 | cpu laptop |
| 122450138 | tl | 1, 2, 3 | 0.9367 ± 0.0171 | 0.9434 ± 0.0120 | — | 1544.0 ± 327.4 | cpu laptop |
| 123450077 | ae | 1, 2, 3 | 0.7870 ± 0.0228 | 0.8253 ± 0.0288 | — | 243.2 ± 7.5 | cpu laptop |
| 123450110 | trf | 1, 2, 3 | 0.9252 ± 0.0518 | 0.9057 ± 0.0434 | — | 106.4 ± 3.4 | cpu laptop |

## Nilai tiap seed

| Jalur | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) |
|---|---|---|---|---|---|---|
| baseline | mfcc_mean_std_random_forest | 1 | 0.990741 | 0.991224 | — | 62.2 |
| baseline | mfcc_mean_std_random_forest | 2 | 0.967593 | 0.973189 | — | 36.9 |
| baseline | mfcc_mean_std_random_forest | 3 | 0.953704 | 0.959462 | — | 35.2 |
| 122450048 | cnn | 1 | 0.997685 | 0.997579 | — | 393.7 |
| 122450048 | cnn | 2 | 1.000000 | 1.000000 | — | 366.6 |
| 122450048 | cnn | 3 | 0.997685 | 0.998439 | — | 378.1 |
| 122450138 | tl | 1 | 0.956019 | 0.956851 | — | 1668.7 |
| 122450138 | tl | 2 | 0.923611 | 0.933777 | — | 1172.6 |
| 122450138 | tl | 3 | 0.930556 | 0.939603 | — | 1790.7 |
| 123450077 | ae | 1 | 0.780093 | 0.820948 | — | 234.7 |
| 123450077 | ae | 2 | 0.768519 | 0.798815 | — | 246.2 |
| 123450077 | ae | 3 | 0.812500 | 0.855993 | — | 248.9 |
| 123450110 | trf | 1 | 0.960648 | 0.938281 | — | 109.2 |
| 123450110 | trf | 2 | 0.865741 | 0.856469 | — | 102.7 |
| 123450110 | trf | 3 | 0.949074 | 0.922330 | — | 107.4 |
