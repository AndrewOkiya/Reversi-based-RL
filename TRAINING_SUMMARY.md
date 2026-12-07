# Reversi AI · 2023 Training Artifacts

This summary was **extracted from archived TensorBoard event files** recorded during my March–April 2023 Reversi AI project at the University of Toronto. It presents the recorded training loss for each event file using anonymous IDs in chronological order. The summary retains scalar loss data and omits original filenames, timestamps, host identifiers, graphs, and profiler traces.

## Model weights

[`Reversi/data/best.h5`](Reversi/data/best.h5) is the original 31.4 KB HDF5 checkpoint from my own self-play training. Its 761 parameters belong to the compact policy–value network. The convolution, shared dense layer, and value head supply the 371 parameters embedded in the experimental C player.

SHA-256 `14a9224d927aecd0a0d008f3411b01422f283c97c3560b86eaf207d2c5f8ea77`

## Extracted training metrics

The surviving archive contains **17 event files with 74 recorded epoch-level loss entries**, with up to 20 entries in one file. Each row reports the initial and final values where a file has several entries. The two total-loss columns show the same observation for files with one entry. Losses are rounded to four decimal places.

| Event file | Recorded epochs | Initial total loss | Final total loss | Final policy loss | Final value loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| E01 | 2 | 2.0583 | 2.0254 | 0.0272 | 1.9982 |
| E02 | 20 | 19.3162 | 29.9168 | 27.9170 | 1.9998 |
| E03 | 20 | 9.5890 | 4.0557 | 2.0558 | 2.0000 |
| E04 | 10 | 6.0958 | 4.8630 | 4.1505 | 0.7126 |
| E05 | 10 | 7.7031 | 4.5023 | 4.2046 | 0.2976 |
| E06 | 1 | 5.1749 | 5.1749 | 4.1770 | 0.9979 |
| E07 | 1 | 5.8458 | 5.8458 | 4.4326 | 1.4132 |
| E08 | 1 | 5.3817 | 5.3817 | 4.2523 | 1.1294 |
| E09 | 1 | 5.9680 | 5.9680 | 4.8600 | 1.1080 |
| E10 | 1 | 7.6766 | 7.6766 | 5.6595 | 2.0172 |
| E11 | 1 | 6.1233 | 6.1233 | 4.3149 | 1.8084 |
| E12 | 1 | 6.0247 | 6.0247 | 4.4188 | 1.6060 |
| E13 | 1 | 5.6666 | 5.6666 | 4.2383 | 1.4282 |
| E14 | 1 | 6.5322 | 6.5322 | 5.6358 | 0.8964 |
| E15 | 1 | 9.1203 | 9.1203 | 7.4642 | 1.6561 |
| E16 | 1 | 7.3885 | 7.3885 | 5.7787 | 1.6098 |
| E17 | 1 | 9.9003 | 9.9003 | 8.0586 | 1.8417 |

## Interpretation

The rows correspond to event files. A single training experiment can produce several files. The available records leave the link between individual event files and `best.h5` unresolved. These training losses measure optimization on the recorded batches and provide no head-to-head win-rate estimate.
