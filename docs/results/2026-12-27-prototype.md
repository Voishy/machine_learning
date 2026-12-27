# Prototype results (V-58)

Three throwaway rounds, all on the training half of speechocean762. The exam sample is 200 recordings of 25 validation speakers who were never trained on. The test half was not used.

- **Round 1.** A ready-made phoneme model measures how much it doubts each expected sound. A small model turns the doubt into ratings.
- **Round 2.** The same, with a stricter flag threshold, planted mistakes in training and a new refusal threshold, chosen by cross-validation.
- **Round 3.** A copy of the phoneme model is trained on the expert ratings, on a free Colab T4. 80 speakers train, 20 others choose the setting, the exam runs once.

| # | Check | Round 1 | Round 2 | Round 3 | Mark | Round 3 |
|---|---|---|---|---|---|---|
| 1 | Whole recording against experts | 0.662 | 0.667 | 0.835 | >= 0.70 | pass |
| 2 | Each word against experts | 0.532 | 0.537 | 0.654 | >= 0.50 | pass |
| 3 | Each sound against experts | 0.576 | 0.591 | 0.587 | >= 0.45 | pass |
| 4 | Better than matching_2023 | 0.107 | 0.117 | 0.255 | > 0 | pass |
| 5 | Adults only | not measured | 0.722 | 0.886 | >= 0.70 | pass |
| 6 | Perfect words flagged | 0.008 | 0.020 | 0.009 | <= 0.10 | pass |
| 7 | Flagged words rated low | 0.645 | 0.603 | 0.789 | >= 0.60 | pass |
| 8 | Planted mistakes caught | 0 of 16 | 0 of 16 | 0 of 16 | >= 0.90 | FAIL |
| 9 | Bad audio refused | 0.976 | 0.965 | 0.961 | >= 0.95 | pass |
| 10 | Fall with noise and compression | not measured | 0.086 | 0.060 | <= 0.05 | FAIL |
| 11 | Same score on three runs | 1.000 | 1.000 | 1.000 | = 1.0 | pass |
| 15 | Low-rated words caught | 0.167 | 0.317 | 0.375 | >= 0.50 | FAIL |
| 16 | Spread of scores | 0.787 | 0.793 | 0.891 | >= 0.50 | pass |

## Read with care

- The same validation speakers were used in all three rounds, so these values may be too good. The 20 choosing speakers gave 0.772 for whole recordings, not 0.835.
- No validation speaker, recording or text is in the data of the 80 training speakers.
- For comparison, one expert against the other four agrees at about 0.80 for recordings and 0.76 for words, and catches about 83% of low-rated words.
- All speakers have Mandarin as their first language.
