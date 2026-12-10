# Training-data selection: does it help?

* fair Pd = cars found at the same false-alarm rate for every method (0.001)
* gap closed = how much of the drop from 'cars in the learning data' is recovered
  (0% = no help, 100% = as good as perfect selection, below 0% = it made things worse)
* each table uses exactly the same recordings and conditions in every column

## Main comparison

* Recordings (12): bin0_Raw_0.bin, bin1_Raw_0.bin, bin2_Raw_0.bin, bin3_Raw_0.bin, bin4_Raw_0.bin, bin5_Raw_0.bin, bin6_Raw_0.bin, bin7_Raw_0.bin, bin8_Raw_0.bin, bin9_Raw_0.bin, bin10_Raw_0.bin, bin11_Raw_0.bin
* Conditions: 24

### 1. Fair Pd, all conditions

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) | GIP textbook gap closed | GIP tuned gap closed | AI gap closed | oracle (answer-key flagging) gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| nonadaptive | 0.61 | 0.61 | - | - | - | - | - | - | - | - |
| efa | 0.72 | 0.63 | - | - | - | - | - | - | - | - |
| jdl | 0.73 | 0.65 | - | - | - | - | - | - | - | - |
| pc | 0.78 | 0.55 | 0.62 | 0.60 | 0.77 | 0.78 | 29% | 19% | 95% | 99% |
| mvdr | 0.80 | 0.71 | 0.74 | 0.73 | 0.80 | 0.80 | 33% | 22% | 98% | 98% |
| nscm | 0.78 | 0.73 | 0.75 | 0.74 | 0.77 | 0.77 | 33% | 31% | 82% | 88% |

### 2. Fair Pd, fake-car strength -21 dB

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) | GIP textbook gap closed | GIP tuned gap closed | AI gap closed | oracle (answer-key flagging) gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| nonadaptive | 0.57 | 0.57 | - | - | - | - | - | - | - | - |
| efa | 0.69 | 0.60 | - | - | - | - | - | - | - | - |
| jdl | 0.69 | 0.62 | - | - | - | - | - | - | - | - |
| pc | 0.76 | 0.55 | 0.61 | 0.59 | 0.75 | 0.76 | 27% | 17% | 96% | 99% |
| mvdr | 0.77 | 0.69 | 0.71 | 0.70 | 0.77 | 0.77 | 29% | 20% | 96% | 98% |
| nscm | 0.74 | 0.69 | 0.70 | 0.70 | 0.73 | 0.73 | 28% | 28% | 77% | 84% |

### 2. Fair Pd, fake-car strength -18 dB

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) | GIP textbook gap closed | GIP tuned gap closed | AI gap closed | oracle (answer-key flagging) gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| nonadaptive | 0.62 | 0.62 | - | - | - | - | - | - | - | - |
| efa | 0.73 | 0.64 | - | - | - | - | - | - | - | - |
| jdl | 0.73 | 0.66 | - | - | - | - | - | - | - | - |
| pc | 0.79 | 0.55 | 0.62 | 0.60 | 0.78 | 0.79 | 30% | 19% | 95% | 99% |
| mvdr | 0.80 | 0.71 | 0.74 | 0.73 | 0.80 | 0.80 | 34% | 23% | 98% | 99% |
| nscm | 0.78 | 0.74 | 0.75 | 0.75 | 0.77 | 0.78 | 33% | 31% | 82% | 89% |

### 2. Fair Pd, fake-car strength -15 dB

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) | GIP textbook gap closed | GIP tuned gap closed | AI gap closed | oracle (answer-key flagging) gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| nonadaptive | 0.65 | 0.65 | - | - | - | - | - | - | - | - |
| efa | 0.75 | 0.66 | - | - | - | - | - | - | - | - |
| jdl | 0.76 | 0.68 | - | - | - | - | - | - | - | - |
| pc | 0.80 | 0.56 | 0.64 | 0.61 | 0.79 | 0.80 | 31% | 20% | 95% | 100% |
| mvdr | 0.82 | 0.73 | 0.76 | 0.75 | 0.82 | 0.82 | 36% | 25% | 99% | 99% |
| nscm | 0.81 | 0.77 | 0.78 | 0.78 | 0.80 | 0.80 | 38% | 35% | 88% | 92% |

### 3. Fair Pd, road highway

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) | GIP textbook gap closed | GIP tuned gap closed | AI gap closed | oracle (answer-key flagging) gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| nonadaptive | 0.70 | 0.70 | - | - | - | - | - | - | - | - |
| efa | 0.79 | 0.72 | - | - | - | - | - | - | - | - |
| jdl | 0.79 | 0.73 | - | - | - | - | - | - | - | - |
| pc | 0.82 | 0.61 | 0.69 | 0.66 | 0.82 | 0.82 | 37% | 24% | 99% | 100% |
| mvdr | 0.83 | 0.77 | 0.80 | 0.79 | 0.83 | 0.83 | 52% | 35% | 103% | 100% |
| nscm | 0.83 | 0.82 | 0.83 | 0.83 | 0.83 | 0.83 | 67% | 65% | 84% | 86% |

### 3. Fair Pd, road highway_hard

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) | GIP textbook gap closed | GIP tuned gap closed | AI gap closed | oracle (answer-key flagging) gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| nonadaptive | 0.53 | 0.53 | - | - | - | - | - | - | - | - |
| efa | 0.66 | 0.54 | - | - | - | - | - | - | - | - |
| jdl | 0.66 | 0.57 | - | - | - | - | - | - | - | - |
| pc | 0.75 | 0.50 | 0.56 | 0.54 | 0.73 | 0.75 | 23% | 15% | 92% | 99% |
| mvdr | 0.76 | 0.65 | 0.68 | 0.67 | 0.76 | 0.76 | 22% | 15% | 94% | 98% |
| nscm | 0.72 | 0.64 | 0.66 | 0.66 | 0.70 | 0.71 | 25% | 23% | 82% | 88% |

### 4. MDV (m/s, lower is better)

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) |
|---|---|---|---|---|---|---|
| nonadaptive | 17.4 | 17.4 | - | - | - | - |
| efa | 9.4 | 11.5 | - | - | - | - |
| jdl | 9.3 | 11.4 | - | - | - | - |
| pc | 8.2 | 10.4 | 10.2 | 10.4 | 9.3 | 8.2 |
| mvdr | 7.5 | 8.6 | 8.6 | 8.6 | 7.9 | 7.6 |
| nscm | 11.9 | 12.2 | 15.3 | 13.9 | 14.7 | 13.7 |

### 5. Ghost rate (lower is better)

| method | perfect (ceiling) | none (floor) | GIP textbook | GIP tuned | AI | oracle (answer-key flagging) |
|---|---|---|---|---|---|---|
| nonadaptive | 0.0129 | 0.0129 | - | - | - | - |
| efa | 0.0176 | 0.0167 | - | - | - | - |
| jdl | 0.0356 | 0.0306 | - | - | - | - |
| pc | 0.0787 | 0.0711 | 0.0706 | 0.0707 | 0.0784 | 0.0780 |
| mvdr | 0.0785 | 0.0629 | 0.0639 | 0.0635 | 0.0762 | 0.0780 |
| nscm | 0.0747 | 0.0630 | 0.0638 | 0.0636 | 0.0733 | 0.0736 |

### 6. What the selection removed (test frames, average)

| selection | learning snapshots removed | car snapshots removed | car-free snapshots removed |
|---|---|---|---|
| GIP textbook | 12.6% | 28.1% | 8.5% |
| GIP tuned | 7.6% | 17.7% | 4.9% |
| AI | 22.2% | 73.2% | 8.5% |
| oracle (answer-key flagging) | 21.1% | 100.0% | 0.0% |

### 7. Consistency: on how many recordings is it better (fair Pd, all conditions)?

| method | GIP textbook > none (floor) | GIP tuned > none (floor) | AI > none (floor) | oracle (answer-key flagging) > none (floor) | AI > GIP tuned |
|---|---|---|---|---|---|
| pc | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| mvdr | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| nscm | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
