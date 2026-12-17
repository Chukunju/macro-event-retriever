# Ranking evaluation

47 queries over 396 events, graded relevance (2 = fully relevant, 1 = partly). Precision, recall and MRR count only fully relevant events. These are free-text queries with no filters, so this tests the retrieval component on its own.

Random ordering would give precision@5 of about 0.04.

| System | Precision@5 | Recall@20 | MRR | nDCG@10 |
|---|---|---|---|---|
| Dense (MiniLM) | 0.28 | 0.42 | 0.45 | 0.45 |
| BM25 | 0.20 | 0.36 | 0.27 | 0.30 |
| Hybrid (RRF) | 0.29 | 0.42 | 0.38 | 0.41 |
| Hybrid + cross-encoder | 0.40 | 0.46 | 0.57 | 0.56 |

Difference in nDCG@10 against dense (paired over queries; 95% bootstrap interval; the last column is the mean when each single query is left out in turn):

| System | Mean difference | 95% interval | Wins / ties / losses | Leave-one-out range |
|---|---|---|---|---|
| BM25 | -0.14 | -0.27 to -0.02 | 12 / 6 / 29 | -0.16 to -0.12 |
| Hybrid (RRF) | -0.03 | -0.12 to +0.06 | 16 / 9 / 22 | -0.05 to -0.01 |
| Hybrid + cross-encoder | +0.11 | +0.04 to +0.20 | 22 / 11 / 14 | +0.09 to +0.13 |

nDCG@10 per query:

| Query | Relevant events | Dense (MiniLM) | BM25 | Hybrid (RRF) | Hybrid + cross-encoder |
|---|---|---|---|---|---|
| emergency rate cuts in a crisis | 19 | 0.77 | 0.00 | 0.00 | 0.60 |
| aggressive large tightening moves | 7 | 0.52 | 0.17 | 0.52 | 0.66 |
| small quarter point rate increases | 34 | 1.00 | 0.40 | 0.94 | 1.00 |
| the Fed raised rates while inflation was very high | 9 | 0.00 | 0.35 | 0.29 | 0.35 |
| the Fed cut rates while inflation was low | 11 | 0.52 | 0.33 | 0.39 | 0.48 |
| periods of runaway inflation while the central bank was tightening | 12 | 0.02 | 0.00 | 0.00 | 0.03 |
| deflation scare with very low inflation | 33 | 0.00 | 0.24 | 0.02 | 0.00 |
| inflation cooling as the central bank lowers rates | 21 | 0.31 | 0.12 | 0.07 | 0.22 |
| inflation reports that surprised to the upside while rates were rising | 31 | 0.33 | 0.00 | 0.26 | 0.21 |
| soft inflation data when the Fed was standing still | 46 | 0.28 | 0.69 | 0.62 | 0.57 |
| high inflation while the Fed held rates steady | 11 | 0.29 | 0.00 | 0.07 | 0.06 |
| inflation roughly in line with the recent trend | 91 | 0.08 | 1.00 | 0.94 | 1.00 |
| inflation surprised to the upside while the central bank was raising rates | 31 | 0.40 | 0.00 | 0.25 | 0.00 |
| cooler than usual inflation reading in the middle of an easing cycle | 21 | 0.22 | 0.72 | 0.40 | 0.82 |
| inflation running near nine percent year over year | 3 | 0.00 | 0.00 | 0.00 | 0.00 |
| price growth close to zero, deflation worries | 24 | 0.00 | 0.00 | 0.00 | 0.00 |
| very strong monthly price jump of more than 0.6 percent | 33 | 0.44 | 0.00 | 0.00 | 0.00 |
| hot inflation report during the 2022 tightening | 4 | 1.00 | 0.93 | 1.00 | 1.00 |
| inflation in line with trend while the Fed was hiking | 24 | 0.43 | 1.00 | 1.00 | 1.00 |
| cold inflation print while rates were rising | 39 | 0.07 | 0.12 | 0.05 | 0.18 |
| price pressures building in 2021 with rates near zero | 7 | 0.99 | 0.82 | 0.93 | 0.98 |
| soft inflation data after the 2020 pandemic shock | 3 | 0.50 | 0.84 | 0.77 | 0.76 |
| inflation above six percent | 17 | 0.00 | 0.00 | 0.00 | 0.00 |
| hot inflation reading during the 2008 oil price spike | 4 | 1.00 | 0.92 | 1.00 | 1.00 |
| cold inflation during the global financial crisis | 8 | 0.13 | 0.20 | 0.15 | 0.36 |
| hot inflation when the policy rate was above five percent | 16 | 0.38 | 0.37 | 0.33 | 0.71 |
| inflation in line with trend while rates were steady near zero | 25 | 0.62 | 0.47 | 0.61 | 0.59 |
| cooling inflation prints while price growth was still above four percent | 16 | 0.07 | 0.18 | 0.12 | 0.29 |
| the Fed raised rates by three quarters of a point | 4 | 0.47 | 0.47 | 0.47 | 0.68 |
| half point rate reduction | 15 | 0.74 | 0.48 | 0.88 | 0.80 |
| quarter point rate reduction | 15 | 0.43 | 0.38 | 0.48 | 0.50 |
| the Fed tightened policy in 2022 | 7 | 0.53 | 0.00 | 0.44 | 0.95 |
| gradual tightening between 2004 and 2006 | 17 | 0.00 | 0.00 | 0.07 | 0.00 |
| emergency easing as the 2008 financial crisis hit | 7 | 0.81 | 0.00 | 0.28 | 0.86 |
| rate cuts after the dot-com bust in 2001 | 11 | 1.00 | 0.00 | 1.00 | 1.00 |
| liftoff: first hikes from near-zero rates | 3 | 0.93 | 0.00 | 0.00 | 0.90 |
| the Fed hiked while inflation was above seven percent | 6 | 0.15 | 0.00 | 0.00 | 0.09 |
| the Fed cut while inflation was above three percent | 12 | 0.62 | 0.55 | 0.63 | 0.73 |
| a half point rate increase | 3 | 0.60 | 0.00 | 0.13 | 0.59 |
| insurance rate cuts in 2019 | 3 | 1.00 | 0.00 | 0.73 | 1.00 |
| tightening when the policy rate was already above five percent | 8 | 0.29 | 0.00 | 0.02 | 0.25 |
| rate increases in 2000 near the dot-com peak | 3 | 0.46 | 0.00 | 0.34 | 0.73 |
| cuts in 2007 as the housing market weakened | 3 | 0.79 | 0.00 | 0.70 | 0.79 |
| rate increases in 2017 and 2018 | 7 | 0.00 | 0.00 | 0.00 | 0.65 |
| a 75 basis point hike with inflation above 8 percent | 4 | 0.00 | 0.91 | 0.64 | 1.00 |
| a 50 basis point cut when rates were above 3 percent | 9 | 0.89 | 0.90 | 0.90 | 0.89 |
| a very large cut of 75 basis points or more | 4 | 0.84 | 0.71 | 0.90 | 0.97 |
