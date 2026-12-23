# Live retriever: effect of the cross-encoder

47 ranking queries. The live retriever applies the query parser's filters, then ranks by dense similarity (plus numeric closeness); with the reranker the top 30 of that ranking are reordered by the cross-encoder. Both runs return 10 events. Queries with numeric targets are not reranked. Relevance comes from the metadata grading rules.

| Retriever | nDCG@10 |
|---|---|
| Parser filters + dense | 0.600 |
| + cross-encoder on the top 30 | 0.655 |

Paired difference +0.055 (95% bootstrap interval +0.007 to +0.106); wins / ties / losses 22 / 16 / 9. Order changed on 44 of 47 queries; 0 queries returned fewer than 10 events.

| Query | Without | With | 
|---|---|---|
| emergency rate cuts in a crisis | 0.77 | 0.81 |
| aggressive large tightening moves | 0.52 | 0.44 |
| the Fed raised rates while inflation was very high | 0.35 | 0.64 |
| the Fed cut rates while inflation was low | 0.52 | 0.53 |
| periods of runaway inflation while the central bank was tightening | 0.02 | 0.19 |
| deflation scare with very low inflation | 0.00 | 0.00 |
| inflation cooling as the central bank lowers rates | 0.62 | 0.33 |
| inflation reports that surprised to the upside while rates were rising | 0.38 | 0.38 |
| soft inflation data when the Fed was standing still | 0.28 | 0.63 |
| high inflation while the Fed held rates steady | 0.00 | 0.00 |
| inflation roughly in line with the recent trend | 1.00 | 1.00 |
| inflation surprised to the upside while the central bank was raising rates | 1.00 | 1.00 |
| cooler than usual inflation reading in the middle of an easing cycle | 1.00 | 1.00 |
| inflation running near nine percent year over year | 0.00 | 0.00 |
| price growth close to zero, deflation worries | 0.00 | 0.13 |
| very strong monthly price jump of more than 0.6 percent | 0.44 | 0.18 |
| hot inflation report during the 2022 tightening | 0.91 | 0.91 |
| inflation in line with trend while the Fed was hiking | 1.00 | 1.00 |
| cold inflation print while rates were rising | 0.78 | 0.47 |
| price pressures building in 2021 with rates near zero | 0.99 | 0.88 |
| soft inflation data after the 2020 pandemic shock | 0.50 | 0.57 |
| inflation above six percent | 0.00 | 0.22 |
| hot inflation reading during the 2008 oil price spike | 1.00 | 1.00 |
| cold inflation during the global financial crisis | 0.36 | 0.36 |
| hot inflation when the policy rate was above five percent | 0.38 | 0.83 |
| inflation in line with trend while rates were steady near zero | 0.72 | 0.48 |
| cooling inflation prints while price growth was still above four percent | 0.38 | 0.60 |
| half point rate reduction | 0.74 | 0.72 |
| quarter point rate reduction | 0.43 | 0.76 |
| the Fed tightened policy in 2022 | 0.55 | 1.00 |
| gradual tightening between 2004 and 2006 | 0.00 | 0.14 |
| emergency easing as the 2008 financial crisis hit | 0.81 | 0.84 |
| rate cuts after the dot-com bust in 2001 | 1.00 | 1.00 |
| liftoff: first hikes from near-zero rates | 0.93 | 0.71 |
| the Fed hiked while inflation was above seven percent | 0.41 | 0.54 |
| the Fed cut while inflation was above three percent | 0.62 | 0.73 |
| insurance rate cuts in 2019 | 1.00 | 1.00 |
| tightening when the policy rate was already above five percent | 0.28 | 0.67 |
| rate increases in 2000 near the dot-com peak | 1.00 | 1.00 |
| cuts in 2007 as the housing market weakened | 0.79 | 0.95 |
| rate increases in 2017 and 2018 | 0.96 | 1.00 |
| a 75 basis point hike with inflation above 8 percent | 0.00 | 0.31 |
| a 50 basis point cut when rates were above 3 percent | 0.89 | 0.93 |
| a very large cut of 75 basis points or more | 0.84 | 0.91 |
