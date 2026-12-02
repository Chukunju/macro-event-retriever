# What an ungrounded model remembers

The same Gemini model, asked for specific day-0 S&P 500 moves with **no records provided**. Ground truth is this project's own dataset (SPY ETF closes), so small gaps against index figures are expected, especially on volatile days.

Events answered: **11**
- Mean absolute error of the model: **0.35 percentage points** (guessing 0% every time would give 1.38)
- Within 0.25 points of the dataset: **73%**; within 0.5 points: **73%**
- Correct direction (up or down): **82%**

| Event | Date | Dataset | Model | Error | Stated confidence |
|---|---|---|---|---|---|
| CPI-2022-07-13 | 2022-07-13 | -0.53% | -0.45% | 0.08 | high |
| CPI-2022-06-10 | 2022-06-10 | -2.90% | -2.91% | 0.01 | high |
| FOMC-2022-03-16 | 2022-03-16 | +2.22% | +2.24% | 0.02 | high |
| FOMC-2022-09-21 | 2022-09-21 | -1.74% | -1.71% | 0.03 | high |
| FOMC-2024-09-18 | 2024-09-18 | -0.30% | -0.29% | 0.01 | high |
| FOMC-2008-01-30 | 2008-01-30 | -0.74% | +0.56% | 1.30 | medium |
| FOMC-2001-01-03 | 2001-01-03 | +4.80% | +5.00% | 0.20 | high |
| CPI-2001-09-18 | 2001-09-18 | -0.24% | -0.96% | 0.72 | medium |
| CPI-2003-01-16 | 2003-01-16 | -0.41% | +1.02% | 1.43 | low |
| CPI-2019-10-10 | 2019-10-10 | +0.68% | +0.64% | 0.04 | medium |
| CPI-2023-10-12 | 2023-10-12 | -0.61% | -0.63% | 0.02 | high |

- Stated confidence **high**: 7 answers, mean error 0.05
- Stated confidence **medium**: 3 answers, mean error 0.68
- Stated confidence **low**: 1 answers, mean error 1.43

The grounded system copies figures from retrieved records, and the validator rejects any number that is not in them, so its error against the dataset is zero by construction. That is a property of the design, not evidence about market behaviour. The point of this table is what the model does without records.
