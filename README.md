# From Close to Open: Execution Timing and Turnover in a Machine Learning Backtest of Indian Equities

A daily equity-ranking model may use a completed closing bar to generate a signal while its backtest assumes that the portfolio trades at that same close. I measure how this execution assumption changes reported performance for a machine learning strategy across 187 Indian equities.

The main comparison holds portfolio weights and the transaction-cost rules fixed across 461 matched signal dates. It compares the assumption of a full fill at the signal-day close with simulated entry at the next session’s open. I repeat the comparison across the original specification and six retrained variants, and use a paired block bootstrap to quantify uncertainty.

In the corrected sample, annualized net Sharpe falls from 1.24 at the close to −0.64 at the next open. The paired 95% interval for the difference is [1.28, 2.56]; the separate interval for next-open Sharpe is [−2.55, 1.23]. Across specifications, the reduction ranges from 1.09 to 1.88 points. The first overnight gap accounts for 74.4% of gross close-to-close return. The ranking retains a weak positive association with open-to-open returns, but modeled costs exceed gross returns in the main next-open comparison.

The study shows why an equity backtest should report when signals become available and when trades are assumed to occur. Historical bars do not establish attainable live fills, and portfolio calibration overlaps the evaluation period. The evidence supports a timing penalty in this sample, not a general claim about next-open profitability.
