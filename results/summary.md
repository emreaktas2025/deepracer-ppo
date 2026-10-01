| prediction | status | registered prediction |
|---|---|---|
| testbed T2 | not yet run | k=2 > k=1 (superiority); k=3 and k=4 equivalent to k=2 within ±0.05 |
| testbed T3 | not yet run | repeated equivalent to k=1 within ±0.05; ordered k=4, sighted and GRU each > k=1; shuffled between k=1 and ordered k=4 |
| testbed T4 | not yet run | on crash episodes, regressing mean crash distance on corner position gives a slope in [0.8, 1.2]; not testable if blind crash rate < 5% in any arm |
| testbed T5 | not yet run | the (k=4 − k=1) effect is present where the ceiling gap ≥ 0.10, equivalent to 0 within ±0.05 where the gap < 0.03, descriptive otherwise |
| benchmarks Acrobot-v1 | not yet run | k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4 |
| benchmarks CartPole-v1 | not yet run | k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4 |
| benchmarks LunarLander-v3 | not yet run | k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4 |
| deepracer H_capacity | not yet run | E escapes with A; D falls between C and A |
| deepracer H_dones | not yet run | F escapes |
| deepracer H_obs | not yet run | C plateaus; A and D escape and are equivalent; E does not escape; B shows at most a small effect; F does not escape |
| deepracer H_reward | not yet run | B escapes; A does not |
| deepracer geometry | not yet run | cell C's IQM endpoint within ±20% of the registered procedure's predicted step |
| deepracer none | not yet run | no cell other than P escapes |

## Clauses

Superiority: confirmed if the lower bound > 0, refuted if the upper bound <= 0, else inconclusive. Equivalence: confirmed if the CI lies inside (-m, m), refuted if it misses [-m, m], else inconclusive. A prediction is refuted if any clause is refuted and confirmed only if every clause is confirmed.

| prediction | clause | label | estimate | interval |
|---|---|---|---|---|
