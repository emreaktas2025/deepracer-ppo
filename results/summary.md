| prediction | status | registered prediction |
|---|---|---|
| testbed T2 | inconclusive | k=2 > k=1 (superiority); k=3 and k=4 equivalent to k=2 within ±0.05 |
| testbed T3 | inconclusive | repeated equivalent to k=1 within ±0.05; ordered k=4, sighted and GRU each > k=1; shuffled between k=1 and ordered k=4 |
| testbed T4 | refuted | on crash episodes, regressing mean crash distance on corner position gives a slope in [0.8, 1.2]; not testable if blind crash rate < 5% in any arm |
| testbed T5 | confirmed | the (k=4 − k=1) effect is present where the ceiling gap ≥ 0.10, equivalent to 0 within ±0.05 where the gap < 0.03, descriptive otherwise |
| benchmarks Acrobot-v1 | inconclusive | k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4 |
| benchmarks CartPole-v1 | refuted | k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4 |
| benchmarks LunarLander-v3 | refuted | k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4 |
| deepracer H_capacity | not testable | E escapes with A; D falls between C and A |
| deepracer H_dones | not testable | F escapes |
| deepracer H_obs | not testable | C plateaus; A and D escape and are equivalent; E does not escape; B shows at most a small effect; F does not escape |
| deepracer H_reward | not testable | B escapes; A does not |
| deepracer geometry | refuted | cell C's IQM endpoint within ±20% of the registered procedure's predicted step |
| deepracer none | not testable | no cell other than P escapes |

## Clauses

Superiority: confirmed if the lower bound > 0, refuted if the upper bound <= 0, else inconclusive. Equivalence: confirmed if the CI lies inside (-m, m), refuted if it misses [-m, m], else inconclusive. A prediction is refuted if any clause is refuted and confirmed only if every clause is confirmed.

| prediction | clause | label | estimate | interval |
|---|---|---|---|---|
| testbed T2 | k2 > k1 | inconclusive | -0.003127 | 95% CI [-0.03318, 0.03083] |
| testbed T2 | k3 equivalent to k2 | inconclusive | 0.04673 | 95% CI [0.01064, 0.07887] |
| testbed T2 | k4 equivalent to k2 | inconclusive | 0.07192 | 95% CI [0.0436, 0.1033] |
| testbed T3 | repeated equivalent to k1 | confirmed | -0.02067 | 95% CI [-0.04083, 0.002599] |
| testbed T3 | ordered_k4 > k1 | confirmed | 0.06879 | [0.0416, 0.1044], one-sided bounds at 0.9917 (Holm step 1, p = 9.999e-05) |
| testbed T3 | sighted_k1 > k1 | confirmed | 0.08724 | [0.05831, 0.1178], one-sided bounds at 0.9875 (Holm step 2, p = 9.999e-05) |
| testbed T3 | gru_k1 > k1 | confirmed | 0.1049 | [0.08399, 0.13], one-sided bounds at 0.975 (Holm step 3, p = 9.999e-05) |
| testbed T3 | shuffled between k1 and ordered k4 | inconclusive |  | lower side inconclusive 95% CI [-0.02061, 0.02785]; upper side confirmed 95% CI [0.04726, 0.09181] |
| testbed T4 | slope in [0.8, 1.2] | refuted | slope 0.5523 | [0.5281, 0.5776] |
| testbed T5 | inertia 0.0: k4 equivalent to k1 | confirmed | 0.005765 | 95% CI [-0.01309, 0.02437] |
| testbed T5 | inertia 0.75: k4 > k1 | confirmed | 0.2182 | 95% CI [0.2042, 0.2323] |
| testbed T5 | inertia 0.96: k4 > k1 | confirmed | 0.06879 | 95% CI [0.04689, 0.09806] |
| benchmarks Acrobot-v1 | k1 < full | confirmed | 3.464 | 95% CI [2.821, 4.389] |
| benchmarks Acrobot-v1 | k2 equivalent to full | inconclusive | -0.04845 | 95% CI [-0.06466, -0.03418] |
| benchmarks Acrobot-v1 | k4 equivalent to full | inconclusive | 0.0548 | 95% CI [0.02771, 0.07345] |
| benchmarks Acrobot-v1 | repeated equivalent to k1 | inconclusive | 0.1939 | 95% CI [-0.9419, 1.579] |
| benchmarks Acrobot-v1 | shuffled between k1 and ordered k4 | confirmed |  | lower side confirmed 95% CI [2.055, 4.058]; upper side confirmed 95% CI [0.3057, 1.21] |
| benchmarks CartPole-v1 | k1 < full | confirmed | 0.9061 | 95% CI [0.9039, 0.9087] |
| benchmarks CartPole-v1 | k2 equivalent to full | refuted | -0.1879 | 95% CI [-0.2554, -0.1291] |
| benchmarks CartPole-v1 | k4 equivalent to full | refuted | -0.2346 | 95% CI [-0.4587, -0.07816] |
| benchmarks CartPole-v1 | repeated equivalent to k1 | confirmed | -0.003746 | 95% CI [-0.007121, 0.0006006] |
| benchmarks CartPole-v1 | shuffled between k1 and ordered k4 | refuted |  | lower side refuted 95% CI [-0.03578, -0.03017]; upper side confirmed 95% CI [0.4755, 0.8604] |
| benchmarks LunarLander-v3 | k1 < full | confirmed | 1.313 | 95% CI [1.209, 1.565] |
| benchmarks LunarLander-v3 | k2 equivalent to full | refuted | -1.226 | 95% CI [-1.487, -1.122] |
| benchmarks LunarLander-v3 | k4 equivalent to full | refuted | -1.054 | 95% CI [-1.314, -0.9519] |
| benchmarks LunarLander-v3 | repeated equivalent to k1 | inconclusive | 0.07331 | 95% CI [0.02187, 0.1062] |
| benchmarks LunarLander-v3 | shuffled between k1 and ordered k4 | confirmed |  | lower side confirmed 95% CI [0.005955, 0.09598]; upper side confirmed 95% CI [0.1333, 0.2548] |
| deepracer H_obs | A escapes | descriptive | 3/5 seeds escaped |  |
| deepracer H_obs | D escapes | descriptive | 3/5 seeds escaped |  |
| deepracer H_obs | D equivalent to A | descriptive | 2.868 | 95% CI [-17.58, 19.55] |
| deepracer H_obs | E does not escape | descriptive | 4/5 seeds escaped |  |
| deepracer H_obs | B does not escape | descriptive | 2/5 seeds escaped |  |
| deepracer H_obs | F does not escape | descriptive | 5/5 seeds escaped |  |
| deepracer H_reward | B escapes | descriptive | 2/5 seeds escaped |  |
| deepracer H_reward | A does not escape | descriptive | 3/5 seeds escaped |  |
| deepracer H_capacity | E escapes | descriptive | 4/5 seeds escaped |  |
| deepracer H_capacity | A escapes | descriptive | 3/5 seeds escaped |  |
| deepracer H_capacity | D between C and A | descriptive |  | lower side inconclusive [-19.89, 28.01], one-sided bounds at 0.9833 (Holm step 3, p = 0.2814); upper side inconclusive 95% CI [-19.51, 18.45] |
| deepracer H_dones | F escapes | descriptive | 5/5 seeds escaped |  |
| deepracer none | A does not escape | descriptive | 3/5 seeds escaped |  |
| deepracer none | D does not escape | descriptive | 3/5 seeds escaped |  |
| deepracer none | E does not escape | descriptive | 4/5 seeds escaped |  |
| deepracer none | B does not escape | descriptive | 2/5 seeds escaped |  |
| deepracer none | F does not escape | descriptive | 5/5 seeds escaped |  |
| deepracer geometry | C IQM within ±20% of the prediction | refuted | C IQM 42.97 vs predicted 10.8 |  |
