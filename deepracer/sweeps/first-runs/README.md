# The two runs that started the study

These are the training logs of the two runs I compared before the study began. Both are
time-trial training on reInvent2019_wide with seed 42.

| File | Run |
|---|---|
| `stuck_run.csv` | Old reward, one frame. 300K steps. Stays at about 34 steps per episode and 12.7% of a lap. |
| `recovered_run.csv` | New reward, four frames. Logged to 560K of a 700K budget. Takes off between 420K and 480K. |

Each CSV has three columns: `tag`, `step` and `value`. The tags are the quantities the trainer
logged, such as `charts/episodic_length`, `charts/progress` and `losses/entropy`. The
`*_settings.json` files hold the settings each run recorded at start-up.

The values were extracted from the runs' TensorBoard logs without rounding or filtering. The
one logged quantity left out is simulator steps per second.

Both runs were trained with the `dones` bug. They are background for the study, not part of
its 605 runs. `python analysis/phase1_plateau_telemetry.py` prints a summary.
