# What is in this folder

Start with [`full-results.md`](full-results.md). Everything else is the record behind it.

| File or folder | What it is |
|---|---|
| [`full-results.md`](full-results.md) | Every result, how each prediction turned out, and the limits |
| [`simulator-harness.md`](simulator-harness.md) | What you need to re-run the DeepRacer part, which is the only part that needs a simulator |
| [`specs/`](specs/) | The experiment designs. The last one, Revision 8, is the design the 605 runs followed |
| [`exploratory/`](exploratory/) | The plan and report for the check of the bug in my small environment, done after the main results were in |
| [`findings/`](findings/) | A write-up of why an early version of the small environment did not work |
| [`figures/`](figures/) | The figure used in the main README |

The predictions and decision rules that were fixed before the runs are not here. For the 605
runs they are in [`../protocol/`](../protocol/), frozen at the tag `prereg-v8`. For the study
of the bug on CartPole, Acrobot and LunarLander they are at the top of
[`../analysis/reset_main.py`](../analysis/reset_main.py), frozen at the tag `prereg-resets-v1`.
