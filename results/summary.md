
## Elec2 (electricity market, 1 batch = 1 day)

Mean accuracy over every 120-batch deployment period of the held-out stream (last 40%), at the same label budget.
RL: mean ± std over 5 seeds. Baselines: tuned on the training stream, deterministic.

| Method | 5% labels | 10% labels | 20% labels |
|---|---|---|---|
| Never retrain | 0.670 | 0.670 | 0.670 |
| Periodic retrain | 0.691 | 0.689 | 0.701 |
| Confidence-drop detector | 0.686 | 0.690 | 0.692 |
| Feature-drift detector | 0.690 | 0.693 | 0.696 |
| Probe-and-retrain | 0.691 | 0.693 | 0.713 |
| Hindsight trigger (cheats) | 0.691 | 0.696 | 0.722 |
| **RL agent (PPO)** | 0.691 ± 0.000 | 0.695 ± 0.000 | 0.713 ± 0.001 |
| **Residual RL (starts as the periodic rule, learns timing)** | 0.691 ± 0.000 | 0.687 ± 0.004 | 0.701 ± 0.000 |

**Each agent vs the best non-cheating baseline** (accuracy difference per test period, averaged over seeds; best baseline = best TRAINING score, as a practitioner would choose; the periods overlap, so the uncertainty is worked out separately in results/continuous_*.md)

| Agent | Budget | Best baseline (by train) | Agent − baseline | seeds ahead |
|---|---|---|---|---|
| RL agent | 5% | Periodic retrain (0.691) | +0.000 | 0/5 |
| RL agent | 10% | Periodic retrain (0.689) | +0.005 | 5/5 |
| RL agent | 20% | Periodic retrain (0.701) | +0.012 | 5/5 |
| Residual RL | 5% | Periodic retrain (0.691) | +0.000 | 0/5 |
| Residual RL | 10% | Periodic retrain (0.689) | -0.003 | 0/5 |
| Residual RL | 20% | Periodic retrain (0.701) | +0.000 | 0/5 |

**How each method spends the budget (per 120-batch period, 10% budget)**

| Method | Retrains | Probes | Labels used |
|---|---|---|---|
| Never retrain | 0.0 | 0.0 | 0.000 |
| Periodic retrain | 4.0 | 0.0 | 0.100 |
| Confidence-drop detector | 1.8 | 0.0 | 0.056 |
| Feature-drift detector | 5.8 | 0.0 | 0.099 |
| Probe-and-retrain | 4.4 | 7.4 | 0.100 |
| Hindsight trigger (cheats) | 5.2 | 0.0 | 0.088 |
| RL agent | 12.0 | 0.0 | 0.100 |
| Residual RL | 7.2 | 0.0 | 0.100 |

**Ablations (10% budget, 5 seeds each)**

| Variant | Test accuracy |
|---|---|
| RL agent (full) | 0.695 ± 0.000 |
| no probe action | 0.695 ± 0.000 |
| no label-free signals | 0.695 ± 0.000 |
| myopic (γ = 0) | 0.683 ± 0.000 |

## Covertype (forest cover, 1 batch = 1,000 records)

Mean accuracy over every 120-batch deployment period of the held-out stream (last 40%), at the same label budget.
RL: mean ± std over 5 seeds. Baselines: tuned on the training stream, deterministic.

| Method | 5% labels | 10% labels | 20% labels |
|---|---|---|---|
| Never retrain | 0.570 | 0.570 | 0.570 |
| Periodic retrain | 0.686 | 0.757 | 0.818 |
| Confidence-drop detector | 0.669 | 0.714 | 0.800 |
| Feature-drift detector | 0.664 | 0.742 | 0.788 |
| Probe-and-retrain | 0.658 | 0.735 | 0.815 |
| Hindsight trigger (cheats) | 0.662 | 0.742 | 0.821 |
| **RL agent (PPO)** | 0.637 ± 0.012 | 0.685 ± 0.015 | 0.692 ± 0.074 |
| **Residual RL (starts as the periodic rule, learns timing)** | 0.625 ± 0.021 | 0.735 ± 0.027 | 0.806 ± 0.016 |

**Each agent vs the best non-cheating baseline** (accuracy difference per test period, averaged over seeds; best baseline = best TRAINING score, as a practitioner would choose; the periods overlap, so the uncertainty is worked out separately in results/continuous_*.md)

| Agent | Budget | Best baseline (by train) | Agent − baseline | seeds ahead |
|---|---|---|---|---|
| RL agent | 5% | Probe-and-retrain (0.658) | -0.021 | 0/5 |
| RL agent | 10% | Feature-drift detector (0.742) | -0.057 | 0/5 |
| RL agent | 20% | Probe-and-retrain (0.815) | -0.123 | 0/5 |
| Residual RL | 5% | Probe-and-retrain (0.658) | -0.033 | 1/5 |
| Residual RL | 10% | Feature-drift detector (0.742) | -0.008 | 3/5 |
| Residual RL | 20% | Probe-and-retrain (0.815) | -0.009 | 2/5 |

**How each method spends the budget (per 120-batch period, 10% budget)**

| Method | Retrains | Probes | Labels used |
|---|---|---|---|
| Never retrain | 0.0 | 0.0 | 0.000 |
| Periodic retrain | 12.0 | 0.0 | 0.100 |
| Confidence-drop detector | 11.6 | 0.0 | 0.097 |
| Feature-drift detector | 11.8 | 0.0 | 0.099 |
| Probe-and-retrain | 11.0 | 17.0 | 0.095 |
| Hindsight trigger (cheats) | 12.0 | 0.0 | 0.100 |
| RL agent | 11.5 | 4.6 | 0.096 |
| Residual RL | 11.8 | 0.2 | 0.098 |
