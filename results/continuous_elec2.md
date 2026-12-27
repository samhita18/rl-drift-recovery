**Back-to-back periods, no overlap**

| Method | 5% labels | 10% labels | 20% labels |
|---|---|---|---|
| Never retrain | 68.2% | 68.2% | 68.2% |
| Periodic retrain | 70.7% | 67.0% | 70.0% |
| Confidence-drop detector | 71.0% | 72.4% | 72.3% |
| Feature-drift detector | 70.8% | 69.7% | 69.6% |
| Probe-and-retrain | 70.6% | 69.5% | 69.7% |
| RL agent (PPO) | 70.7% | 70.0% | 73.9% |
| Residual RL | 70.7% | 66.4% | 70.0% |

| Method | Budget | Compared with | Difference | 95% interval | Seeds ahead |
|---|---|---|---|---|---|
| RL agent (PPO) | 5% | Periodic retrain | +0.0 pts | +0.0 to +0.0 | 0/5 |
| RL agent (PPO) | 10% | Periodic retrain | +3.1 pts | +0.5 to +5.6 | 5/5 |
| RL agent (PPO) | 20% | Periodic retrain | +3.8 pts | -0.1 to +8.5 | 5/5 |
| Residual RL | 5% | Periodic retrain | +0.0 pts | +0.0 to +0.0 | 0/5 |
| Residual RL | 10% | Periodic retrain | -0.6 pts | -3.0 to +1.9 | 0/5 |
| Residual RL | 20% | Periodic retrain | +0.0 pts | +0.0 to +0.0 | 0/5 |
| Never retrain | 5% | Periodic retrain | -2.5 pts | -4.9 to -0.3 | 0/1 |
| Never retrain | 10% | Periodic retrain | +1.3 pts | -1.6 to +4.1 | 1/1 |
| Never retrain | 20% | Periodic retrain | -1.8 pts | -5.6 to +1.5 | 0/1 |

**One uninterrupted deployment**

| Method | 5% labels | 10% labels | 20% labels |
|---|---|---|---|
| Never retrain | 67.5% | 67.5% | 67.5% |
| Periodic retrain | 65.9% | 66.7% | 72.2% |
| Confidence-drop detector | 67.5% | 67.5% | 67.5% |
| Feature-drift detector | 65.8% | 65.1% | 73.3% |
| Probe-and-retrain | 65.7% | 66.1% | 67.5% |
| RL agent (PPO) | 66.9% | 68.8% | 70.9% |
| Residual RL | 65.9% | 66.4% | 72.2% |
| Best rule, tuned for this setting | 66.3% | 65.3% | 72.5% |

| Method | Budget | Compared with | Difference | 95% interval | Seeds ahead |
|---|---|---|---|---|---|
| RL agent (PPO) | 5% | Best rule, tuned for this setting | +0.6 pts | -4.6 to +5.9 | 1/5 |
| RL agent (PPO) | 10% | Best rule, tuned for this setting | +3.4 pts | +0.4 to +6.4 | 3/5 |
| RL agent (PPO) | 20% | Best rule, tuned for this setting | -1.5 pts | -5.1 to +1.6 | 1/5 |
| Residual RL | 5% | Best rule, tuned for this setting | -0.5 pts | -6.6 to +5.7 | 0/5 |
| Residual RL | 10% | Best rule, tuned for this setting | +1.0 pts | -2.4 to +4.3 | 5/5 |
| Residual RL | 20% | Best rule, tuned for this setting | -0.3 pts | -4.5 to +3.3 | 0/5 |
| Never retrain | 5% | Best rule, tuned for this setting | +1.2 pts | -4.9 to +7.4 | 1/1 |
| Never retrain | 10% | Best rule, tuned for this setting | +2.2 pts | -0.2 to +4.5 | 1/1 |
| Never retrain | 20% | Best rule, tuned for this setting | -4.9 pts | -8.7 to -1.5 | 0/1 |

| Method vs doing nothing | Budget | Difference | 95% interval | Seeds or draws ahead |
|---|---|---|---|---|
| Best rule, tuned for this setting | 5% | -1.2 pts | -7.4 to +4.9 | 10/20 |
| Best rule, tuned for this setting | 10% | -2.2 pts | -4.5 to +0.2 | 2/20 |
| Best rule, tuned for this setting | 20% | +4.9 pts | +1.5 to +8.7 | 20/20 |
| RL agent (PPO) | 5% | -0.6 pts | -2.1 to +0.9 | 1/5 |
| RL agent (PPO) | 10% | +1.3 pts | -1.3 to +3.9 | 3/5 |
| RL agent (PPO) | 20% | +3.4 pts | -1.7 to +8.3 | 4/5 |
| Residual RL | 5% | -1.6 pts | -3.0 to -0.3 | 0/5 |
| Residual RL | 10% | -1.1 pts | -4.5 to +2.4 | 0/5 |
| Residual RL | 20% | +4.7 pts | -1.5 to +10.7 | 5/5 |

- 5%: the tuned rule is `probe` {'k': 3, 'tau': 0.5, 'W': 1}, pace=False, training accuracy 78.4%, 8 retrains and 5.0% of labels on the test stream
- 10%: the tuned rule is `probe` {'k': 1, 'tau': 0.6, 'W': 3}, pace=False, training accuracy 78.8%, 9 retrains and 10.0% of labels on the test stream
- 20%: the tuned rule is `probe` {'k': 3, 'tau': 0.8, 'W': 7}, pace=False, training accuracy 79.7%, 12 retrains and 19.8% of labels on the test stream

Batches compared: 360. Repeating the previous row's true label scores 85.9%.
