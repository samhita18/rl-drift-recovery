**Back-to-back periods, no overlap**

| Method | 5% labels | 10% labels | 20% labels |
|---|---|---|---|
| Never retrain | 54.3% | 54.3% | 54.3% |
| Periodic retrain | 65.4% | 74.4% | 81.6% |
| Confidence-drop detector | 65.6% | 71.9% | 79.7% |
| Feature-drift detector | 63.8% | 71.1% | 78.8% |
| Probe-and-retrain | 64.3% | 74.4% | 81.1% |
| RL agent (PPO) | 62.2% | 68.1% | 67.1% |
| Residual RL | 57.1% | 72.1% | 80.6% |

| Method | Budget | Compared with | Difference | 95% interval | Seeds ahead |
|---|---|---|---|---|---|
| RL agent (PPO) | 5% | Probe-and-retrain | -2.1 pts | -6.3 to +2.4 | 0/5 |
| RL agent (PPO) | 10% | Feature-drift detector | -2.9 pts | -8.2 to +2.5 | 0/5 |
| RL agent (PPO) | 20% | Probe-and-retrain | -14.0 pts | -19.4 to -8.1 | 0/5 |
| Residual RL | 5% | Probe-and-retrain | -7.1 pts | -12.4 to -1.2 | 0/5 |
| Residual RL | 10% | Feature-drift detector | +1.0 pts | -2.5 to +4.8 | 3/5 |
| Residual RL | 20% | Probe-and-retrain | -0.4 pts | -2.2 to +1.1 | 3/5 |
| Never retrain | 5% | Probe-and-retrain | -9.9 pts | -15.3 to -4.6 | 0/1 |
| Never retrain | 10% | Feature-drift detector | -16.7 pts | -22.3 to -11.0 | 0/1 |
| Never retrain | 20% | Probe-and-retrain | -26.7 pts | -33.0 to -20.7 | 0/1 |

**One uninterrupted deployment**

| Method | 5% labels | 10% labels | 20% labels |
|---|---|---|---|
| Never retrain | 58.3% | 58.3% | 58.3% |
| Periodic retrain | 65.2% | 74.0% | 81.3% |
| Confidence-drop detector | 65.3% | 71.7% | 79.7% |
| Feature-drift detector | 63.3% | 70.7% | 80.0% |
| Probe-and-retrain | 63.4% | 74.1% | 80.8% |
| RL agent (PPO) | 62.0% | 68.0% | 66.9% |
| Residual RL | 56.9% | 71.8% | 80.4% |
| Best rule, tuned for this setting | 62.6% | 69.1% | 79.4% |

| Method | Budget | Compared with | Difference | 95% interval | Seeds ahead |
|---|---|---|---|---|---|
| RL agent (PPO) | 5% | Best rule, tuned for this setting | -0.6 pts | -3.5 to +2.0 | 2/5 |
| RL agent (PPO) | 10% | Best rule, tuned for this setting | -1.1 pts | -6.8 to +5.3 | 1/5 |
| RL agent (PPO) | 20% | Best rule, tuned for this setting | -12.5 pts | -17.8 to -6.8 | 0/5 |
| Residual RL | 5% | Best rule, tuned for this setting | -5.7 pts | -11.0 to -0.3 | 1/5 |
| Residual RL | 10% | Best rule, tuned for this setting | +2.7 pts | -0.4 to +6.0 | 4/5 |
| Residual RL | 20% | Best rule, tuned for this setting | +0.9 pts | -0.8 to +2.8 | 4/5 |
| Never retrain | 5% | Best rule, tuned for this setting | -4.3 pts | -8.7 to +0.2 | 0/1 |
| Never retrain | 10% | Best rule, tuned for this setting | -10.8 pts | -17.9 to -3.3 | 0/1 |
| Never retrain | 20% | Best rule, tuned for this setting | -21.2 pts | -25.1 to -17.2 | 0/1 |

| Method vs doing nothing | Budget | Difference | 95% interval | Seeds or draws ahead |
|---|---|---|---|---|
| Best rule, tuned for this setting | 5% | +4.3 pts | -0.2 to +8.7 | 20/20 |
| Best rule, tuned for this setting | 10% | +10.8 pts | +3.3 to +17.9 | 20/20 |
| Best rule, tuned for this setting | 20% | +21.2 pts | +17.2 to +25.1 | 20/20 |
| RL agent (PPO) | 5% | +3.7 pts | -0.8 to +8.3 | 5/5 |
| RL agent (PPO) | 10% | +9.8 pts | +4.5 to +14.9 | 5/5 |
| RL agent (PPO) | 20% | +8.6 pts | +1.0 to +16.6 | 3/5 |
| Residual RL | 5% | -1.4 pts | -9.3 to +6.2 | 1/5 |
| Residual RL | 10% | +13.5 pts | +8.3 to +18.7 | 5/5 |
| Residual RL | 20% | +22.1 pts | +18.3 to +26.0 | 5/5 |

- 5%: the tuned rule is `probe` {'k': 3, 'tau': 0.5, 'W': 1}, pace=False, training accuracy 72.6%, 9 retrains and 4.4% of labels on the test stream
- 10%: the tuned rule is `probe` {'k': 5, 'tau': 0.8, 'W': 1}, pace=False, training accuracy 77.8%, 22 retrains and 9.6% of labels on the test stream
- 20%: the tuned rule is `probe` {'k': 1, 'tau': 0.8, 'W': 1}, pace=True, training accuracy 82.6%, 42 retrains and 19.6% of labels on the test stream

Batches compared: 233. Repeating the previous row's true label scores 96.2%.
