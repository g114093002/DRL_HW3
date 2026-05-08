# Deep Reinforcement Learning HW3: DQN and Variants

This repository is my Homework 3 implementation for **Naive DQN and DQN variants**. The project is based on the GridWorld/DQN example from *Deep Reinforcement Learning in Action* and extends it into a reusable Python project with experiment scripts, model variants, reports, and a Streamlit dashboard.

Important naming note:

In this project, `--agent dqn` means **Naive DQN / Basic DQN**. It is the baseline DQN used for HW3-1. The enhanced variants are selected separately with `--agent double`, `--agent dueling`, and `--agent rainbow`.

Reference repository:

https://github.com/DeepReinforcementLearning/DeepReinforcementLearningInAction/tree/master

The original book code is mostly written as Jupyter Notebook snippets. For this homework, I reorganized the idea into normal Python modules so the experiments can be trained, compared, reproduced, and visualized more easily.

---

## Homework Scope

### HW3-1: Naive DQN for Static Mode

Goal: run and understand the basic DQN implementation in an easy deterministic environment.

Implemented:

- Naive DQN / Basic DQN baseline
- Epsilon-greedy exploration
- Experience Replay Buffer
- Target network
- Huber loss
- Static GridWorld mode
- Short understanding report

Main command:

```powershell
python train.py --agent dqn --mode static --episodes 300
```

### HW3-2: Enhanced DQN Variants for Player Mode

Goal: implement and compare DQN improvements in a harder environment where the player starts at a random location.

Implemented:

- Double DQN
- Dueling DQN
- Player-randomized GridWorld mode
- CSV logging for comparison
- Streamlit visualization

Main commands:

```powershell
python train.py --agent double --mode player --episodes 500
python train.py --agent dueling --mode player --episodes 500
```

### HW3-3: Enhanced DQN for Random Mode With Training Tips

Goal: train DQN in the hardest environment where all objects are randomly initialized, and add training tricks for stability.

Implemented training techniques:

- Replay buffer
- Target network update
- Gradient clipping
- Learning-rate scheduling
- Huber loss instead of plain MSE
- Slower epsilon decay

Also included:

- PyTorch Lightning conversion of the DQN model in `src/lightning_dqn.py`

Main command:

```powershell
python train.py --agent dqn --mode random --episodes 800
```

### HW3-4 Bonus: Rainbow DQN for Random Mode

Goal: solve Random Mode GridWorld with a Rainbow-style DQN.

Implemented Rainbow-style components:

- Double DQN target
- Dueling architecture
- Prioritized Experience Replay
- Distributional DQN / C51-style value distribution
- Target network
- Gradient clipping

Main command:

```powershell
python train.py --agent rainbow --mode random --episodes 1000
```

---

## Project Structure

```text
DRL_HW3/
+-- README.md
+-- requirements.txt
+-- train.py
+-- streamlit_app.py
+-- src/
|   +-- __init__.py
|   +-- gridworld.py
|   +-- dqn_agents.py
|   +-- lightning_dqn.py
+-- reports/
|   +-- understanding_report.md
|   +-- analysis_and_how_to.md
+-- runs/
    +-- dqn_static_seed7.csv
    +-- double_player_seed7.csv
    +-- dueling_player_seed7.csv
    +-- rainbow_random_seed7.csv
```

### Important Files

| File | Description |
|---|---|
| `src/gridworld.py` | GridWorld environment adapted from DRL in Action. Supports `static`, `player`, and `random` modes. |
| `src/dqn_agents.py` | Naive DQN baseline, replay buffers, Double DQN, Dueling DQN, Rainbow-style DQN, and training loop. |
| `src/lightning_dqn.py` | PyTorch Lightning version of the basic DQN model for HW3-3. |
| `train.py` | Command-line training entry point. |
| `streamlit_app.py` | Streamlit dashboard for running and comparing experiments. |
| `reports/understanding_report.md` | Short homework understanding report. |
| `reports/analysis_and_how_to.md` | Chinese analysis and step-by-step usage guide. |
| `runs/*.csv` | Experiment results used by the Streamlit dashboard. |

---

## Environment

Tested with:

- Windows
- Python 3.14
- PyTorch CPU build
- Streamlit

Install dependencies:

```powershell
pip install -r requirements.txt
```

If `streamlit` is installed but the command is not found on Windows, use:

```powershell
python -m streamlit run streamlit_app.py
```

---

## GridWorld Environment

The GridWorld contains four objects:

| Object | Symbol | Meaning |
|---|---|---|
| Player | `P` | Agent controlled by DQN |
| Goal | `+` | Terminal success state, reward `+10` |
| Pit | `-` | Terminal failure state, reward `-10` |
| Wall | `W` | Blocked cell |

Each non-terminal step receives reward `-1`, encouraging the agent to find the goal quickly.

### State Representation

The state is encoded as four one-hot layers:

1. Player position
2. Goal position
3. Pit position
4. Wall position

For a 4x4 board, the flattened state dimension is:

```text
4 layers * 4 rows * 4 columns = 64
```

### Action Space

The action space has four discrete actions:

| Action Index | Action |
|---|---|
| 0 | Up |
| 1 | Down |
| 2 | Left |
| 3 | Right |

### Modes

| Mode | Description | Homework Usage |
|---|---|---|
| `static` | Player, goal, pit, and wall are fixed. | HW3-1 |
| `player` | Goal, pit, and wall are fixed; player starts randomly. | HW3-2 |
| `random` | Player, goal, pit, and wall are all randomized. | HW3-3 / HW3-4 |

---

## Algorithms

### 1. Naive DQN

In this repository, the CLI name `dqn` refers to **Naive DQN / Basic DQN**. This is the baseline model for HW3-1 and the comparison point for Double DQN, Dueling DQN, and Rainbow-style DQN.

The Naive DQN approximates the action-value function:

```text
Q(s, a)
```

The neural network receives a state vector and outputs four Q-values, one for each action. The agent chooses actions using epsilon-greedy exploration:

- With probability `epsilon`, choose a random action.
- Otherwise, choose the action with the highest predicted Q-value.

The Bellman target is:

```text
target = reward + gamma * max_a Q_target(next_state, a)
```

### 2. Experience Replay

The replay buffer stores transitions:

```text
(state, action, reward, next_state, done)
```

Instead of training only on the most recent transition, the model samples random mini-batches from the buffer. This helps because consecutive GridWorld states are highly correlated.

### 3. Double DQN

Naive DQN can overestimate action values because the same max operation is used for both selecting and evaluating the next action.

Double DQN separates these two steps:

```text
next_action = argmax_a Q_policy(next_state, a)
target = reward + gamma * Q_target(next_state, next_action)
```

This usually gives more stable and less optimistic Q-value estimates.

### 4. Dueling DQN

Dueling DQN decomposes Q-values into:

```text
Q(s, a) = V(s) + A(s, a) - mean(A(s, all_actions))
```

Where:

- `V(s)` estimates how good the state is.
- `A(s, a)` estimates how much better an action is compared with other actions.

This is useful in GridWorld because sometimes the value of a state is more important than the exact action difference.

### 5. Rainbow-style DQN

The bonus implementation is a compact Rainbow-style agent. It does not include every original Rainbow component, but it combines several important improvements:

- Double DQN
- Dueling network
- Prioritized replay
- Distributional Q-learning

Distributional Q-learning predicts a probability distribution over possible returns instead of a single scalar Q-value. This can help in random mode because the same policy may face many different board layouts.

---

## How to Train

### HW3-1: Static Mode Naive DQN

```powershell
python train.py --agent dqn --mode static --episodes 300
```

### HW3-2: Player Mode Double DQN

```powershell
python train.py --agent double --mode player --episodes 500
```

### HW3-2: Player Mode Dueling DQN

```powershell
python train.py --agent dueling --mode player --episodes 500
```

### HW3-3: Random Mode DQN

```powershell
python train.py --agent dqn --mode random --episodes 800
```

### HW3-4 Bonus: Random Mode Rainbow DQN

```powershell
python train.py --agent rainbow --mode random --episodes 1000
```

### Useful CLI Options

```powershell
python train.py --help
```

Available options include:

| Option | Meaning | Default |
|---|---|---|
| `--agent` | Agent type. `dqn` means Naive DQN / Basic DQN; `double`, `dueling`, and `rainbow` are enhanced variants. | `dqn` |
| `--mode` | Environment mode: `static`, `player`, `random` | `static` |
| `--episodes` | Number of training episodes | `300` |
| `--max-steps` | Max steps per episode | `40` |
| `--batch-size` | Replay mini-batch size | `64` |
| `--gamma` | Discount factor | `0.95` |
| `--lr` | Learning rate | `0.001` |
| `--seed` | Random seed | `7` |
| `--output-dir` | Folder for CSV results and model weights | `runs` |

---

## Output Files

Each training run creates:

```text
runs/{agent}_{mode}_seed{seed}.csv
runs/{agent}_{mode}_seed{seed}.pt
```

The `.csv` file stores:

| Column | Meaning |
|---|---|
| `episode` | Episode number |
| `agent` | Agent type |
| `mode` | GridWorld mode |
| `reward` | Total episode reward |
| `steps` | Number of steps used |
| `done` | Whether the episode reached a terminal state |
| `success` | Whether the agent reached the goal |
| `epsilon` | Exploration rate |
| `loss` | Average training loss in that episode |
| `lr` | Current learning rate |

The `.pt` file stores the trained PyTorch model weights. These files are ignored by git because model weights can grow large and are easy to regenerate.

---

## Streamlit Dashboard

Launch the dashboard:

```powershell
python -m streamlit run streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

Dashboard features:

- Run a new experiment from the sidebar.
- Plot reward curves.
- Plot loss curves.
- Compare average reward.
- Compare success rate.
- Inspect raw CSV results.

The dashboard automatically reads all CSV files in:

```text
runs/*.csv
```

---

## Current Demo Results

This repository includes short demo CSV results from 80-episode runs. These are mainly for verifying that the dashboard works.

For a formal report, longer runs are recommended:

| Homework Part | Recommended Run |
|---|---|
| HW3-1 | `dqn / static / 300 episodes` where `dqn` means Naive DQN |
| HW3-2 | `double / player / 500 episodes` |
| HW3-2 | `dueling / player / 500 episodes` |
| HW3-3 | `dqn / random / 800 episodes` |
| HW3-4 | `rainbow / random / 1000 episodes` |

Because reinforcement learning is stochastic, results may vary across seeds. For a stronger comparison, run multiple seeds:

```powershell
python train.py --agent double --mode player --episodes 500 --seed 1
python train.py --agent double --mode player --episodes 500 --seed 2
python train.py --agent double --mode player --episodes 500 --seed 3
```

---

## PyTorch Lightning Conversion

HW3-3 asks to convert the DQN model from PyTorch to either Keras or PyTorch Lightning. This project uses PyTorch Lightning.

The conversion is in:

```text
src/lightning_dqn.py
```

The Lightning module includes:

- `forward`
- `training_step`
- `configure_optimizers`
- gradient clipping hook
- learning-rate scheduler

The main training loop still uses plain PyTorch because DQN training interacts with an environment and replay buffer, which is often clearer to implement manually. The Lightning module demonstrates how the model and training step can be migrated into Lightning style.

---

## Reports

Two report files are included:

```text
reports/understanding_report.md
reports/analysis_and_how_to.md
```

`understanding_report.md` explains the DQN concepts in English.

`analysis_and_how_to.md` explains the project and usage in Chinese, including how each homework part maps to the implementation.

---

## Reproducibility Notes

The training script sets seeds for:

- Python `random`
- NumPy
- PyTorch

However, reinforcement learning can still vary slightly depending on hardware, package versions, and stochastic sampling.

To reproduce a run:

```powershell
python train.py --agent dqn --mode static --episodes 300 --seed 7
```

---

## Development Notes

The official reference repo was used only as a source reference. It is excluded from this repository through `.gitignore` because this homework repository should contain my implementation, not a full copy of the upstream project.

Ignored files include:

- upstream reference clone
- Python cache files
- smoke-test runs
- PyTorch model weights
- local Streamlit secrets

---

## Citation

Reference:

```text
Alexander Zai and Brandon Brown,
Deep Reinforcement Learning in Action,
Manning Publications.
GitHub: https://github.com/DeepReinforcementLearning/DeepReinforcementLearningInAction
```
