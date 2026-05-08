# HW3 Understanding Report

## HW3-1: Naive DQN and Experience Replay

In this project, the command-line option `--agent dqn` means **Naive DQN / Basic DQN**. It is the baseline implementation for HW3-1, not Double DQN, Dueling DQN, or Rainbow DQN.

The GridWorld state is represented as four one-hot layers: player, goal, pit, and wall. A DQN maps this state vector to four Q-values, one for each action: up, down, left, and right. During training, the agent uses epsilon-greedy exploration. With probability epsilon it chooses a random action; otherwise it chooses the action with the highest predicted Q-value.

The Bellman target is:

```text
target = reward + gamma * max_a Q_target(next_state, a)
```

The replay buffer stores `(state, action, reward, next_state, done)` transitions. Instead of learning only from the most recent transition, the DQN samples mini-batches from past experience. This breaks strong temporal correlation and makes updates more stable.

## HW3-2: Double DQN and Dueling DQN

Double DQN improves basic DQN by separating action selection and action evaluation. The policy network selects the best next action, while the target network evaluates that action. This reduces the overestimation bias caused by repeatedly taking a max over noisy Q-values.

Dueling DQN changes the model architecture. It estimates a state value `V(s)` and action advantages `A(s,a)` separately, then combines them into Q-values. This helps when many actions have similar value, because the network can first learn whether a state is good before learning the exact best action.

## HW3-3: Random Mode and Training Tips

Random mode is harder because the goal, pit, wall, and player all move at reset time. The agent must learn a general policy from the board encoding rather than memorize a single map. I added stabilizing techniques:

- target network updates
- replay buffer
- Huber loss
- gradient clipping
- learning-rate scheduling
- slower epsilon decay

The PyTorch model is also converted into a PyTorch Lightning module in `src/lightning_dqn.py`, where Lightning manages the optimizer, scheduler, training step, and gradient clipping.

## HW3-4 Bonus: Rainbow DQN

The bonus implementation uses a compact Rainbow-style agent for random mode. It combines Double DQN, Dueling architecture, prioritized replay, and distributional Q-learning. Rainbow is useful here because random mode has more varied starts and more unstable targets, so prioritizing high-error transitions and modeling a value distribution can improve learning stability.

## How to Run

```powershell
python train.py --agent dqn --mode static --episodes 300
python train.py --agent double --mode player --episodes 500
python train.py --agent dueling --mode player --episodes 500
python train.py --agent rainbow --mode random --episodes 800
streamlit run streamlit_app.py
```
