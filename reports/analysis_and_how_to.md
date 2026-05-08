# HW3 分析與操作教學

## 來源分析

官方 DRL in Action repo 的 README 說明：原始範例主要放在各章 Jupyter Notebook，修正版放在 `Errata/`。因此本作業採用 Chapter 3 的 GridWorld/DQN 想法，並以 `Errata/Gridworld.py` 的修正版邏輯為基準，整理成可重複執行的 Python 專案。

GridWorld 有三種模式：

- `static`：玩家、終點、洞、牆的位置固定，適合 HW3-1 的 Naive DQN。此專案中 `--agent dqn` 明確代表 Naive DQN / Basic DQN baseline。
- `player`：只有玩家起點隨機，適合比較 Double DQN 和 Dueling DQN。
- `random`：所有物件都隨機，泛化難度最高，適合 HW3-3 和 Rainbow DQN 加分題。

## HW3-1 做法

執行：

```powershell
python train.py --agent dqn --mode static --episodes 300
```

重點：

- 使用 epsilon-greedy 探索。
- 使用 replay buffer 儲存過去經驗。
- 使用 target network 計算 Bellman target。
- 使用 Huber loss 讓更新比 MSE 穩定。

## HW3-2 做法

執行：

```powershell
python train.py --agent double --mode player --episodes 500
python train.py --agent dueling --mode player --episodes 500
```

比較重點：

- Double DQN：policy network 選下一步 action，target network 評估該 action，降低 Q-value overestimation。
- Dueling DQN：把 `Q(s,a)` 拆成 `V(s)` 和 `A(s,a)`，讓模型更快判斷「這個 state 好不好」。

## HW3-3 做法

執行：

```powershell
python train.py --agent dqn --mode random --episodes 800
```

本專案已加入訓練技巧：

- gradient clipping
- learning-rate scheduling
- replay buffer
- target network
- Huber loss

PyTorch 轉 PyTorch Lightning 的版本放在：

```text
src/lightning_dqn.py
```

## HW3-4 加分題做法

執行：

```powershell
python train.py --agent rainbow --mode random --episodes 1000
```

本專案的 Rainbow-style agent 結合：

- Double DQN target
- Dueling network
- Prioritized replay
- Distributional DQN/C51

## Streamlit 展示

啟動：

```powershell
streamlit run streamlit_app.py
```

或使用：

```powershell
python -m streamlit run streamlit_app.py
```

Dashboard 會讀取 `runs/*.csv`，顯示 reward curve、loss curve、平均 reward、success rate、平均步數。你可以先用 sidebar 直接跑短回合 demo，再用命令列跑長回合產生正式比較結果。
