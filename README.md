# Territory DQN

A Deep Q-Network agent that learns to play a Paper.io-style territory capture game. I wrote the game engine from scratch, wrapped it as a Gymnasium environment, trained a DQN on it with PyTorch, and compared it against a random agent and a hand-written rule-based agent.

<img src="results/gameplay.gif" width="320" alt="Trained agent playing">

*The trained agent (green) on an evaluation seed. It plays it safe: it stays close to its own territory and makes lots of small captures instead of big risky loops.*

## Results

100 evaluation episodes on a 50x50 grid with 2 scripted opponents, using seeds that never appeared during training:

| Agent      | Avg territory | Avg survival (steps, max 2000) |
|------------|:-------------:|:------------------------------:|
| Random     | 0.5%          | 20                             |
| Rule-based | 0.9%          | 77                             |
| **DQN**    | **4.2%**      | **1772**                       |

The DQN captures about 9x more territory than the random agent and almost 5x more than the rule-based one, and it usually survives the whole episode. Since dying costs -100 and every step alive is worth +0.1, it learned a cautious strategy that keeps its trail short so it can't be cut off.

![Agent comparison](results/agent_comparison.png)
![Training curves](training_results.png)

## How it works

- **Game engine** ([environments/logic.py](environments/logic.py)): grid movement, trails, collisions, and territory capture using a flood fill from the edges of the grid
- **Environment** ([environments/paper_io_env.py](environments/paper_io_env.py)): Gymnasium wrapper (passes `check_env`) with optional Pygame rendering
- **DQN agent** ([agents/dqn.py](agents/dqn.py)): 128-128-64 MLP with experience replay, a target network, epsilon-greedy exploration and gradient clipping
- **Baselines** ([agents/](agents/)): random agent and a rule-based agent that avoids nearby danger
- **Training and evaluation** ([training/](training/)): seeded runs, CSV logs, checkpoints, held-out eval seeds and comparison plots, all configured from [config.py](config.py)

**State:** 20 features: position, heading, trail length, danger in 8 directions, distance back to own territory, and opponent info.
**Actions:** go straight, turn left, turn right.
**Reward:** +200 x territory gained, +0.1 per step, -0.05 x trail length, -100 for dying (including having your trail cut by an opponent).

## Running it

```bash
pip install -r requirements.txt

python run_experiments.py --mode train   # train for 1000 episodes (a few minutes on a laptop CPU)
python run_experiments.py --mode eval    # evaluate DQN vs. baselines and make the plots
python analysis/record_gif.py            # record a gameplay GIF
python demo_env.py                       # watch a random agent in a Pygame window
```

The trained model is saved at `checkpoints/dqn_episode_1000.pth`.

## Limitations and next steps

- The scripted opponents are weak and usually crash within the first few hundred steps, so the agent spends most of each episode playing alone. Smarter opponents or self-play would be the next thing to add.
- The danger sensors use absolute directions (north, south, ...) while the actions are relative (left, right). Making the observation relative to the agent's heading should make learning easier.
- Double DQN and prioritized experience replay.
