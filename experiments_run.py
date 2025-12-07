# NEED TO CLEAN THIS UP 

import random
import numpy as np
import math
import matplotlib.pyplot as plt

from mcts import mcts
from tictactoe import reset, terminal_state, legal_actions, apply_action, reward, game_over, K, O, X

c_options = [0.8, 1.2, 1.4, 1.8]
n_simulations = [1500, 2000, 5000]

def single_game(seed, n_sims=5000, c=1.4):
    board, player = reset()
    rng = random.Random(seed)

    while not terminal_state(board):
        if player == O:
            action = mcts(
                board, player,
                legal_actions=legal_actions,
                apply_action=apply_action,
                terminal_state=terminal_state,
                reward=reward,
                O=O, X=X,
                n_simulations=n_sims,
                c=c,
                rollout_steps=50,
                seed=None
            )
            board, player = apply_action(board, player, action)
        else:
            action = rng.choice(legal_actions(board))
            board, player = apply_action(board, player, action)

    return reward(board), board.copy()

def experiment(n_runs, n_sims=5000, c=1.4):
    rewards = []
    last_states = []
    for game_no in range(n_runs):
        r, last_state = single_game(seed=100 + game_no, n_sims=n_sims, c=c)
        rewards.append(r)
        last_states.append(last_state)

    for index, b in enumerate(last_states):
        print("\nGame", index, "reward =", rewards[index])
        print(b)

    games_won = sum(rewards)
    print(f"\nGames won: {games_won}/{n_runs} = {games_won/n_runs:.2%}")

    return rewards, last_states

def rewards_grid(rewards, cols=10, fill=np.nan):
    cols = int(cols)
    rewards = np.asarray(rewards, dtype=float)
    n = int(rewards.size)
    rows = int(math.ceil(n / cols)) if cols > 0 else 0
    out = np.full((rows, cols), fill, dtype=float)
    out.flat[:n] = rewards
    return out

def plot_rewards_grid(rewards, cols=10):
    grid = rewards_grid(rewards, cols=cols, fill=np.nan)
    plt.figure()
    plt.imshow(grid, origin="upper", interpolation="nearest")
    plt.colorbar(label="reward")
    plt.xlabel("Run index within row (1..10)")
    plt.ylabel("Row (10-run blocks)")
    plt.title(f"Rewards laid out in rows of {cols}")
    plt.show()

# MULTIPLE RUNS 
#if __name__ == "__main__":
#    n_runs = 25
#    rewards, last_states = experiment(n_runs, n_sims=5000, c=1.4)
#    cols = 10
#    plot_rewards_grid(rewards, cols)


#### funcs for visualising one game 

def plot_board_live(ax, board, title=None):
    n = board.shape[0]
    ax.clear()

    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.invert_yaxis()

    for i in range(n + 1):
        ax.plot([0, n], [i, i], linewidth=2)
        ax.plot([i, i], [0, n], linewidth=2)

    for r in range(n):
        for c in range(n):
            v = board[r, c]
            if v == O:
                ax.text(c + 0.5, r + 0.5, "O", ha="center", va="center", fontsize=28)
            elif v == X:
                ax.text(c + 0.5, r + 0.5, "X", ha="center", va="center", fontsize=28)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("" if title is None else title)


def play_one_game_live(seed, pause=0.4, n_simulations=5000, c=1.4, rollout_steps=50):
    board, player = reset()
    rng = random.Random(seed)

    plt.ion()
    fig, ax = plt.subplots(figsize=(5, 5))

    turn = 0
    while not terminal_state(board):
        plot_board_live(ax, board, title=f"Turn {turn} | to move: {'O' if player==O else 'X'}")
        fig.canvas.draw()
        plt.pause(pause)

        if player == O:
            action = mcts(
                board, player,
                legal_actions=legal_actions,
                apply_action=apply_action,
                terminal_state=terminal_state,
                reward=reward,
                O=O, X=X,
                n_simulations=n_simulations,
                c=c,
                rollout_steps=rollout_steps,
                seed=None
            )
        else:
            action = rng.choice(legal_actions(board))

        board, player = apply_action(board, player, action)
        turn += 1

    w, d, start = game_over(board, K)
    plot_board_live(ax, board, title=f"Game Over | Winner={w} | reward={reward(board)}")
    fig.canvas.draw()

    plt.ioff()
    plt.show()

    return reward(board), board.copy()

#Running one game live 
if __name__ == "__main__":
   seed = 2
   r, last = play_one_game_live(seed=seed, pause=0.5, n_simulations=5000, c=1.4, rollout_steps=50)
   print("reward =", r)
   print(last)

# still need to circle through different parameters, rn it's been trial and error 
#n_simulations_options = [2000, 5000, 10000, 20000]

#if __name__ == "__main__":
#    n_runs = 50
#    for c in c_options:
#        for n_sims in n_simulations:
#            rewards, _ = experiment(n_runs, n_sims=n_sims, c=c)
#            print("c =", c, "n_sims =", n_sims, "winrate =", sum(rewards)/n_runs)
