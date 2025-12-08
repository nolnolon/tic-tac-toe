import matplotlib.pyplot as plt
import numpy as np

from tictactoe import reset, legal_actions, apply_action, inv_idx
from mcts import mcts


def run_convergence_demo(n_simulations=1000, c=1.4, seed=0, save_fig=None):

    board, player = reset()
    root_actions = legal_actions(board)
    root_actions = sorted(root_actions)

    history = {a: [] for a in root_actions}

    def callback(sim_no, child_visits):
        for a in root_actions:
            history[a].append(child_visits.get(a, 0))

    action = mcts(
        board, player,
        legal_actions=legal_actions,
        apply_action=apply_action,
        terminal_state=lambda b: False,
        reward=lambda b: 0,
        O=1, X=2,
        n_simulations=n_simulations,
        c=c,
        rollout_steps=50,
        seed=seed,
        progress_callback=callback,
    )

    sims = np.arange(1, n_simulations + 1)

    plt.figure(figsize=(10, 6))
    for a in root_actions:
        plt.plot(sims, history[a], label=f"{a} {inv_idx(a)}")

    plt.xlabel("Simulation #")
    plt.ylabel("Visit count for root child state")
    plt.title(f"MCTS root-child visit convergence (n_sim={n_simulations}, c={c})")
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig)
        print(f"Saved figure to {save_fig}")
    else:
        plt.show()

    return history


if __name__ == "__main__":
    run_convergence_demo(n_simulations=1000, c=1.4, seed=2)
