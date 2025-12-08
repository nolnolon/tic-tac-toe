import matplotlib.pyplot as plt
import numpy as np

from tictactoe import reset, legal_actions, apply_action, inv_idx
from mcts import mcts


def run_convergence_demo(n_simulations=1000, c=1.4, seed=0, save_fig=None):
    """
    Runs MCTS with a progress callback to record root-child visit counts after each simulation.
    Produces a plot showing visit counts for each root action across simulations.

    - `n_simulations`: number of MCTS simulations to run
    - `c`: UCT exploration constant
    - `seed`: RNG seed
    - `save_fig`: optional path to save the figure
    """
    board, player = reset()
    root_actions = legal_actions(board)
    root_actions = sorted(root_actions)

    # history: action -> list of visits at each simulation
    history = {a: [] for a in root_actions}

    def callback(sim_no, child_visits):
        # record visits for the original root actions (missing ones treated as 0)
        for a in root_actions:
            history[a].append(child_visits.get(a, 0))

    # run MCTS (it will call our callback after every simulation)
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

    # convert to arrays for plotting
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

    # also return history for further analysis
    return history


if __name__ == "__main__":
    # small quick demo (adjust n_simulations for a longer run)
    run_convergence_demo(n_simulations=1000, c=1.4, seed=2)
