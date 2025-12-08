"""
Run experiments across different n_simulations and seeds, record visit distributions,
compute convergence metrics and save plots/CSV files.

This script defaults to a small smoke-run. Increase `n_simulations_list` and `seeds`
for full experiments.
"""
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json

from tictactoe import reset, legal_actions, apply_action, terminal_state, reward, O, X
from mcts import mcts
from convergence_utils import (
    action_proportions_over_time,
    compute_convergence_metrics,
    plot_proportions_over_time,
    plot_metrics,
    save_history_csv,
    aggregate_histories,
    plot_aggregated_proportions,
    stability_point_sliding,
)
from convergence_utils import plot_metrics_for_seeds


RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'Real_mcts_results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_one(root_board, root_player, n_simulations, seed, c=1.4):
    root_actions = sorted(legal_actions(root_board))
    history = {a: [] for a in root_actions}

    def callback(sim_no, child_visits):
        # record visits for the original root actions (missing ones treated as 0)
        for a in root_actions:
            history[a].append(child_visits.get(a, 0))

    action = mcts(
        root_board, root_player,
        legal_actions=legal_actions,
        apply_action=apply_action,
        terminal_state=terminal_state,
        reward=reward,
        O=O, X=X,
        n_simulations=n_simulations,
        c=c,
        rollout_steps=200,
        seed=seed,
        progress_callback=callback,
    )

    return history, action


def run_grid(n_simulations_list, seeds, c=1.4):
    board, player = reset()

    aggregated = []
    per_n_histories = {n: [] for n in n_simulations_list}

    for n in n_simulations_list:
        for seed in seeds:
            print(f"Running n_sim={n}, seed={seed}")
            history, final_action = run_one(board, player, n, seed, c=c)
            actions = sorted(history.keys())

            # save raw history CSV
            fname = os.path.join(RESULTS_DIR, f'history_n{n}_s{seed}.csv')
            save_history_csv(history, actions, fname)

            # compute metrics
            props = action_proportions_over_time(history, actions)
            metrics = compute_convergence_metrics(history, actions)

            # plotting per-run
            labels = [f'{a}' for a in actions]
            plot_proportions_over_time(props, labels, title=f'n={n}, seed={seed}', save_path=os.path.join(RESULTS_DIR, f'props_n{n}_s{seed}.png'))
            plot_metrics(metrics, save_path=os.path.join(RESULTS_DIR, f'metrics_n{n}_s{seed}.png'))

            stability = stability_point_sliding(history, actions, window=50)

            aggregated.append({
                'n_simulations': n,
                'seed': seed,
                'final_action': int(final_action),
                'stability_point': stability,
                'final_proportions': metrics['final'],
                'kl_last': float(metrics['kl'][-1]) if len(metrics['kl'])>0 else None,
            })

            per_n_histories[n].append(history)

        # after running all seeds for this n, produce a combined metrics plot
        try:
            seed_histories = per_n_histories[n]
            if seed_histories:
                # actions assumed same across runs
                actions = sorted(seed_histories[0].keys())
                outpath = os.path.join(RESULTS_DIR, f'metrics_seeds_n{n}.png')
                plot_metrics_for_seeds(seed_histories, actions, seeds, save_path=outpath, title=f'n={n} per-seed metrics')
        except Exception:
            pass

    # save aggregated summary (JSON-friendly)
    summary_path = os.path.join(RESULTS_DIR, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(aggregated, f, indent=2)
    print('Saved results to', RESULTS_DIR)
    return aggregated, per_n_histories


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run MCTS convergence experiments')
    parser.add_argument('--n-sims', type=str, default='200,1000,2000', help='comma-separated list of n_simulations')
    parser.add_argument('--seeds', type=str, default='0,1,2', help='comma-separated list of seeds')
    parser.add_argument('--c', type=float, default=1.4, help='UCT exploration constant')
    parser.add_argument('--out', type=str, default=RESULTS_DIR, help='results output directory')
    parser.add_argument('--no-aggregate', action='store_true', help='skip aggregated plots')
    args = parser.parse_args()

    # parse lists
    n_simulations_list = [int(x) for x in args.n_sims.split(',') if x.strip()]
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]

    # override results dir if requested
    RESULTS_DIR = os.path.abspath(args.out)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    aggregated, per_n_histories = run_grid(n_simulations_list, seeds, c=args.c)

    # aggregate across seeds for each n and plot mean +/- std
    if not args.no_aggregate:
        for n in n_simulations_list:
            histories = per_n_histories.get(n, [])
            if not histories:
                continue
            actions = sorted(histories[0].keys())
            mean_props, std_props, sims = aggregate_histories(histories, actions)
            labels = [f'{a}' for a in actions]
            outpath = os.path.join(RESULTS_DIR, f'agg_props_n{n}.png')
            plot_aggregated_proportions(mean_props, std_props, sims, labels, title=f'Aggregated proportions n={n}', save_path=outpath)

    # print summary
    for entry in aggregated:
        print(entry)
