import math
import numpy as np
import matplotlib.pyplot as plt
import csv


def normalize_counts(counts, eps=1e-12):
    total = float(sum(counts))
    if total <= 0:
        return [0.0 for _ in counts]
    return [c / total for c in counts]


def kl_divergence(p, q, eps=1e-12):
    # both p and q are lists or arrays summing to 1 (or close). compute KL(p||q)
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log(p / q)))





def final_distribution(history, actions):
    # history: dict action -> list of visits per sim
    last = [history[a][-1] if history[a] else 0 for a in actions]
    return normalize_counts(last)


def action_proportions_over_time(history, actions):
    # returns an (n_sims, n_actions) array of proportions
    n_actions = len(actions)
    n_sims = max(len(history[a]) for a in actions)
    arr = np.zeros((n_sims, n_actions), dtype=float)
    for j, a in enumerate(actions):
        for i, v in enumerate(history[a]):
            # proportion at sim i is visits / total_sim_visits
            # total visits for root after sim i equals i (since each sim increments one visit to the root state)
            # but due to draws or other mechanics, safer to compute sum over actions
            total = sum(history[k][i] if i < len(history[k]) else 0 for k in actions)
            if total > 0:
                arr[i, j] = history[a][i] / total
            else:
                arr[i, j] = 0.0
    return arr


def stability_point(history, actions, stable_window=100):
    """
    Returns earliest simulation index (1-based) after which the best action equals final best for all remaining sims.
    If no such point, returns None.
    """
    n_sims = max(len(history[a]) for a in actions)
    if n_sims == 0:
        return None
    final_dist = final_distribution(history, actions)
    final_best = int(np.argmax(final_dist))

    # compute best action at each sim
    best_at_sim = []
    for i in range(n_sims):
        counts = [history[a][i] if i < len(history[a]) else 0 for a in actions]
        best_at_sim.append(int(np.argmax(counts)))

    # find earliest sim t such that for all s in [t, n_sims) best_at_sim[s] == final_best
    for t in range(n_sims):
        ok = True
        for s in range(t, n_sims):
            if best_at_sim[s] != final_best:
                ok = False
                break
        if ok:
            # return 1-based sim index
            return t + 1
    return None


def stability_point_sliding(history, actions, window=50):
    """
    Sliding-window stability: returns earliest 1-based simulation index t such that
    the best action equals the final best for `window` consecutive simulations starting at t.
    If no such window exists, returns None.
    """
    n_sims = max(len(history[a]) for a in actions)
    if n_sims < window:
        return None
    final = final_distribution(history, actions)
    final_best = int(np.argmax(final))

    # best action at each sim
    best_at_sim = []
    for i in range(n_sims):
        counts = [history[a][i] if i < len(history[a]) else 0 for a in actions]
        best_at_sim.append(int(np.argmax(counts)))

    for t in range(0, n_sims - window + 1):
        window_ok = True
        for s in range(t, t + window):
            if best_at_sim[s] != final_best:
                window_ok = False
                break
        if window_ok:
            return t + 1
    return None


def aggregate_histories(list_of_histories, actions):
    """
    Given a list of history dicts (one per run), return mean and std of action proportions
    over simulations.

    Returns: (mean_props, std_props, sims)
      - mean_props: (n_sims, n_actions)
      - std_props:  (n_sims, n_actions)
      - sims: array of simulation indices (1-based)
    """
    # convert each history to proportions array
    prop_arrays = []
    max_sims = 0
    for hist in list_of_histories:
        n_sims = max(len(hist[a]) for a in actions)
        max_sims = max(max_sims, n_sims)

    for hist in list_of_histories:
        # build proportions array padded to max_sims
        n_sims = max(len(hist[a]) for a in actions)
        arr = np.zeros((max_sims, len(actions)), dtype=float)
        for i in range(max_sims):
            counts = [hist[a][i] if i < len(hist[a]) else (hist[a][-1] if len(hist[a])>0 else 0) for a in actions]
            total = sum(counts)
            if total > 0:
                arr[i, :] = np.array(counts, dtype=float) / float(total)
            else:
                arr[i, :] = 0.0
        prop_arrays.append(arr)

    stacked = np.stack(prop_arrays, axis=2)  # (n_sims, n_actions, n_runs)
    mean_props = np.mean(stacked, axis=2)
    std_props = np.std(stacked, axis=2)
    sims = np.arange(1, max_sims + 1)
    return mean_props, std_props, sims


def plot_aggregated_proportions(mean_props, std_props, sims, actions_labels, title=None, save_path=None):
    plt.figure(figsize=(10, 6))
    for j in range(mean_props.shape[1]):
        plt.plot(sims, mean_props[:, j], label=actions_labels[j])
        plt.fill_between(sims, mean_props[:, j] - std_props[:, j], mean_props[:, j] + std_props[:, j], alpha=0.2)
    plt.xlabel('Simulation #')
    plt.ylabel('Mean action proportion (visits / total)')
    if title:
        plt.title(title)
    plt.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def plot_metrics_for_seeds(list_of_histories, actions, seeds, save_path=None, title=None):
    """
    Plot KL convergence curves for multiple seeds on the same figure.

    - `list_of_histories`: list of history dicts (one per seed), order must match `seeds`.
    - `actions`: ordered list of actions used as keys in history dicts.
    - `seeds`: list of seed identifiers (for legend labels).
    """
    n_runs = len(list_of_histories)
    # compute metrics for each history
    metrics_list = [compute_convergence_metrics(hist, actions) for hist in list_of_histories]

    max_sims = max(len(m['kl']) for m in metrics_list)

    # KL subplot
    plt.figure(figsize=(10, 5))
    for i, m in enumerate(metrics_list):
        kl = np.asarray(m['kl'], dtype=float)
        if len(kl) < max_sims:
            pad = np.full(max_sims - len(kl), kl[-1] if len(kl) > 0 else 0.0)
            kl = np.concatenate([kl, pad])
        plt.plot(np.arange(1, max_sims + 1), kl, label=f'seed={seeds[i]}')
    plt.xlabel('Simulation #')
    plt.ylabel('KL divergence to final distribution')
    plt.title('KL convergence across seeds' if title is None else title + ' | KL')
    plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def compute_convergence_metrics(history, actions):
    """
    Computes several metrics over simulations comparing distributions at each sim to the final distribution.
    Returns dict with arrays: kl, best_action_index
    """
    n_sims = max(len(history[a]) for a in actions)
    final = final_distribution(history, actions)
    kl = np.zeros(n_sims, dtype=float)
    best = np.zeros(n_sims, dtype=int)

    for i in range(n_sims):
        counts = [history[a][i] if i < len(history[a]) else 0 for a in actions]
        props = normalize_counts(counts)
        kl[i] = kl_divergence(props, final)
        best[i] = int(np.argmax(counts))

    return {
        'kl': kl,
        'best': best,
        'final': final
    }


def plot_proportions_over_time(proportions, actions_labels, title=None, save_path=None):
    sims = np.arange(1, proportions.shape[0] + 1)
    plt.figure(figsize=(10, 6))
    for j in range(proportions.shape[1]):
        plt.plot(sims, proportions[:, j], label=actions_labels[j])
    plt.xlabel('Simulation #')
    plt.ylabel('Action proportion (visits / total)')
    if title:
        plt.title(title)
    plt.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def plot_metrics(metrics, save_path=None):
    sims = np.arange(1, len(metrics['kl']) + 1)
    plt.figure(figsize=(10, 5))

    plt.plot(sims, metrics['kl'])
    plt.xlabel('Simulation #')
    plt.ylabel('KL divergence to final distribution')
    plt.title('KL convergence')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def save_history_csv(history, actions, path):
    # writes a csv with header action ids and rows per simulation (visit counts)
    n_sims = max(len(history[a]) for a in actions)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [f'action_{a}' for a in actions]
        writer.writerow(header)
        for i in range(n_sims):
            row = [history[a][i] if i < len(history[a]) else 0 for a in actions]
            writer.writerow(row)
