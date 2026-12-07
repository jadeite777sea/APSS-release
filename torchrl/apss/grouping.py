"""
APSS paper: Performance-guided task grouping via agglomerative
hierarchical clustering with complete linkage.

References:
  - Paper Section "Performance-Guided Task Grouping"
  - Eq. (4): pairwise performance distance  D_ij = |S_{a,i} - S_{a,j}|
  - Eq. (5): complete-linkage inter-group distance
  - Eq. (6): task partition  C^l = {C_1^l, ..., C_{K^l}^l}
  - Algorithm 2, Lines 48-57
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def pairwise_success_distance(sa: np.ndarray) -> np.ndarray:
    """
    Eq. (4): D_ij = |S_{a,i} - S_{a,j}|

    Args:
        sa: [N] per-task auxiliary-policy recent success rates.

    Returns:
        [N, N] symmetric distance matrix.
    """
    sa = np.asarray(sa, dtype=np.float64).ravel()
    return np.abs(sa[:, None] - sa[None, :])


def complete_linkage_grouping(
    sa: np.ndarray,
    delta: float = 0.2,
) -> tuple[np.ndarray, int]:
    """
    Agglomerative hierarchical clustering with complete linkage (Eq. 5-6).

    Starting from singleton groups, repeatedly merge the pair with the
    smallest inter-group distance when that distance does not exceed
    threshold delta. The procedure terminates when no further pair
    satisfies the condition.

    Args:
        sa:    [N] per-task auxiliary success rates (in [0, 1]).
        delta: grouping threshold; controls within-group heterogeneity.
               Smaller delta -> finer groups; larger delta -> broader sharing.

    Returns:
        (task_to_group, K):
            task_to_group: [N] int array, group ids in [0, K-1].
            K: number of groups (K^l in the paper).
    """
    sa = np.asarray(sa, dtype=np.float64).ravel()
    N = sa.shape[0]

    if N <= 1:
        return np.zeros(N, dtype=np.int64), max(N, 1)

    # Eq. (4): pairwise distance matrix -> condensed form for scipy
    D = pairwise_success_distance(sa)
    condensed = squareform(D, checks=False)

    # Eq. (5): complete-linkage clustering
    Z = linkage(condensed, method="complete")

    # Cut tree at threshold delta -> cluster labels (1-based from fcluster)
    labels = fcluster(Z, t=delta, criterion="distance")  # [N], 1-based
    labels = labels - 1  # convert to 0-based

    # Re-index groups to be contiguous 0..K-1
    unique_groups = np.unique(labels)
    K = len(unique_groups)
    remap = {old: new for new, old in enumerate(unique_groups)}
    task_to_group = np.array([remap[g] for g in labels], dtype=np.int64)

    return task_to_group, K