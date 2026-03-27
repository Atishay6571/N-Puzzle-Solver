"""
heuristics.py — Admissible heuristic functions for the N-puzzle.

h₁  manhattan_distance : sum of per-tile Manhattan distances to goal
h₂  linear_conflict    : Manhattan + 2 × (row + col linear conflicts)
h₀  misplaced_tiles    : count of tiles not in goal position (weaker, for reference)

All heuristics are admissible (never overestimate the true cost) and
consistent (satisfy the triangle inequality), making them suitable for A*.
"""

from src.puzzle import PuzzleState


def manhattan_distance(state: PuzzleState) -> int:
    """
    h₁(n) = Σ |row_curr − row_goal| + |col_curr − col_goal|  for all tiles ≠ 0.

    Goal position for tile t (1-indexed): index = t − 1.
    """
    size = state.size
    total = 0
    for i, t in enumerate(state.tiles):
        if t == 0:
            continue
        goal_idx = t - 1          # tile t belongs at index t-1 in goal
        curr_row, curr_col = divmod(i, size)
        goal_row, goal_col = divmod(goal_idx, size)
        total += abs(curr_row - goal_row) + abs(curr_col - goal_col)
    return total


def linear_conflict(state: PuzzleState) -> int:
    """
    h₂(n) = manhattan_distance(n) + 2 × (row_conflicts + col_conflicts).

    Two tiles tᵢ and tⱼ are in *linear conflict* in a row if:
      1. Both tiles have their goal position in that same row.
      2. Both tiles are currently in that row.
      3. tᵢ is to the left of tⱼ, but tᵢ's goal column > tⱼ's goal column
         (they must pass each other to reach their goals).

    We count conflicts per row/column using a greedy minimum-removal approach:
      Repeatedly remove the tile involved in the most conflicts until none remain.
    Each removal adds 2 to the heuristic (one extra move in + one out of the row/col).
    """
    base = manhattan_distance(state)
    conflicts = _count_row_conflicts(state) + _count_col_conflicts(state)
    return base + 2 * conflicts


def _count_row_conflicts(state: PuzzleState) -> int:
    size = state.size
    total = 0
    for r in range(size):
        # Tiles currently in row r whose goal row is also r
        in_row = []
        for c in range(size):
            t = state.tiles[r * size + c]
            if t == 0:
                continue
            goal_idx = t - 1
            goal_row = goal_idx // size
            if goal_row == r:
                goal_col = goal_idx % size
                in_row.append((c, goal_col))   # (current_col, goal_col)
        total += _greedy_conflicts(in_row)
    return total


def _count_col_conflicts(state: PuzzleState) -> int:
    size = state.size
    total = 0
    for c in range(size):
        # Tiles currently in col c whose goal col is also c
        in_col = []
        for r in range(size):
            t = state.tiles[r * size + c]
            if t == 0:
                continue
            goal_idx = t - 1
            goal_col = goal_idx % size
            if goal_col == c:
                goal_row = goal_idx // size
                in_col.append((r, goal_row))   # (current_row, goal_row)
        total += _greedy_conflicts(in_col)
    return total


def _greedy_conflicts(positions) -> int:
    """
    Given a list of (current_pos, goal_pos) for tiles in the same row/col,
    count the minimum number of tiles that must leave to resolve all conflicts,
    using a greedy approach (remove tile with most conflicts first).

    Returns the number of tiles removed (each removal = 1 conflict unit,
    caller multiplies by 2).
    """
    if len(positions) < 2:
        return 0

    # Build conflict count per tile
    n = len(positions)
    conflict_count = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            ci, gi = positions[i]
            cj, gj = positions[j]
            # Conflict: i is left of j currently, but i's goal is to the right of j's goal
            if (ci < cj and gi > gj) or (ci > cj and gi < gj):
                conflict_count[i] += 1
                conflict_count[j] += 1

    removals = 0
    active = list(range(n))
    while True:
        # Find max conflicts among active tiles
        max_c = max(conflict_count[i] for i in active)
        if max_c == 0:
            break
        # Remove the tile with most conflicts (greedy)
        for i in active:
            if conflict_count[i] == max_c:
                # Remove tile i: subtract its conflicts from its opponents
                ci, gi = positions[i]
                for j in active:
                    if j == i:
                        continue
                    cj, gj = positions[j]
                    if (ci < cj and gi > gj) or (ci > cj and gi < gj):
                        conflict_count[j] -= 1
                conflict_count[i] = 0
                active.remove(i)
                removals += 1
                break

    return removals


def misplaced_tiles(state: PuzzleState) -> int:
    """h₀(n) = number of tiles not in their goal position (excluding blank)."""
    return sum(
        1 for i, t in enumerate(state.tiles)
        if t != 0 and t != i + 1
    )
