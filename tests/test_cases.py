"""
test_cases.py — Predefined puzzle configurations used across all test files and benchmarks.

These exact configurations are used throughout all phases for consistency.
"""

# ---------------------------------------------------------------------------
# 8-Puzzle (3×3) — Goal: (1,2,3,4,5,6,7,8,0)
# ---------------------------------------------------------------------------
GOAL_8   = (1, 2, 3, 4, 5, 6, 7, 8, 0)
EASY_8   = (1, 2, 3, 4, 5, 6, 0, 7, 8)       # 2 moves from goal
MEDIUM_8 = (1, 8, 2, 0, 4, 3, 7, 6, 5)       # ~14 moves
HARD_8   = (8, 6, 7, 2, 5, 4, 3, 0, 1)       # ~31 moves

# Known unsolvable 8-puzzle (swap tiles 1 and 2 in the goal → odd inversions)
UNSOLVABLE_8 = (2, 1, 3, 4, 5, 6, 7, 8, 0)

# ---------------------------------------------------------------------------
# 15-Puzzle (4×4) — Goal: (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0)
# ---------------------------------------------------------------------------
GOAL_15   = tuple(list(range(1, 16)) + [0])
EASY_15   = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 15)   # 1 move
MEDIUM_15 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11, 12, 13, 10, 14, 15)   # ~10 moves
HARD_15   = (14, 11, 10, 13, 12, 0, 2, 9, 15, 4, 1, 5, 8, 7, 3, 6)   # 50+ moves (Manhattan h=56)
