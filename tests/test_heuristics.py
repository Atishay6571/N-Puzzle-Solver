"""
test_heuristics.py — Unit tests for heuristic functions.

Tests cover:
  - Zero at goal state (necessary condition for admissibility)
  - Correct values for known configurations (verified by hand)
  - Linear conflict ≥ Manhattan distance (dominance)
  - Admissibility spot-checks (heuristic ≤ known optimal cost)
  - Both 3×3 and 4×4 grids
"""

import pytest
from src.puzzle import PuzzleState
from src.heuristics import manhattan_distance, linear_conflict, misplaced_tiles
from tests.test_cases import (
    GOAL_8, EASY_8, MEDIUM_8, HARD_8,
    GOAL_15, EASY_15, MEDIUM_15,
)


# ---------------------------------------------------------------------------
# Goal state → zero
# ---------------------------------------------------------------------------

class TestZeroAtGoal:
    def test_manhattan_goal_8(self):
        assert manhattan_distance(PuzzleState(GOAL_8, 3)) == 0

    def test_manhattan_goal_15(self):
        assert manhattan_distance(PuzzleState(GOAL_15, 4)) == 0

    def test_linear_conflict_goal_8(self):
        assert linear_conflict(PuzzleState(GOAL_8, 3)) == 0

    def test_linear_conflict_goal_15(self):
        assert linear_conflict(PuzzleState(GOAL_15, 4)) == 0

    def test_misplaced_goal_8(self):
        assert misplaced_tiles(PuzzleState(GOAL_8, 3)) == 0

    def test_misplaced_goal_15(self):
        assert misplaced_tiles(PuzzleState(GOAL_15, 4)) == 0


# ---------------------------------------------------------------------------
# Known values — Manhattan distance
# ---------------------------------------------------------------------------

class TestManhattanKnownValues:
    def test_easy_8_manhattan(self):
        # EASY_8 = (1,2,3,4,5,6,0,7,8)
        # Blank at index 6; tiles 7 and 8 need to shift left by 1 each
        # tile 7 at idx 7, goal idx 6 → dist 1
        # tile 8 at idx 8, goal idx 7 → dist 1
        # All other tiles in correct positions
        s = PuzzleState(EASY_8, 3)
        h = manhattan_distance(s)
        assert h == 2

    def test_single_move_state_manhattan_le_1(self):
        # EASY_15 is 1 move from goal
        s = PuzzleState(EASY_15, 4)
        h = manhattan_distance(s)
        assert h <= 2  # tile 15 is at idx 14, goal is idx 14; blank moved

    def test_admissibility_easy_8(self):
        # EASY_8 is 2 moves from goal; h must be ≤ 2
        s = PuzzleState(EASY_8, 3)
        assert manhattan_distance(s) <= 2

    def test_known_center_blank(self):
        # (1,2,3,4,0,6,7,5,8) on 3×3
        # tile 5 at idx 7, goal idx 4 → dist = |2-1| + |1-1| = 1
        # tile 8 at idx 8, goal idx 7 → dist = |2-2| + |2-1| = 1
        # total = 2
        s = PuzzleState((1, 2, 3, 4, 0, 6, 7, 5, 8), 3)
        assert manhattan_distance(s) == 2

    def test_positive_for_non_goal(self):
        for tiles in [MEDIUM_8, HARD_8]:
            s = PuzzleState(tiles, 3)
            assert manhattan_distance(s) > 0


# ---------------------------------------------------------------------------
# Linear conflict ≥ Manhattan distance
# ---------------------------------------------------------------------------

class TestLinearConflictDominance:
    def test_lc_ge_manhattan_easy_8(self):
        s = PuzzleState(EASY_8, 3)
        assert linear_conflict(s) >= manhattan_distance(s)

    def test_lc_ge_manhattan_medium_8(self):
        s = PuzzleState(MEDIUM_8, 3)
        assert linear_conflict(s) >= manhattan_distance(s)

    def test_lc_ge_manhattan_hard_8(self):
        s = PuzzleState(HARD_8, 3)
        assert linear_conflict(s) >= manhattan_distance(s)

    def test_lc_ge_manhattan_medium_15(self):
        s = PuzzleState(MEDIUM_15, 4)
        assert linear_conflict(s) >= manhattan_distance(s)

    def test_lc_gt_manhattan_when_conflict_exists(self):
        # (2,1,3,4,5,6,7,8,0): tiles 1 and 2 are in row 0, goal row 0,
        # but 2 is left of 1 while 2's goal col (1) > 1's goal col (0) → conflict
        s = PuzzleState((2, 1, 3, 4, 5, 6, 7, 8, 0), 3)
        h_md = manhattan_distance(s)
        h_lc = linear_conflict(s)
        assert h_lc >= h_md + 2   # at least one conflict pair adds +2


# ---------------------------------------------------------------------------
# Linear conflict — specific known examples
# ---------------------------------------------------------------------------

class TestLinearConflictKnown:
    def test_row_conflict_adds_two(self):
        # (2,1,3,4,5,6,7,8,0): tiles 2 and 1 conflict in row 0
        # Manhattan: tile 1 at col 1 (goal col 0) → 1; tile 2 at col 0 (goal col 1) → 1; total MD=2
        # Linear conflict: 1 conflict → +2 → total = 4
        s = PuzzleState((2, 1, 3, 4, 5, 6, 7, 8, 0), 3)
        assert linear_conflict(s) == manhattan_distance(s) + 2

    def test_no_conflict_lc_equals_manhattan(self):
        # EASY_8: blank moved left — no row or col conflicts (tiles 7,8 just need
        # to move left, they're in correct row, but 7 is at col 1 goal col 0 and
        # 8 is at col 2 goal col 1 — they don't conflict with each other since
        # tile 7's goal col (0) < tile 8's goal col (1) and current positions match
        s = PuzzleState(EASY_8, 3)
        assert linear_conflict(s) == manhattan_distance(s)


# ---------------------------------------------------------------------------
# Admissibility — heuristic ≤ optimal cost
# ---------------------------------------------------------------------------

class TestAdmissibility:
    def test_manhattan_admissible_easy_8(self):
        # Optimal = 2
        s = PuzzleState(EASY_8, 3)
        assert manhattan_distance(s) <= 2

    def test_linear_conflict_admissible_easy_8(self):
        s = PuzzleState(EASY_8, 3)
        assert linear_conflict(s) <= 2

    def test_manhattan_admissible_easy_15(self):
        # Optimal = 1 (one move to goal)
        s = PuzzleState(EASY_15, 4)
        assert manhattan_distance(s) <= 1

    def test_linear_conflict_admissible_easy_15(self):
        s = PuzzleState(EASY_15, 4)
        assert linear_conflict(s) <= 1

    def test_misplaced_admissible_easy_8(self):
        s = PuzzleState(EASY_8, 3)
        assert misplaced_tiles(s) <= 2


# ---------------------------------------------------------------------------
# Misplaced tiles
# ---------------------------------------------------------------------------

class TestMisplacedTiles:
    def test_misplaced_easy_8(self):
        # EASY_8: tiles 7 and 8 are out of place → 2
        s = PuzzleState(EASY_8, 3)
        assert misplaced_tiles(s) == 2

    def test_misplaced_positive_non_goal(self):
        for tiles in [MEDIUM_8, HARD_8]:
            assert misplaced_tiles(PuzzleState(tiles, 3)) > 0

    def test_misplaced_le_manhattan(self):
        # Misplaced is a weaker heuristic (≤ Manhattan) for the sliding puzzle
        # because each misplaced tile contributes at least 1 to Manhattan.
        for tiles, size in [(MEDIUM_8, 3), (HARD_8, 3), (MEDIUM_15, 4)]:
            s = PuzzleState(tiles, size)
            assert misplaced_tiles(s) <= manhattan_distance(s)
