"""
test_puzzle.py — Unit tests for PuzzleState.

Tests cover:
  - State equality and hashing
  - Neighbor generation (corners, edges, center for 3×3 and 4×4)
  - Solvability detection for 3×3 and 4×4
  - Goal detection
  - Random puzzle generation
"""

import pytest
from src.puzzle import PuzzleState
from tests.test_cases import (
    GOAL_8, EASY_8, MEDIUM_8, HARD_8, UNSOLVABLE_8,
    GOAL_15, EASY_15, MEDIUM_15, HARD_15,
)


# ---------------------------------------------------------------------------
# Equality and hashing
# ---------------------------------------------------------------------------

class TestEqualityAndHashing:
    def test_equal_states_same_hash(self):
        s1 = PuzzleState(EASY_8, 3)
        s2 = PuzzleState(EASY_8, 3)
        assert s1 == s2
        assert hash(s1) == hash(s2)

    def test_different_tiles_not_equal(self):
        s1 = PuzzleState(EASY_8, 3)
        s2 = PuzzleState(MEDIUM_8, 3)
        assert s1 != s2

    def test_usable_as_set_key(self):
        s1 = PuzzleState(EASY_8, 3)
        s2 = PuzzleState(EASY_8, 3)
        s = {s1}
        assert s2 in s

    def test_usable_as_dict_key(self):
        s = PuzzleState(EASY_8, 3)
        d = {s: 42}
        assert d[PuzzleState(EASY_8, 3)] == 42

    def test_different_sizes_not_equal(self):
        # Both have 0 in same relative position but different sizes
        s3 = PuzzleState(GOAL_8, 3)
        assert s3 != PuzzleState(GOAL_15, 4)

    def test_lt_for_heapq(self):
        s1 = PuzzleState(EASY_8, 3)
        s2 = PuzzleState(MEDIUM_8, 3)
        # Should not raise
        result = s1 < s2 or s2 < s1
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# Blank position
# ---------------------------------------------------------------------------

class TestBlankPosition:
    def test_blank_at_start(self):
        s = PuzzleState((0, 1, 2, 3, 4, 5, 6, 7, 8), 3)
        assert s.blank_pos == 0

    def test_blank_at_end(self):
        s = PuzzleState(GOAL_8, 3)
        assert s.blank_pos == 8

    def test_blank_in_middle(self):
        s = PuzzleState((1, 2, 3, 4, 0, 5, 6, 7, 8), 3)
        assert s.blank_pos == 4


# ---------------------------------------------------------------------------
# Neighbor generation — 3×3
# ---------------------------------------------------------------------------

class TestNeighbors3x3:
    def test_corner_top_left_two_neighbors(self):
        # Blank at index 0 (top-left corner): can move DOWN and RIGHT
        s = PuzzleState((0, 1, 2, 3, 4, 5, 6, 7, 8), 3)
        neighbors = s.get_neighbors()
        actions = {a for a, _ in neighbors}
        assert len(neighbors) == 2
        assert actions == {"DOWN", "RIGHT"}

    def test_corner_top_right_two_neighbors(self):
        # Blank at index 2 (top-right corner): can move DOWN and LEFT
        s = PuzzleState((1, 2, 0, 3, 4, 5, 6, 7, 8), 3)
        neighbors = s.get_neighbors()
        actions = {a for a, _ in neighbors}
        assert len(neighbors) == 2
        assert actions == {"DOWN", "LEFT"}

    def test_corner_bottom_left_two_neighbors(self):
        # Blank at index 6 (bottom-left): can move UP and RIGHT
        s = PuzzleState((1, 2, 3, 4, 5, 6, 0, 7, 8), 3)
        neighbors = s.get_neighbors()
        actions = {a for a, _ in neighbors}
        assert len(neighbors) == 2
        assert actions == {"UP", "RIGHT"}

    def test_corner_bottom_right_two_neighbors(self):
        # Blank at index 8 (bottom-right / goal position): can move UP and LEFT
        s = PuzzleState(GOAL_8, 3)
        neighbors = s.get_neighbors()
        actions = {a for a, _ in neighbors}
        assert len(neighbors) == 2
        assert actions == {"UP", "LEFT"}

    def test_top_edge_three_neighbors(self):
        # Blank at index 1 (top edge): DOWN, LEFT, RIGHT
        s = PuzzleState((1, 0, 2, 3, 4, 5, 6, 7, 8), 3)
        neighbors = s.get_neighbors()
        assert len(neighbors) == 3

    def test_left_edge_three_neighbors(self):
        # Blank at index 3 (left edge): UP, DOWN, RIGHT
        s = PuzzleState((1, 2, 3, 0, 4, 5, 6, 7, 8), 3)
        neighbors = s.get_neighbors()
        assert len(neighbors) == 3

    def test_center_four_neighbors(self):
        # Blank at index 4 (center): UP, DOWN, LEFT, RIGHT
        s = PuzzleState((1, 2, 3, 4, 0, 5, 6, 7, 8), 3)
        neighbors = s.get_neighbors()
        assert len(neighbors) == 4

    def test_neighbor_tiles_correct(self):
        # Blank at index 4 (center), moving UP → blank goes to index 1
        s = PuzzleState((1, 2, 3, 4, 0, 5, 6, 7, 8), 3)
        neighbors = {a: ns for a, ns in s.get_neighbors()}
        up_state = neighbors["UP"]
        # Tile at index 1 (value=2) should now be at index 4; blank at 1
        assert up_state.tiles[1] == 0
        assert up_state.tiles[4] == 2

    def test_neighbor_size_preserved(self):
        s = PuzzleState(EASY_8, 3)
        for _, ns in s.get_neighbors():
            assert ns.size == 3

    def test_neighbor_is_new_state(self):
        s = PuzzleState(GOAL_8, 3)
        for _, ns in s.get_neighbors():
            assert ns != s


# ---------------------------------------------------------------------------
# Neighbor generation — 4×4
# ---------------------------------------------------------------------------

class TestNeighbors4x4:
    def test_corner_4x4_two_neighbors(self):
        # Blank at index 0 (top-left of 4×4): DOWN and RIGHT
        tiles = (0,) + tuple(range(1, 16))
        s = PuzzleState(tiles, 4)
        neighbors = s.get_neighbors()
        assert len(neighbors) == 2

    def test_center_4x4_four_neighbors(self):
        # Blank at index 5 (row 1, col 1 in 4×4)
        t = list(range(16))
        t[0], t[5] = t[5], t[0]  # put blank at 5
        s = PuzzleState(tuple(t), 4)
        neighbors = s.get_neighbors()
        assert len(neighbors) == 4

    def test_easy_15_has_two_neighbors(self):
        # EASY_15: blank at index 14 (row 3, col 2) → UP and RIGHT
        s = PuzzleState(EASY_15, 4)
        neighbors = s.get_neighbors()
        assert len(neighbors) == 3   # row3,col2: UP, LEFT, RIGHT


# ---------------------------------------------------------------------------
# Goal detection
# ---------------------------------------------------------------------------

class TestGoalDetection:
    def test_goal_8_is_goal(self):
        s = PuzzleState(GOAL_8, 3)
        assert s.is_goal()

    def test_goal_15_is_goal(self):
        s = PuzzleState(GOAL_15, 4)
        assert s.is_goal()

    def test_easy_8_not_goal(self):
        assert not PuzzleState(EASY_8, 3).is_goal()

    def test_medium_8_not_goal(self):
        assert not PuzzleState(MEDIUM_8, 3).is_goal()

    def test_neighbor_of_goal_not_goal(self):
        s = PuzzleState(GOAL_8, 3)
        for _, ns in s.get_neighbors():
            assert not ns.is_goal()


# ---------------------------------------------------------------------------
# Solvability
# ---------------------------------------------------------------------------

class TestSolvability:
    # 3×3 known-solvable cases
    def test_goal_8_solvable(self):
        assert PuzzleState.is_solvable(GOAL_8, 3)

    def test_easy_8_solvable(self):
        assert PuzzleState.is_solvable(EASY_8, 3)

    def test_medium_8_solvable(self):
        assert PuzzleState.is_solvable(MEDIUM_8, 3)

    def test_hard_8_solvable(self):
        assert PuzzleState.is_solvable(HARD_8, 3)

    # 3×3 known-unsolvable
    def test_unsolvable_8_not_solvable(self):
        assert not PuzzleState.is_solvable(UNSOLVABLE_8, 3)

    def test_swap_adjacent_tiles_unsolvable(self):
        # Swap tiles 7 and 8 in goal → one inversion added → odd → unsolvable
        unsolvable = (1, 2, 3, 4, 5, 6, 8, 7, 0)
        assert not PuzzleState.is_solvable(unsolvable, 3)

    # 4×4 known-solvable cases
    def test_goal_15_solvable(self):
        assert PuzzleState.is_solvable(GOAL_15, 4)

    def test_easy_15_solvable(self):
        assert PuzzleState.is_solvable(EASY_15, 4)

    def test_medium_15_solvable(self):
        assert PuzzleState.is_solvable(MEDIUM_15, 4)

    def test_hard_15_solvable(self):
        assert PuzzleState.is_solvable(HARD_15, 4)

    # 4×4 known-unsolvable (swap tiles 14 and 15 in goal)
    def test_unsolvable_15(self):
        unsolvable = tuple(list(range(1, 14)) + [15, 14, 0])
        assert not PuzzleState.is_solvable(unsolvable, 4)


# ---------------------------------------------------------------------------
# Random generation
# ---------------------------------------------------------------------------

class TestRandomGeneration:
    def test_random_3x3_is_solvable(self):
        for _ in range(20):
            s = PuzzleState.generate_random(3)
            assert PuzzleState.is_solvable(s.tiles, 3)

    def test_random_4x4_is_solvable(self):
        for _ in range(10):
            s = PuzzleState.generate_random(4)
            assert PuzzleState.is_solvable(s.tiles, 4)

    def test_random_has_correct_tiles(self):
        s = PuzzleState.generate_random(3)
        assert sorted(s.tiles) == list(range(9))

    def test_random_4x4_has_correct_tiles(self):
        s = PuzzleState.generate_random(4)
        assert sorted(s.tiles) == list(range(16))


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

class TestDisplay:
    def test_display_returns_string(self):
        s = PuzzleState(GOAL_8, 3)
        d = s.display()
        assert isinstance(d, str)
        assert len(d) > 0

    def test_display_contains_tiles(self):
        s = PuzzleState(MEDIUM_8, 3)
        d = s.display()
        for t in MEDIUM_8:
            if t != 0:
                assert str(t) in d

    def test_display_4x4(self):
        s = PuzzleState(GOAL_15, 4)
        d = s.display()
        assert "15" in d
