"""
test_algorithms.py — Correctness tests for all search algorithms.

Tests cover:
  - BFS and UCS find optimal solutions for known puzzles
  - A* (both heuristics) finds optimal solutions
  - IDA* finds optimal solutions including medium 15-puzzle
  - Optimality: all algorithms return same path length for the same puzzle
  - Edge cases: goal state as input, unsolvable puzzle
  - Dominance: A*(LC) expands ≤ A*(Manhattan) nodes
  - Stats: nodes_expanded > 0 for non-trivial puzzles
"""

import pytest
from src.puzzle import PuzzleState
from src.heuristics import manhattan_distance, linear_conflict
from src.algorithms.bfs import bfs
from src.algorithms.ucs import ucs
from src.algorithms.astar import astar
from src.algorithms.idastar import idastar
from tests.test_cases import (
    GOAL_8, EASY_8, MEDIUM_8, HARD_8, UNSOLVABLE_8,
    GOAL_15, EASY_15, MEDIUM_15, HARD_15,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _verify_solution_path(initial_tiles: tuple, size: int, path: list) -> bool:
    """Replay the solution and verify it leads to the goal."""
    if not path:
        return PuzzleState(initial_tiles, size).is_goal()
    state = PuzzleState(initial_tiles, size)
    for action, expected_state in path:
        neighbors = {a: s for a, s in state.get_neighbors()}
        assert action in neighbors, f"Invalid action {action} from state"
        state = neighbors[action]
        assert state == expected_state, "Path state mismatch"
    return state.is_goal()


# ---------------------------------------------------------------------------
# Goal state as input
# ---------------------------------------------------------------------------

class TestGoalInput:
    def test_bfs_goal_returns_empty_path(self):
        r = bfs(PuzzleState(GOAL_8, 3))
        assert r.path_cost == 0
        assert not r.timed_out
        assert not r.no_solution

    def test_ucs_goal_returns_empty_path(self):
        r = ucs(PuzzleState(GOAL_8, 3))
        assert r.path_cost == 0

    def test_astar_goal_returns_empty_path(self):
        r = astar(PuzzleState(GOAL_8, 3), manhattan_distance)
        assert r.path_cost == 0

    def test_idastar_goal_returns_empty_path(self):
        r = idastar(PuzzleState(GOAL_8, 3), manhattan_distance)
        assert r.path_cost == 0


# ---------------------------------------------------------------------------
# Unsolvable puzzle
# ---------------------------------------------------------------------------

class TestUnsolvable:
    def test_bfs_unsolvable_returns_no_solution(self):
        r = bfs(PuzzleState(UNSOLVABLE_8, 3))
        assert r.no_solution

    def test_ucs_unsolvable_returns_no_solution(self):
        r = ucs(PuzzleState(UNSOLVABLE_8, 3))
        assert r.no_solution

    def test_astar_unsolvable_returns_no_solution(self):
        r = astar(PuzzleState(UNSOLVABLE_8, 3), manhattan_distance)
        assert r.no_solution

    def test_idastar_unsolvable_returns_no_solution(self):
        r = idastar(PuzzleState(UNSOLVABLE_8, 3), manhattan_distance)
        assert r.no_solution


# ---------------------------------------------------------------------------
# BFS correctness
# ---------------------------------------------------------------------------

class TestBFS:
    def test_easy_8_optimal(self):
        r = bfs(PuzzleState(EASY_8, 3))
        assert r.path_cost == 2
        assert not r.timed_out
        assert _verify_solution_path(EASY_8, 3, r.solution_path)

    def test_medium_8_solves(self):
        r = bfs(PuzzleState(MEDIUM_8, 3), timeout=60)
        assert not r.timed_out
        assert not r.no_solution
        assert r.path_cost > 0
        assert _verify_solution_path(MEDIUM_8, 3, r.solution_path)

    def test_nodes_expanded_positive(self):
        r = bfs(PuzzleState(MEDIUM_8, 3), timeout=60)
        assert r.nodes_expanded > 0

    def test_nodes_generated_ge_expanded(self):
        r = bfs(PuzzleState(EASY_8, 3))
        assert r.nodes_generated >= r.nodes_expanded

    def test_time_positive(self):
        r = bfs(PuzzleState(EASY_8, 3))
        assert r.time_seconds >= 0

    def test_memory_positive(self):
        r = bfs(PuzzleState(EASY_8, 3))
        assert r.memory_bytes >= 0


# ---------------------------------------------------------------------------
# UCS correctness
# ---------------------------------------------------------------------------

class TestUCS:
    def test_easy_8_optimal(self):
        r = ucs(PuzzleState(EASY_8, 3))
        assert r.path_cost == 2
        assert _verify_solution_path(EASY_8, 3, r.solution_path)

    def test_medium_8_same_length_as_bfs(self):
        r_bfs = bfs(PuzzleState(MEDIUM_8, 3), timeout=60)
        r_ucs = ucs(PuzzleState(MEDIUM_8, 3), timeout=60)
        assert r_bfs.path_cost == r_ucs.path_cost

    def test_easy_8_same_cost_as_bfs(self):
        r_bfs = bfs(PuzzleState(EASY_8, 3))
        r_ucs = ucs(PuzzleState(EASY_8, 3))
        assert r_bfs.path_cost == r_ucs.path_cost


# ---------------------------------------------------------------------------
# A* (Manhattan) correctness
# ---------------------------------------------------------------------------

class TestAStarManhattan:
    def test_easy_8_optimal(self):
        r = astar(PuzzleState(EASY_8, 3), manhattan_distance, "A*(Manhattan)")
        assert r.path_cost == 2
        assert _verify_solution_path(EASY_8, 3, r.solution_path)

    def test_medium_8_optimal(self):
        r = astar(PuzzleState(MEDIUM_8, 3), manhattan_distance, "A*(Manhattan)")
        assert not r.timed_out
        assert r.path_cost > 0
        assert _verify_solution_path(MEDIUM_8, 3, r.solution_path)

    def test_hard_8_solves(self):
        r = astar(PuzzleState(HARD_8, 3), manhattan_distance, "A*(Manhattan)", timeout=60)
        assert not r.timed_out
        assert not r.no_solution
        assert _verify_solution_path(HARD_8, 3, r.solution_path)

    def test_same_length_as_bfs_easy(self):
        r_bfs = bfs(PuzzleState(EASY_8, 3))
        r_as = astar(PuzzleState(EASY_8, 3), manhattan_distance, "A*(Manhattan)")
        assert r_bfs.path_cost == r_as.path_cost

    def test_same_length_as_bfs_medium(self):
        r_bfs = bfs(PuzzleState(MEDIUM_8, 3), timeout=60)
        r_as = astar(PuzzleState(MEDIUM_8, 3), manhattan_distance, "A*(Manhattan)")
        assert r_bfs.path_cost == r_as.path_cost

    def test_fewer_expansions_than_bfs_medium(self):
        r_bfs = bfs(PuzzleState(MEDIUM_8, 3), timeout=60)
        r_as = astar(PuzzleState(MEDIUM_8, 3), manhattan_distance, "A*(Manhattan)")
        assert r_as.nodes_expanded < r_bfs.nodes_expanded


# ---------------------------------------------------------------------------
# A* (Linear Conflict) correctness
# ---------------------------------------------------------------------------

class TestAStarLinearConflict:
    def test_easy_8_optimal(self):
        r = astar(PuzzleState(EASY_8, 3), linear_conflict, "A*(LC)")
        assert r.path_cost == 2

    def test_medium_8_optimal(self):
        r = astar(PuzzleState(MEDIUM_8, 3), linear_conflict, "A*(LC)")
        assert not r.timed_out
        assert _verify_solution_path(MEDIUM_8, 3, r.solution_path)

    def test_hard_8_solves(self):
        r = astar(PuzzleState(HARD_8, 3), linear_conflict, "A*(LC)", timeout=60)
        assert not r.timed_out
        assert _verify_solution_path(HARD_8, 3, r.solution_path)

    def test_lc_expands_le_manhattan_medium(self):
        r_md = astar(PuzzleState(MEDIUM_8, 3), manhattan_distance, "A*(Manhattan)")
        r_lc = astar(PuzzleState(MEDIUM_8, 3), linear_conflict, "A*(LC)")
        # LC dominates MD → should expand ≤ nodes (allow equality)
        assert r_lc.nodes_expanded <= r_md.nodes_expanded

    def test_lc_expands_le_manhattan_hard(self):
        r_md = astar(PuzzleState(HARD_8, 3), manhattan_distance, "A*(Manhattan)", timeout=60)
        r_lc = astar(PuzzleState(HARD_8, 3), linear_conflict, "A*(LC)", timeout=60)
        assert r_lc.nodes_expanded <= r_md.nodes_expanded

    def test_same_optimal_length_as_manhattan(self):
        r_md = astar(PuzzleState(HARD_8, 3), manhattan_distance, "A*(Manhattan)", timeout=60)
        r_lc = astar(PuzzleState(HARD_8, 3), linear_conflict, "A*(LC)", timeout=60)
        assert r_md.path_cost == r_lc.path_cost


# ---------------------------------------------------------------------------
# IDA* (Manhattan) correctness
# ---------------------------------------------------------------------------

class TestIDAStarManhattan:
    def test_easy_8_optimal(self):
        r = idastar(PuzzleState(EASY_8, 3), manhattan_distance, "IDA*(MD)")
        assert r.path_cost == 2
        assert _verify_solution_path(EASY_8, 3, r.solution_path)

    def test_medium_8_solves(self):
        r = idastar(PuzzleState(MEDIUM_8, 3), manhattan_distance, "IDA*(MD)")
        assert not r.timed_out
        assert _verify_solution_path(MEDIUM_8, 3, r.solution_path)

    def test_hard_8_solves(self):
        r = idastar(PuzzleState(HARD_8, 3), manhattan_distance, "IDA*(MD)", timeout=60)
        assert not r.timed_out
        assert _verify_solution_path(HARD_8, 3, r.solution_path)

    def test_same_length_as_astar_easy(self):
        r_as = astar(PuzzleState(EASY_8, 3), manhattan_distance)
        r_id = idastar(PuzzleState(EASY_8, 3), manhattan_distance)
        assert r_as.path_cost == r_id.path_cost

    def test_same_length_as_astar_medium(self):
        r_as = astar(PuzzleState(MEDIUM_8, 3), manhattan_distance)
        r_id = idastar(PuzzleState(MEDIUM_8, 3), manhattan_distance)
        assert r_as.path_cost == r_id.path_cost


# ---------------------------------------------------------------------------
# IDA* (Linear Conflict) correctness
# ---------------------------------------------------------------------------

class TestIDAStarLinearConflict:
    def test_easy_8_optimal(self):
        r = idastar(PuzzleState(EASY_8, 3), linear_conflict, "IDA*(LC)")
        assert r.path_cost == 2

    def test_medium_8_solves(self):
        r = idastar(PuzzleState(MEDIUM_8, 3), linear_conflict, "IDA*(LC)")
        assert not r.timed_out
        assert _verify_solution_path(MEDIUM_8, 3, r.solution_path)

    def test_hard_8_solves(self):
        r = idastar(PuzzleState(HARD_8, 3), linear_conflict, "IDA*(LC)", timeout=60)
        assert not r.timed_out
        assert _verify_solution_path(HARD_8, 3, r.solution_path)

    def test_lc_expands_le_md_hard_8(self):
        r_md = idastar(PuzzleState(HARD_8, 3), manhattan_distance, "IDA*(MD)", timeout=60)
        r_lc = idastar(PuzzleState(HARD_8, 3), linear_conflict, "IDA*(LC)", timeout=60)
        # LC dominates → IDA*(LC) should expand ≤ nodes
        assert r_lc.nodes_expanded <= r_md.nodes_expanded

    # ---- Critical L3 tests ----

    def test_medium_15_solves(self):
        """IDA*(LC) must solve the medium 15-puzzle within 30 seconds."""
        r = idastar(PuzzleState(MEDIUM_15, 4), linear_conflict, "IDA*(LC)", timeout=30)
        assert not r.timed_out, "IDA*(LC) timed out on MEDIUM_15 — check heuristic"
        assert not r.no_solution
        assert r.path_cost > 0
        assert _verify_solution_path(MEDIUM_15, 4, r.solution_path)

    def test_easy_15_solves(self):
        """IDA*(LC) must solve the easy 15-puzzle."""
        r = idastar(PuzzleState(EASY_15, 4), linear_conflict, "IDA*(LC)", timeout=30)
        assert not r.timed_out
        assert r.path_cost == 1
        assert _verify_solution_path(EASY_15, 4, r.solution_path)

    def test_medium_15_md_solves(self):
        """IDA*(Manhattan) must also solve medium 15-puzzle."""
        r = idastar(PuzzleState(MEDIUM_15, 4), manhattan_distance, "IDA*(MD)", timeout=60)
        assert not r.timed_out
        assert r.path_cost > 0


# ---------------------------------------------------------------------------
# Cross-algorithm optimality
# ---------------------------------------------------------------------------

class TestCrossAlgorithmOptimality:
    """All algorithms that complete should return the same optimal path length."""

    def test_all_agree_easy_8(self):
        s = PuzzleState(EASY_8, 3)
        results = [
            bfs(s),
            ucs(s),
            astar(s, manhattan_distance),
            astar(s, linear_conflict),
            idastar(s, manhattan_distance),
            idastar(s, linear_conflict),
        ]
        costs = [r.path_cost for r in results if not r.timed_out and not r.no_solution]
        assert len(set(costs)) == 1, f"Disagreement on EASY_8 costs: {costs}"

    def test_all_agree_medium_8(self):
        s = PuzzleState(MEDIUM_8, 3)
        results = [
            bfs(s, timeout=60),
            ucs(s, timeout=60),
            astar(s, manhattan_distance),
            astar(s, linear_conflict),
            idastar(s, manhattan_distance),
            idastar(s, linear_conflict),
        ]
        costs = [r.path_cost for r in results if not r.timed_out and not r.no_solution]
        assert len(set(costs)) == 1, f"Disagreement on MEDIUM_8 costs: {costs}"
