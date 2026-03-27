"""
idastar.py — Iterative Deepening A* (IDA*) for the N-puzzle.

IDA* performs depth-first search with an f-cost threshold that increases
each iteration. Space complexity is O(d) — only the current path is stored.

This is the KEY algorithm for Level L3 (15-puzzle), where A* runs out of
memory but IDA*'s linear space usage makes hard instances tractable.

Key implementation choices:
  - Tree search (no explored set) — avoids the O(N!) memory of graph search
  - Cycle detection: check only against ancestors on the CURRENT PATH
    (O(d) per node, but d is small relative to branching factor)
  - path_set: a set of tile tuples for O(1) ancestor lookups (add before
    recursing, remove after returning — classic backtracking pattern)
  - Cumulative stats across all IDA* iterations
"""

import sys
import time
import tracemalloc
from typing import Callable, List, Tuple

from src.puzzle import PuzzleState
from src.algorithms import SearchResult

sys.setrecursionlimit(500_000)

_FOUND = "FOUND"


def idastar(
    initial_state: PuzzleState,
    heuristic_fn: Callable[[PuzzleState], int],
    algorithm_name: str = "IDA*",
    timeout: float = 300.0,
) -> SearchResult:
    """
    IDA* Search.

    Parameters
    ----------
    initial_state  : starting configuration
    heuristic_fn   : h(state) → int, must be admissible
    algorithm_name : label stored in SearchResult
    timeout        : seconds before aborting (default 300s for hard 15-puzzles)

    Returns
    -------
    SearchResult
    """
    start_time = time.time()
    tracemalloc.start()

    if initial_state.is_goal():
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return SearchResult(
            algorithm=algorithm_name,
            solution_path=[],
            path_cost=0,
            nodes_expanded=0,
            nodes_generated=0,
            max_frontier_size=0,
            time_seconds=time.time() - start_time,
            memory_bytes=peak,
            puzzle_size=initial_state.size,
        )

    if not PuzzleState.is_solvable(initial_state.tiles, initial_state.size):
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return SearchResult(
            algorithm=algorithm_name,
            solution_path=[],
            path_cost=0,
            nodes_expanded=0,
            nodes_generated=0,
            max_frontier_size=0,
            time_seconds=time.time() - start_time,
            memory_bytes=peak,
            puzzle_size=initial_state.size,
            no_solution=True,
        )

    threshold = heuristic_fn(initial_state)
    # path: list of (action, state); action=None for the root
    path: List[Tuple] = [(None, initial_state)]
    path_set: set = {initial_state.tiles}

    stats = {
        "nodes_expanded": 0,
        "nodes_generated": 0,
        "max_depth": 0,
    }

    while True:
        if time.time() - start_time > timeout:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm=algorithm_name,
                solution_path=[],
                path_cost=0,
                nodes_expanded=stats["nodes_expanded"],
                nodes_generated=stats["nodes_generated"],
                max_frontier_size=0,
                time_seconds=time.time() - start_time,
                memory_bytes=peak,
                puzzle_size=initial_state.size,
                timed_out=True,
            )

        result = _search(
            path, path_set, 0, threshold, heuristic_fn, stats, start_time, timeout
        )

        if result is _FOUND:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            solution = path[1:]  # exclude the root entry (action=None)
            return SearchResult(
                algorithm=algorithm_name,
                solution_path=solution,
                path_cost=len(solution),
                nodes_expanded=stats["nodes_expanded"],
                nodes_generated=stats["nodes_generated"],
                max_frontier_size=0,   # IDA* doesn't maintain a frontier
                time_seconds=time.time() - start_time,
                memory_bytes=peak,
                puzzle_size=initial_state.size,
            )

        if result == float("inf"):
            # No solution exists (search space exhausted)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm=algorithm_name,
                solution_path=[],
                path_cost=0,
                nodes_expanded=stats["nodes_expanded"],
                nodes_generated=stats["nodes_generated"],
                max_frontier_size=0,
                time_seconds=time.time() - start_time,
                memory_bytes=peak,
                puzzle_size=initial_state.size,
                no_solution=True,
            )

        threshold = result  # Raise threshold to minimum pruned f-value


def _search(
    path: list,
    path_set: set,
    g: int,
    threshold: int,
    heuristic_fn: Callable,
    stats: dict,
    start_time: float,
    timeout: float,
):
    """
    Recursive DFS helper for IDA*.

    Returns:
      _FOUND          — goal reached (path holds the solution)
      float('inf')    — no solution reachable under any threshold
      int             — minimum f-value among pruned nodes (next threshold)
    """
    node = path[-1][1]
    f = g + heuristic_fn(node)

    if f > threshold:
        return f  # Prune this branch; report f so caller can set next threshold

    if node.is_goal():
        return _FOUND

    stats["nodes_expanded"] += 1
    depth = g
    if depth > stats["max_depth"]:
        stats["max_depth"] = depth

    # Timeout check (checked per expansion to avoid deep recursion delays)
    if time.time() - start_time > timeout:
        return float("inf")

    min_threshold = float("inf")

    for action, neighbor in node.get_neighbors():
        if neighbor.tiles in path_set:
            continue  # Skip ancestors (cycle prevention)

        stats["nodes_generated"] += 1
        path.append((action, neighbor))
        path_set.add(neighbor.tiles)

        result = _search(
            path, path_set, g + 1, threshold, heuristic_fn, stats, start_time, timeout
        )

        if result is _FOUND:
            return _FOUND

        if result < min_threshold:
            min_threshold = result

        path.pop()
        path_set.discard(neighbor.tiles)

    return min_threshold
