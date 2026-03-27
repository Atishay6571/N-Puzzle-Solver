"""
bfs.py — Breadth-First Search for the N-puzzle.

BFS explores nodes in FIFO order, guaranteeing the shortest path
(in terms of number of moves) when step costs are uniform.

Practical limits:
  - 8-puzzle (3×3): feasible for all instances
  - 15-puzzle (4×4): infeasible for most instances (exponential memory/time)
"""

import time
import tracemalloc
from collections import deque

from src.puzzle import PuzzleState
from src.algorithms import SearchResult


def bfs(initial_state: PuzzleState, timeout: float = 60.0) -> SearchResult:
    """
    Breadth-First Search with explored set (graph search).

    Parameters
    ----------
    initial_state : PuzzleState
        The starting puzzle configuration.
    timeout : float
        Maximum wall-clock seconds before aborting. Default 60 s.

    Returns
    -------
    SearchResult
        Full statistics plus the solution path (or timed-out / no-solution flag).
    """
    start_time = time.time()
    tracemalloc.start()

    # Check for immediate goal
    if initial_state.is_goal():
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return SearchResult(
            algorithm="BFS",
            solution_path=[],
            path_cost=0,
            nodes_expanded=0,
            nodes_generated=0,
            max_frontier_size=0,
            time_seconds=time.time() - start_time,
            memory_bytes=peak,
            puzzle_size=initial_state.size,
        )

    # Check solvability upfront to avoid wasting time
    if not PuzzleState.is_solvable(initial_state.tiles, initial_state.size):
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return SearchResult(
            algorithm="BFS",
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

    # Each frontier entry: (state, path)
    # path is a list of (action, state) pairs leading from initial_state to state
    frontier = deque()
    frontier.append((initial_state, []))
    explored = {initial_state.tiles}

    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:
        # Timeout check
        if time.time() - start_time > timeout:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm="BFS",
                solution_path=[],
                path_cost=0,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                max_frontier_size=max_frontier_size,
                time_seconds=time.time() - start_time,
                memory_bytes=peak,
                puzzle_size=initial_state.size,
                timed_out=True,
            )

        state, path = frontier.popleft()
        nodes_expanded += 1

        for action, neighbor in state.get_neighbors():
            if neighbor.tiles in explored:
                continue
            explored.add(neighbor.tiles)
            new_path = path + [(action, neighbor)]
            nodes_generated += 1

            if neighbor.is_goal():
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                return SearchResult(
                    algorithm="BFS",
                    solution_path=new_path,
                    path_cost=len(new_path),
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    max_frontier_size=max_frontier_size,
                    time_seconds=time.time() - start_time,
                    memory_bytes=peak,
                    puzzle_size=initial_state.size,
                )

            frontier.append((neighbor, new_path))
            if len(frontier) > max_frontier_size:
                max_frontier_size = len(frontier)

    # Frontier exhausted without finding goal
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return SearchResult(
        algorithm="BFS",
        solution_path=[],
        path_cost=0,
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        max_frontier_size=max_frontier_size,
        time_seconds=time.time() - start_time,
        memory_bytes=peak,
        puzzle_size=initial_state.size,
        no_solution=True,
    )
