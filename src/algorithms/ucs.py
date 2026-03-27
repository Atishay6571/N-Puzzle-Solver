"""
ucs.py — Uniform Cost Search for the N-puzzle.

UCS expands nodes in order of their path cost g(n).
For the N-puzzle where every move costs 1, UCS is equivalent to BFS
but uses a priority queue instead of a FIFO queue.
"""

import heapq
import time
import tracemalloc

from src.puzzle import PuzzleState
from src.algorithms import SearchResult


def ucs(initial_state: PuzzleState, timeout: float = 60.0) -> SearchResult:
    """
    Uniform Cost Search with explored set (graph search).

    Priority queue key: g(n) — total path cost from start.

    Parameters
    ----------
    initial_state : PuzzleState
    timeout : float  — seconds before aborting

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
            algorithm="UCS",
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
            algorithm="UCS",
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

    counter = 0  # Tiebreaker to avoid comparing PuzzleState objects directly
    # Heap entry: (g, counter, state, path)
    frontier = [(0, counter, initial_state, [])]
    explored = set()

    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:
        if time.time() - start_time > timeout:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm="UCS",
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

        g, _, state, path = heapq.heappop(frontier)

        if state.tiles in explored:
            continue
        explored.add(state.tiles)
        nodes_expanded += 1

        if state.is_goal():
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm="UCS",
                solution_path=path,
                path_cost=g,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                max_frontier_size=max_frontier_size,
                time_seconds=time.time() - start_time,
                memory_bytes=peak,
                puzzle_size=initial_state.size,
            )

        for action, neighbor in state.get_neighbors():
            if neighbor.tiles not in explored:
                new_g = g + 1
                counter += 1
                new_path = path + [(action, neighbor)]
                heapq.heappush(frontier, (new_g, counter, neighbor, new_path))
                nodes_generated += 1
                if len(frontier) > max_frontier_size:
                    max_frontier_size = len(frontier)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return SearchResult(
        algorithm="UCS",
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
