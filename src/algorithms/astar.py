"""
astar.py — A* Search for the N-puzzle.

A* expands nodes in order of f(n) = g(n) + h(n) where:
  g(n) = cost from start to n (number of moves)
  h(n) = heuristic estimate of cost from n to goal

Graph search with explored set guarantees optimality when h is admissible.

Tie-breaking: when f-values are equal, prefer nodes with higher g
(deeper in the tree) — this tends to reduce total expansions.
Priority key: (f, -g, counter, state)
"""

import heapq
import time
import tracemalloc
from typing import Callable

from src.puzzle import PuzzleState
from src.algorithms import SearchResult


def astar(
    initial_state: PuzzleState,
    heuristic_fn: Callable[[PuzzleState], int],
    algorithm_name: str = "A*",
    timeout: float = 60.0,
) -> SearchResult:
    """
    A* Graph Search.

    Parameters
    ----------
    initial_state  : starting configuration
    heuristic_fn   : h(state) → int, must be admissible
    algorithm_name : label stored in SearchResult (e.g. "A*(Manhattan)")
    timeout        : seconds before aborting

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

    h0 = heuristic_fn(initial_state)
    counter = 0
    # Heap entry: (f, -g, counter, state, path)
    frontier = [(h0, 0, counter, initial_state, [])]
    explored = set()

    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:
        if time.time() - start_time > timeout:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm=algorithm_name,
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

        f, neg_g, _, state, path = heapq.heappop(frontier)
        g = -neg_g

        # A state may be added multiple times with different g-values;
        # skip if already expanded at a lower or equal cost.
        if state.tiles in explored:
            continue
        explored.add(state.tiles)
        nodes_expanded += 1

        if state.is_goal():
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                algorithm=algorithm_name,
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
                h = heuristic_fn(neighbor)
                new_f = new_g + h
                counter += 1
                new_path = path + [(action, neighbor)]
                heapq.heappush(frontier, (new_f, -new_g, counter, neighbor, new_path))
                nodes_generated += 1
                if len(frontier) > max_frontier_size:
                    max_frontier_size = len(frontier)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return SearchResult(
        algorithm=algorithm_name,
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
