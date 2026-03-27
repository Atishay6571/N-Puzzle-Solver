"""
benchmarks.py — Empirical comparison of all search algorithms on predefined puzzles.

Runs a full test matrix (all algorithms × all difficulty levels × both puzzle sizes)
and saves structured output to the results/ directory.

Expected behavior:
  - BFS/UCS: fast on 8-puzzle easy/medium, slow/timeout on 8-puzzle hard and 15-puzzle
  - A*: efficient on all 8-puzzle instances and 15-puzzle easy/medium
  - IDA*: the only algorithm that can handle hard 15-puzzle instances
"""

import json
import os
import time
import traceback
from typing import List, Tuple

from src.puzzle import PuzzleState
from src.heuristics import manhattan_distance, linear_conflict
from src.algorithms import SearchResult
from src.algorithms.bfs import bfs
from src.algorithms.ucs import ucs
from src.algorithms.astar import astar
from src.algorithms.idastar import idastar
from src.visualization import display_comparison_table, generate_charts

# ---------------------------------------------------------------------------
# Predefined test cases
# ---------------------------------------------------------------------------
GOAL_8 = (1, 2, 3, 4, 5, 6, 7, 8, 0)
EASY_8  = (1, 2, 3, 4, 5, 6, 0, 7, 8)       # 2 moves
MEDIUM_8 = (1, 8, 2, 0, 4, 3, 7, 6, 5)      # ~14 moves
HARD_8   = (8, 6, 7, 2, 5, 4, 3, 0, 1)      # ~31 moves

GOAL_15   = tuple(list(range(1, 16)) + [0])
EASY_15   = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 15)   # 1 move
MEDIUM_15 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11, 12, 13, 10, 14, 15)   # ~10 moves
HARD_15   = (14, 11, 10, 13, 12, 0, 2, 9, 15, 4, 1, 5, 8, 7, 3, 6)   # 50+ moves (Manhattan h=56)

# D2 predicted node counts for reference
D2_PREDICTIONS = {
    "BFS": {"easy_8": 6_000, "medium_8": 2_000_000, "hard_8": "infeasible"},
    "UCS": {"easy_8": 6_000, "medium_8": 2_000_000, "hard_8": "infeasible"},
    "A*(Manhattan)": {"easy_8": 100, "medium_8": 5_000, "hard_8": 500_000},
    "A*(Linear Conflict)": {"easy_8": 20, "medium_8": 100, "hard_8": 1_000},
}


def _run_safely(fn, *args, label="", timeout=60.0) -> SearchResult:
    """Run a search function, catching any unexpected exceptions."""
    try:
        return fn(*args, timeout=timeout)
    except Exception as e:
        print(f"\n  [ERROR] {label}: {e}")
        traceback.print_exc()
        return SearchResult(
            algorithm=label,
            solution_path=[],
            path_cost=0,
            nodes_expanded=0,
            nodes_generated=0,
            max_frontier_size=0,
            time_seconds=0.0,
            memory_bytes=0,
            puzzle_size=0,
            timed_out=True,
        )


def _build_algorithms(timeout_easy: float, timeout_hard: float):
    """Return list of (name, fn, timeout) triples for all algorithms."""
    return [
        ("BFS",              lambda s, t: bfs(s, timeout=t)),
        ("UCS",              lambda s, t: ucs(s, timeout=t)),
        ("A*(Manhattan)",    lambda s, t: astar(s, manhattan_distance, "A*(Manhattan)", timeout=t)),
        ("A*(Lin.Conflict)", lambda s, t: astar(s, linear_conflict,    "A*(Lin.Conflict)", timeout=t)),
        ("IDA*(Manhattan)",  lambda s, t: idastar(s, manhattan_distance, "IDA*(Manhattan)", timeout=t)),
        ("IDA*(Lin.Conflict)", lambda s, t: idastar(s, linear_conflict, "IDA*(Lin.Conflict)", timeout=t)),
    ]


def run_full_benchmark(
    output_dir: str = "results",
    bfs_ucs_timeout: float = 60.0,
    astar_timeout: float = 120.0,
    idastar_timeout: float = 300.0,
    verbose: bool = True,
) -> dict:
    """
    Run all algorithms on all predefined test cases.

    Returns a dict with raw results keyed by (puzzle_name, algorithm_name).
    Also saves benchmark_results.txt and benchmark_data.json to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    test_cases_8 = [
        ("Easy 8-puzzle (d≈2)",   PuzzleState(EASY_8, 3),   bfs_ucs_timeout, astar_timeout, idastar_timeout),
        ("Medium 8-puzzle (d≈14)", PuzzleState(MEDIUM_8, 3), bfs_ucs_timeout, astar_timeout, idastar_timeout),
        ("Hard 8-puzzle (d≈31)",   PuzzleState(HARD_8, 3),  bfs_ucs_timeout, astar_timeout, idastar_timeout),
    ]
    test_cases_15 = [
        ("Easy 15-puzzle (d≈1)",   PuzzleState(EASY_15, 4),   bfs_ucs_timeout, astar_timeout, idastar_timeout),
        ("Medium 15-puzzle (d≈10)", PuzzleState(MEDIUM_15, 4), 10.0,  astar_timeout, idastar_timeout),
        ("Hard 15-puzzle (d≈50+)", PuzzleState(HARD_15, 4),   5.0,  60.0,  idastar_timeout),
    ]

    all_results = {}
    txt_lines = []

    def _section(title):
        line = "=" * 70
        if verbose:
            print(f"\n{line}")
            print(f"  {title}")
            print(line)
        txt_lines.append(f"\n{line}")
        txt_lines.append(f"  {title}")
        txt_lines.append(line)

    def _run_case(label, state, t_bfs_ucs, t_astar, t_idastar):
        _section(label)
        case_results = []

        algorithms = [
            ("BFS",               lambda s: bfs(s, timeout=t_bfs_ucs)),
            ("UCS",               lambda s: ucs(s, timeout=t_bfs_ucs)),
            ("A*(Manhattan)",     lambda s: astar(s, manhattan_distance, "A*(Manhattan)", timeout=t_astar)),
            ("A*(Lin.Conflict)",  lambda s: astar(s, linear_conflict,    "A*(Lin.Conflict)", timeout=t_astar)),
            ("IDA*(Manhattan)",   lambda s: idastar(s, manhattan_distance, "IDA*(Manhattan)", timeout=t_idastar)),
            ("IDA*(Lin.Conflict)", lambda s: idastar(s, linear_conflict, "IDA*(Lin.Conflict)", timeout=t_idastar)),
        ]

        for alg_name, alg_fn in algorithms:
            if verbose:
                print(f"  Running {alg_name}...", end="", flush=True)
            try:
                result = alg_fn(state)
            except Exception as e:
                result = SearchResult(
                    algorithm=alg_name, solution_path=[], path_cost=0,
                    nodes_expanded=0, nodes_generated=0, max_frontier_size=0,
                    time_seconds=0.0, memory_bytes=0,
                    puzzle_size=state.size, timed_out=True,
                )
            case_results.append(result)
            all_results[(label, alg_name)] = result
            if verbose:
                print(f"\r  {result.summary()}")
            txt_lines.append(f"  {result.summary()}")

        if verbose:
            display_comparison_table(case_results)
        return case_results

    all_case_results = []
    for args in test_cases_8 + test_cases_15:
        results = _run_case(*args)
        all_case_results.extend(results)

    # Save plain-text report
    txt_path = os.path.join(output_dir, "benchmark_results.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(txt_lines))
    if verbose:
        print(f"\n  Saved: {txt_path}")

    # Save JSON data
    json_data = {}
    for (puzzle, alg), r in all_results.items():
        key = f"{puzzle} | {alg}"
        json_data[key] = {
            "algorithm": r.algorithm,
            "puzzle": puzzle,
            "path_cost": r.path_cost,
            "nodes_expanded": r.nodes_expanded,
            "nodes_generated": r.nodes_generated,
            "max_frontier_size": r.max_frontier_size,
            "time_seconds": r.time_seconds,
            "memory_bytes": r.memory_bytes,
            "timed_out": r.timed_out,
            "no_solution": r.no_solution,
        }
    json_path = os.path.join(output_dir, "benchmark_data.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    if verbose:
        print(f"  Saved: {json_path}")

    # Generate charts
    generate_charts(all_case_results, output_dir)

    # Print D2 comparison
    if verbose:
        _print_d2_comparison(all_results)

    return all_results


def _print_d2_comparison(all_results: dict) -> None:
    """Print comparison between actual results and D2 predictions."""
    print("\n" + "=" * 70)
    print("  D2 Prediction vs Actual — Nodes Expanded")
    print("=" * 70)
    print(f"  {'Algorithm':<22} {'Predicted':>12} {'Actual':>12} {'Ratio':>8}")
    print("  " + "-" * 58)

    comparisons = [
        ("Easy 8-puzzle (d≈2)",    "BFS",               "BFS",               6_000),
        ("Medium 8-puzzle (d≈14)", "BFS",               "BFS",               2_000_000),
        ("Easy 8-puzzle (d≈2)",    "A*(Manhattan)",     "A*(Manhattan)",      100),
        ("Medium 8-puzzle (d≈14)", "A*(Manhattan)",     "A*(Manhattan)",      5_000),
        ("Easy 8-puzzle (d≈2)",    "A*(Lin.Conflict)",  "A*(Lin.Conflict)",   20),
        ("Medium 8-puzzle (d≈14)", "A*(Lin.Conflict)",  "A*(Lin.Conflict)",   100),
    ]

    for puzzle_label, display_name, result_key, predicted in comparisons:
        result = all_results.get((puzzle_label, result_key))
        if result and not result.timed_out and not result.no_solution:
            actual = result.nodes_expanded
            ratio = actual / predicted if predicted > 0 else float("inf")
            print(f"  {display_name:<22} {predicted:>12,} {actual:>12,} {ratio:>8.2f}x")
        else:
            print(f"  {display_name:<22} {predicted:>12,} {'N/A':>12}")

    print()
    print("  Note: D2 predictions for A*(Linear Conflict) assumed very clean")
    print("  linear conflicts. Actual counts may be higher due to puzzle")
    print("  instances not having many row/column conflicts to exploit.")


if __name__ == "__main__":
    run_full_benchmark()
