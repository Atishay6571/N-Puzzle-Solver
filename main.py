"""
main.py — CLI entry point for the N-Puzzle Solver.

Usage examples:
  # Solve a specific puzzle
  python main.py --algorithm astar_lc --puzzle "1,8,2,0,4,3,7,6,5" --size 3

  # Solve and visualize step by step
  python main.py --algorithm idastar_lc --puzzle "8,6,7,2,5,4,3,0,1" --size 3 --visualize --delay 0.3

  # Compare all algorithms on a puzzle
  python main.py --compare --puzzle "1,8,2,0,4,3,7,6,5" --size 3

  # Run full benchmark suite
  python main.py --benchmark

  # Solve a random 15-puzzle with IDA*
  python main.py --algorithm idastar_lc --random --size 4
"""

import argparse
import sys

from src.puzzle import PuzzleState
from src.heuristics import manhattan_distance, linear_conflict
from src.algorithms import SearchResult
from src.algorithms.bfs import bfs
from src.algorithms.ucs import ucs
from src.algorithms.astar import astar
from src.algorithms.idastar import idastar
from src.visualization import (
    display_solution,
    display_comparison_table,
)


# ---------------------------------------------------------------------------
# Algorithm registry
# ---------------------------------------------------------------------------

ALGORITHMS = {
    "bfs":              ("BFS",              lambda s, t: bfs(s, timeout=t)),
    "ucs":              ("UCS",              lambda s, t: ucs(s, timeout=t)),
    "astar_manhattan":  ("A*(Manhattan)",    lambda s, t: astar(s, manhattan_distance, "A*(Manhattan)", timeout=t)),
    "astar_lc":         ("A*(Lin.Conflict)", lambda s, t: astar(s, linear_conflict,    "A*(Lin.Conflict)", timeout=t)),
    "idastar_manhattan":("IDA*(Manhattan)",  lambda s, t: idastar(s, manhattan_distance, "IDA*(Manhattan)", timeout=t)),
    "idastar_lc":       ("IDA*(Lin.Conflict)", lambda s, t: idastar(s, linear_conflict, "IDA*(Lin.Conflict)", timeout=t)),
}

HEURISTICS = {
    "bfs":               None,
    "ucs":               None,
    "astar_manhattan":   manhattan_distance,
    "astar_lc":          linear_conflict,
    "idastar_manhattan": manhattan_distance,
    "idastar_lc":        linear_conflict,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_puzzle(puzzle_str: str, size: int) -> PuzzleState:
    """Parse a comma-separated tile string into a PuzzleState."""
    try:
        tiles = tuple(int(x.strip()) for x in puzzle_str.split(","))
    except ValueError:
        print(f"[ERROR] Could not parse puzzle string: {puzzle_str!r}")
        sys.exit(1)
    expected = size * size
    if len(tiles) != expected:
        print(f"[ERROR] Expected {expected} tiles for {size}×{size} puzzle, got {len(tiles)}.")
        sys.exit(1)
    return PuzzleState(tiles, size)


def _print_result_summary(result: SearchResult) -> None:
    print()
    print(f"  Algorithm  : {result.algorithm}")
    if result.timed_out:
        print(f"  Status     : TIMED OUT ({result.time_seconds:.2f}s)")
    elif result.no_solution:
        print(f"  Status     : NO SOLUTION")
    else:
        print(f"  Status     : Solved")
        print(f"  Moves      : {result.path_cost}")
        if result.solution_path:
            actions = [a for a, _ in result.solution_path]
            print(f"  Path       : {' → '.join(actions)}")
    print(f"  Expanded   : {result.nodes_expanded:,}")
    print(f"  Generated  : {result.nodes_generated:,}")
    if result.max_frontier_size > 0:
        print(f"  Max front. : {result.max_frontier_size:,}")
    print(f"  Time       : {result.time_seconds:.4f}s")
    mem = result.memory_bytes
    if mem < 1024:
        mem_str = f"{mem} B"
    elif mem < 1024**2:
        mem_str = f"{mem/1024:.1f} KB"
    else:
        mem_str = f"{mem/1024**2:.2f} MB"
    print(f"  Memory     : {mem_str}")
    print()


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_single(args) -> None:
    """Solve a single puzzle with the specified algorithm."""
    if args.random:
        state = PuzzleState.generate_random(args.size)
        print(f"  Generated random {args.size}×{args.size} puzzle:")
        for line in state.display().split("\n"):
            print("  " + line)
        print()
    elif args.puzzle:
        state = _parse_puzzle(args.puzzle, args.size)
    else:
        print("[ERROR] Provide --puzzle or --random.")
        sys.exit(1)

    if not PuzzleState.is_solvable(state.tiles, state.size):
        print("[ERROR] The provided puzzle is not solvable.")
        sys.exit(1)

    alg_key = args.algorithm
    if alg_key not in ALGORITHMS:
        print(f"[ERROR] Unknown algorithm: {alg_key!r}. Choose from: {', '.join(ALGORITHMS)}")
        sys.exit(1)

    alg_name, alg_fn = ALGORITHMS[alg_key]
    timeout = args.timeout

    print(f"\n  Solving {args.size}×{args.size} puzzle with {alg_name}  (timeout={timeout}s)")
    print("  Initial state:")
    for line in state.display().split("\n"):
        print("  " + line)
    print()

    result = alg_fn(state, timeout)
    _print_result_summary(result)

    if args.visualize and not result.timed_out and not result.no_solution:
        h_fn = HEURISTICS.get(alg_key)
        display_solution(result, heuristic_fn=h_fn, delay=args.delay)


def run_compare(args) -> None:
    """Run all algorithms on the same puzzle and print a comparison table."""
    if args.random:
        state = PuzzleState.generate_random(args.size)
        print(f"\n  Random {args.size}×{args.size} puzzle:")
    elif args.puzzle:
        state = _parse_puzzle(args.puzzle, args.size)
        print(f"\n  Puzzle: {args.puzzle}")
    else:
        print("[ERROR] Provide --puzzle or --random for --compare.")
        sys.exit(1)

    for line in state.display().split("\n"):
        print("  " + line)

    timeout = args.timeout
    results = []
    for alg_key, (alg_name, alg_fn) in ALGORITHMS.items():
        print(f"  Running {alg_name}...", end="", flush=True)
        r = alg_fn(state, timeout)
        print(f"\r  {r.summary()}")
        results.append(r)

    display_comparison_table(results)


def run_benchmark(args) -> None:
    """Run the full predefined benchmark suite."""
    from src.benchmarks import run_full_benchmark
    run_full_benchmark(
        output_dir="results",
        bfs_ucs_timeout=args.timeout,
        astar_timeout=args.timeout * 2,
        idastar_timeout=args.timeout * 5,
        verbose=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="n-puzzle-solver",
        description="N-Puzzle Solver — BFS, UCS, A*, and IDA*",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Mode flags
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compare",   action="store_true",
                      help="Run all algorithms on the given puzzle and compare results")
    mode.add_argument("--benchmark", action="store_true",
                      help="Run full predefined benchmark suite")

    # Puzzle specification
    p.add_argument("--puzzle", "-p", type=str, default=None,
                   help='Comma-separated tile values, e.g. "1,2,3,4,5,6,0,7,8"')
    p.add_argument("--size", "-s",   type=int, default=3,
                   help="Grid dimension: 3 for 8-puzzle (default), 4 for 15-puzzle")
    p.add_argument("--random", "-r", action="store_true",
                   help="Generate a random solvable puzzle")

    # Algorithm
    p.add_argument("--algorithm", "-a", type=str, default="idastar_lc",
                   choices=list(ALGORITHMS.keys()),
                   help=(
                       "Algorithm to use (default: idastar_lc):\n"
                       "  bfs               — Breadth-First Search\n"
                       "  ucs               — Uniform Cost Search\n"
                       "  astar_manhattan   — A* with Manhattan Distance\n"
                       "  astar_lc          — A* with Linear Conflict\n"
                       "  idastar_manhattan — IDA* with Manhattan Distance\n"
                       "  idastar_lc        — IDA* with Linear Conflict (recommended)\n"
                   ))

    # Visualization
    p.add_argument("--visualize", "-v", action="store_true",
                   help="Show step-by-step solution replay in the terminal")
    p.add_argument("--delay", "-d", type=float, default=0.5,
                   help="Seconds between steps in visualization (default: 0.5)")

    # Timeout
    p.add_argument("--timeout", "-t", type=float, default=60.0,
                   help="Timeout in seconds per algorithm run (default: 60)")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark(args)
    elif args.compare:
        run_compare(args)
    else:
        if args.puzzle is None and not args.random:
            parser.print_help()
            print("\n[ERROR] Provide --puzzle, --random, --compare, or --benchmark.\n")
            sys.exit(1)
        run_single(args)


if __name__ == "__main__":
    main()
