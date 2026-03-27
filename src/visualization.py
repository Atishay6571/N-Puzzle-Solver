"""
visualization.py — Terminal visualization for N-puzzle solutions and benchmarks.

Features:
  - Step-by-step animated replay with ANSI colors
  - Per-step heuristic display (g, h, f values)
  - Real-time search progress updates
  - Formatted Unicode comparison table
  - Optional matplotlib charts saved to results/
"""

import os
import sys
import time
from typing import List, Optional

from src.puzzle import PuzzleState
from src.algorithms import SearchResult

# ---------------------------------------------------------------------------
# ANSI color codes
# ---------------------------------------------------------------------------
RESET   = "\033[0m"
BOLD    = "\033[1m"
GREEN   = "\033[92m"   # Tile in correct position
YELLOW  = "\033[93m"   # Recently moved tile
RED     = "\033[91m"   # Tile in wrong position
CYAN    = "\033[96m"
GREY    = "\033[90m"
WHITE   = "\033[97m"


def _supports_color() -> bool:
    """Check whether the terminal supports ANSI escape codes."""
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


_COLOR = _supports_color()


def _c(code: str, text: str) -> str:
    return f"{code}{text}{RESET}" if _COLOR else text


# ---------------------------------------------------------------------------
# Grid display helpers
# ---------------------------------------------------------------------------

def _colored_grid(state: PuzzleState, moved_tile: Optional[int] = None) -> str:
    """
    Return a colored grid string.
      GREEN  = tile in correct position
      YELLOW = the tile that was just moved
      RED    = tile in wrong position
      grey   = blank space
    """
    size = state.size
    max_val = size * size - 1
    width = len(str(max_val))
    rows = []

    for r in range(size):
        row_parts = []
        for c in range(size):
            idx = r * size + c
            t = state.tiles[idx]
            if t == 0:
                row_parts.append(_c(GREY, " " * width))
            else:
                goal_idx = t - 1
                s = str(t).rjust(width)
                if t == moved_tile:
                    s = _c(YELLOW + BOLD, s)
                elif idx == goal_idx:
                    s = _c(GREEN, s)
                else:
                    s = _c(RED, s)
            row_parts.append(row_parts.pop() if False else row_parts[-1] if False else s if not row_parts or True else s)
        # rebuild cleanly
        row_parts = []
        for c in range(size):
            idx = r * size + c
            t = state.tiles[idx]
            if t == 0:
                cell = _c(GREY, " " * width)
            else:
                goal_idx = t - 1
                s = str(t).rjust(width)
                if t == moved_tile:
                    cell = _c(BOLD + YELLOW, s)
                elif idx == goal_idx:
                    cell = _c(GREEN, s)
                else:
                    cell = _c(RED, s)
            row_parts.append(cell)
        rows.append("| " + " ".join(row_parts) + " |")

    sep = "+" + "-" * (size * (width + 1) + 1) + "+"
    return "\n".join([sep] + rows + [sep])


# ---------------------------------------------------------------------------
# Solution replay
# ---------------------------------------------------------------------------

def display_solution(
    result: SearchResult,
    heuristic_fn=None,
    delay: float = 0.5,
) -> None:
    """
    Animate the solution step by step in the terminal.

    Parameters
    ----------
    result       : SearchResult from any algorithm
    heuristic_fn : optional — used to display h(n) and f(n) per step
    delay        : seconds to pause between steps
    """
    if result.timed_out:
        print(_c(RED, f"\n[!] {result.algorithm} timed out — no solution to display."))
        return
    if result.no_solution:
        print(_c(RED, f"\n[!] {result.algorithm} — puzzle has no solution."))
        return

    path = result.solution_path
    total_steps = len(path)

    # Reconstruct full path including initial state
    if path:
        # Recover initial state by working backwards from first step
        # The initial state is not stored in solution_path; caller should pass it.
        # We show from the first state in the path.
        all_states = [(None, path[0][1])] if path else []
        # Actually display from step 0 in path
        pass

    def _show_step(step_num: int, action: Optional[str], state: PuzzleState, moved_tile: Optional[int]):
        if _COLOR:
            print("\033[2J\033[H", end="")  # clear screen + home cursor
        print(_c(BOLD + CYAN, f"\n  N-Puzzle Solver — {result.algorithm}"))
        print(_c(GREY, f"  Puzzle: {state.size}×{state.size}   Solution length: {total_steps} moves"))
        print()

        if step_num == 0:
            print(_c(WHITE, "  Initial state:"))
        else:
            arrow = f"  Step {step_num}/{total_steps}  →  {action}"
            print(_c(WHITE, arrow))

        print()
        grid = _colored_grid(state, moved_tile)
        for line in grid.split("\n"):
            print("  " + line)
        print()

        g = step_num
        if heuristic_fn is not None:
            h = heuristic_fn(state)
            f = g + h
            print(_c(GREY, f"  g(n)={g}  h(n)={h}  f(n)={f}"))
        else:
            print(_c(GREY, f"  g(n)={g}"))

        if state.is_goal():
            print()
            print(_c(GREEN + BOLD, "  ✓ GOAL REACHED!"))

    # Show initial state (reconstruct from path)
    if not path:
        print(_c(GREEN, f"\n  {result.algorithm}: Already at goal state!"))
        return

    # Step 0: show initial state by reversing the first move
    first_action, first_state = path[0]
    # Display each step
    for step_idx, (action, state) in enumerate(path):
        # Determine which tile moved: compare with previous state's blank position
        if step_idx == 0:
            moved_tile = None
        else:
            prev_state = path[step_idx - 1][1]
            # The moved tile is the one that was at the current blank position
            moved_tile = prev_state.tiles[state.blank_pos]

        _show_step(step_idx + 1, action, state, moved_tile)
        time.sleep(delay)

    # Final pause
    time.sleep(max(delay, 1.0))


# ---------------------------------------------------------------------------
# Search progress
# ---------------------------------------------------------------------------

def display_progress(
    algorithm: str,
    nodes_expanded: int,
    nodes_generated: int,
    frontier_size: int,
    elapsed: float,
    extra: str = "",
) -> None:
    """Print a one-line progress update (overwrites previous line)."""
    msg = (
        f"\r  [{algorithm}] "
        f"expanded={nodes_expanded:>8,}  "
        f"generated={nodes_generated:>9,}  "
        f"frontier={frontier_size:>7,}  "
        f"time={elapsed:6.1f}s"
    )
    if extra:
        msg += f"  {extra}"
    print(msg, end="", flush=True)


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def display_comparison_table(results: List[SearchResult]) -> None:
    """Print a formatted Unicode comparison table for multiple SearchResults."""
    headers = ["Algorithm", "Moves", "Nodes Exp.", "Nodes Gen.", "Time (s)", "Memory", "Status"]

    rows = []
    for r in results:
        if r.timed_out:
            status = "TIMEOUT"
            moves = nodes_exp = nodes_gen = time_s = mem = "—"
        elif r.no_solution:
            status = "NO SOL."
            moves = nodes_exp = nodes_gen = time_s = mem = "—"
        else:
            status = "OK"
            moves = str(r.path_cost)
            nodes_exp = f"{r.nodes_expanded:,}"
            nodes_gen = f"{r.nodes_generated:,}"
            time_s = f"{r.time_seconds:.4f}"
            mem = _format_bytes(r.memory_bytes)
        rows.append([r.algorithm, moves, nodes_exp, nodes_gen, time_s, mem, status])

    # Compute column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    def _row_str(cells, widths, pad=1):
        parts = [cells[i].ljust(widths[i]) for i in range(len(cells))]
        return "│ " + " │ ".join(parts) + " │"

    def _sep(widths, left="├", mid="┼", right="┤", horiz="─"):
        parts = [horiz * (w + 2) for w in widths]
        return left + mid.join(parts) + right

    print()
    print(_c(BOLD + CYAN, "  Algorithm Comparison"))
    print()

    top = _sep(col_widths, "┌", "┬", "┐", "─")
    mid = _sep(col_widths)
    bot = _sep(col_widths, "└", "┴", "┘")

    print("  " + top)
    print("  " + _row_str(headers, col_widths))
    print("  " + mid)
    for i, row in enumerate(rows):
        status = row[-1]
        line = "  " + _row_str(row, col_widths)
        if status == "OK":
            print(_c(GREEN, line) if _COLOR else line)
        elif status == "TIMEOUT":
            print(_c(YELLOW, line) if _COLOR else line)
        else:
            print(_c(RED, line) if _COLOR else line)
    print("  " + bot)
    print()


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    elif n < 1024 ** 2:
        return f"{n/1024:.1f} KB"
    else:
        return f"{n/1024**2:.1f} MB"


# ---------------------------------------------------------------------------
# Optional matplotlib charts
# ---------------------------------------------------------------------------

def generate_charts(results: List[SearchResult], output_dir: str = "results") -> None:
    """
    Generate bar charts comparing algorithms. Saves PNG files to output_dir.
    Silently skips if matplotlib is not available.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
    except ImportError:
        print(_c(GREY, "  [matplotlib not available — skipping chart generation]"))
        return

    os.makedirs(output_dir, exist_ok=True)

    # Filter out failed results
    ok = [r for r in results if not r.timed_out and not r.no_solution]
    if not ok:
        return

    names = [r.algorithm for r in ok]
    x = range(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Algorithm Comparison", fontsize=14, fontweight="bold")

    # Nodes expanded
    axes[0].bar(x, [r.nodes_expanded for r in ok], color="steelblue")
    axes[0].set_title("Nodes Expanded")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))

    # Time
    axes[1].bar(x, [r.time_seconds for r in ok], color="darkorange")
    axes[1].set_title("Time (seconds)")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)

    # Memory
    axes[2].bar(x, [r.memory_bytes / 1024 for r in ok], color="forestgreen")
    axes[2].set_title("Peak Memory (KB)")
    axes[2].set_ylabel("KB")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(names, rotation=20, ha="right", fontsize=8)

    plt.tight_layout()
    chart_path = os.path.join(output_dir, "comparison_charts.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Charts saved to {chart_path}")
