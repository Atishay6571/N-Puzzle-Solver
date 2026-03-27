"""
algorithms package — Search algorithms for the N-puzzle.

SearchResult is defined here so all algorithm modules can import it
without circular dependency issues.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Any


@dataclass
class SearchResult:
    """Captures the outcome and statistics of a single search run."""

    algorithm: str                    # Human-readable algorithm name
    solution_path: List[Tuple[str, Any]]  # [(action, PuzzleState), ...] from start to goal
    path_cost: int                    # Number of moves in solution
    nodes_expanded: int               # Nodes popped from frontier (work done)
    nodes_generated: int              # Nodes added to frontier
    max_frontier_size: int            # Peak frontier size during search
    time_seconds: float               # Wall-clock elapsed time
    memory_bytes: int                 # Peak memory usage (via tracemalloc)
    puzzle_size: int                  # Grid dimension (3 for 8-puzzle, 4 for 15-puzzle)
    timed_out: bool = False           # True if search was cut short by timeout
    no_solution: bool = False         # True if puzzle has no solution

    def is_successful(self) -> bool:
        return not self.timed_out and not self.no_solution and len(self.solution_path) > 0 or self.path_cost == 0

    def summary(self) -> str:
        if self.timed_out:
            return (f"{self.algorithm}: TIMED OUT after {self.time_seconds:.2f}s "
                    f"({self.nodes_expanded:,} nodes expanded)")
        if self.no_solution:
            return f"{self.algorithm}: NO SOLUTION"
        return (
            f"{self.algorithm}: {self.path_cost} moves | "
            f"{self.nodes_expanded:,} expanded | "
            f"{self.nodes_generated:,} generated | "
            f"peak frontier {self.max_frontier_size:,} | "
            f"{self.time_seconds:.4f}s | "
            f"{self.memory_bytes / 1024:.1f} KB"
        )
