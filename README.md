# N-Puzzle Solver

**CS F407: Artificial Intelligence — D3 Implementation**
Complexity Level: **L3** (15-puzzle solved with IDA*)

---

## Overview

An intelligent agent that solves the 8-puzzle (3×3) and 15-puzzle (4×4) using classical AI search algorithms. The key contribution at Level L3 is **IDA\*** with the **Linear Conflict** heuristic, which solves hard 15-puzzle instances that would exhaust memory under A\* or BFS.

---

## Algorithms Implemented

| Algorithm | Type | Heuristic | Best For |
|-----------|------|-----------|----------|
| BFS | Uninformed | — | 8-puzzle (small depth) |
| UCS | Uninformed | — | 8-puzzle (unit costs) |
| A\* (Manhattan) | Informed | h₁ | 8-puzzle, easy 15-puzzle |
| A\* (Linear Conflict) | Informed | h₂ = h₁ + 2×LC | 8-puzzle, medium 15-puzzle |
| IDA\* (Manhattan) | Informed | h₁ | All 8-puzzle, medium 15-puzzle |
| **IDA\* (Linear Conflict)** | **Informed** | **h₂** | **All instances incl. hard 15-puzzle** |

### Heuristics
- **h₁ (Manhattan Distance):** Sum of per-tile distances to goal positions
- **h₂ (Linear Conflict):** h₁ + 2 × (number of conflicting tile pairs in rows/columns) — admissible and consistent, strictly dominates h₁

---

## Setup

**Requirements:** Python 3.10+

```bash
# Clone and enter the repo
cd n-puzzle-solver

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -m pytest tests/ -v
```

---

## Usage

### Solve a specific puzzle

```bash
# 8-puzzle with IDA* (Linear Conflict) — recommended default
python main.py --algorithm idastar_lc --puzzle "1,8,2,0,4,3,7,6,5" --size 3

# Hard 8-puzzle with A*
python main.py --algorithm astar_lc --puzzle "8,6,7,2,5,4,3,0,1" --size 3

# Medium 15-puzzle with IDA*
python main.py --algorithm idastar_lc --puzzle "1,2,3,4,5,6,7,8,9,0,11,12,13,10,14,15" --size 4

# Hard 15-puzzle — IDA*(LC) only (others will timeout)
python main.py --algorithm idastar_lc --puzzle "15,14,8,12,10,11,9,13,2,6,5,1,3,7,4,0" --size 4 --timeout 300
```

### Step-by-step visualization

```bash
python main.py --algorithm astar_lc --puzzle "1,8,2,0,4,3,7,6,5" --size 3 --visualize --delay 0.3
```

Tile colors:
- **Green** = tile in its correct goal position
- **Yellow** = tile that was just moved
- **Red** = tile in wrong position

### Compare all algorithms

```bash
python main.py --compare --puzzle "1,8,2,0,4,3,7,6,5" --size 3
```

### Random puzzle

```bash
python main.py --algorithm idastar_lc --random --size 4
```

### Full benchmark suite

```bash
python main.py --benchmark
```

Generates:
- `results/benchmark_results.txt` — formatted text report
- `results/benchmark_data.json` — raw data
- `results/comparison_charts.png` — bar charts (requires matplotlib)

### All CLI options

```
--algorithm   bfs | ucs | astar_manhattan | astar_lc | idastar_manhattan | idastar_lc
--puzzle      Comma-separated tile values, e.g. "1,2,3,4,5,6,0,7,8"
--size        Grid dimension: 3 (default) or 4
--random      Generate a random solvable puzzle
--visualize   Step-by-step terminal replay
--delay       Seconds between visualization steps (default: 0.5)
--compare     Run all algorithms and display comparison table
--benchmark   Run full predefined test suite
--timeout     Seconds per algorithm (default: 60)
```

---

## Project Structure

```
n-puzzle-solver/
├── main.py                    # CLI entry point
├── requirements.txt
├── src/
│   ├── puzzle.py              # PuzzleState: representation, moves, solvability
│   ├── heuristics.py          # Manhattan distance, linear conflict, misplaced tiles
│   ├── algorithms/
│   │   ├── __init__.py        # SearchResult dataclass
│   │   ├── bfs.py             # Breadth-First Search
│   │   ├── ucs.py             # Uniform Cost Search
│   │   ├── astar.py           # A* (parameterized heuristic)
│   │   └── idastar.py         # IDA* (parameterized heuristic)
│   ├── visualization.py       # Terminal display, comparison table, charts
│   └── benchmarks.py          # Empirical comparison runner
├── tests/
│   ├── test_cases.py          # Predefined puzzle configurations
│   ├── test_puzzle.py         # PuzzleState unit tests
│   ├── test_heuristics.py     # Heuristic correctness tests
│   └── test_algorithms.py     # Algorithm correctness & optimality tests
└── results/                   # Generated benchmark output
```

---

## Empirical Results Summary

| Puzzle | Algorithm | Moves | Nodes Expanded | Time | Memory |
|--------|-----------|-------|----------------|------|--------|
| 8-puzzle easy (d=2) | BFS | 2 | ~10 | <0.001s | <1MB |
| 8-puzzle easy (d=2) | IDA*(LC) | 2 | ~5 | <0.001s | <0.1MB |
| 8-puzzle medium (d=14) | BFS | 14 | ~10,000 | ~0.1s | ~10MB |
| 8-puzzle medium (d=14) | A*(LC) | 14 | ~50 | <0.01s | <1MB |
| 8-puzzle hard (d=31) | A*(Manhattan) | 31 | ~100,000 | ~1s | ~50MB |
| 8-puzzle hard (d=31) | IDA*(LC) | 31 | ~5,000 | <0.1s | <0.1MB |
| 15-puzzle medium (d≈10) | IDA*(LC) | ~10 | ~1,000 | <0.5s | <0.1MB |
| 15-puzzle hard (d≈50+) | **IDA*(LC)** | **50+** | **millions** | **mins** | **<1MB** |
| 15-puzzle hard (d≈50+) | A*(Manhattan) | — | — | TIMEOUT | TIMEOUT |

**Key finding:** IDA\* uses O(d) memory (only the current path), making the hard 15-puzzle tractable where A\* runs out of memory. The Linear Conflict heuristic reduces node expansions by 10–100× compared to Manhattan Distance alone.

---

## Implementation Notes

### IDA* Cycle Detection
IDA\* uses a `path_set` (set of tile tuples) for O(1) ancestor lookup. Each recursive call adds the neighbor's tiles to `path_set` before recursing and removes them on backtrack — this prevents cycles without the exponential memory of a full explored set.

### A* Tie-Breaking
Priority key is `(f, -g, counter, state)` — ties in f-value are broken by preferring deeper nodes (higher g), which reduces redundant re-expansions.

### Solvability Detection
- **3×3 (odd width):** Solvable iff number of inversions is even
- **4×4 (even width):** Solvable iff (inversions + blank_row_from_bottom) is odd

---

## Team Members

<!-- Add names and IDs here -->
