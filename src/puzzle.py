"""
puzzle.py — N-Puzzle state representation, move generation, solvability detection.

Tiles are stored as a flat tuple of length size*size.
The blank tile is represented by 0.
Actions refer to the direction the BLANK moves:
  UP    → blank swaps with tile above  (blank_pos - size)
  DOWN  → blank swaps with tile below  (blank_pos + size)
  LEFT  → blank swaps with tile left   (blank_pos - 1)
  RIGHT → blank swaps with tile right  (blank_pos + 1)
"""

import random
from typing import List, Tuple


class PuzzleState:
    """Represents a single configuration of an N×N sliding puzzle."""

    __slots__ = ("tiles", "size", "blank_pos")

    def __init__(self, tiles: tuple, size: int = 3):
        if len(tiles) != size * size:
            raise ValueError(f"Expected {size*size} tiles, got {len(tiles)}")
        self.tiles = tiles
        self.size = size
        self.blank_pos = tiles.index(0)

    # ------------------------------------------------------------------
    # Identity & ordering
    # ------------------------------------------------------------------

    def __eq__(self, other) -> bool:
        return isinstance(other, PuzzleState) and self.tiles == other.tiles and self.size == other.size

    def __hash__(self) -> int:
        return hash((self.tiles, self.size))

    def __lt__(self, other) -> bool:
        # Used as tiebreaker in heapq; compare tile tuples lexicographically.
        return self.tiles < other.tiles

    def __repr__(self) -> str:
        return f"PuzzleState(size={self.size}, tiles={self.tiles})"

    # ------------------------------------------------------------------
    # Move generation
    # ------------------------------------------------------------------

    def get_neighbors(self) -> List[Tuple[str, "PuzzleState"]]:
        """Return list of (action, new_state) for all valid moves."""
        neighbors = []
        bp = self.blank_pos
        size = self.size
        tiles = self.tiles

        # UP: blank moves up → swap blank with the tile at (bp - size)
        if bp >= size:
            new_tiles = list(tiles)
            new_tiles[bp], new_tiles[bp - size] = new_tiles[bp - size], new_tiles[bp]
            neighbors.append(("UP", PuzzleState(tuple(new_tiles), size)))

        # DOWN: blank moves down → swap blank with tile at (bp + size)
        if bp < size * (size - 1):
            new_tiles = list(tiles)
            new_tiles[bp], new_tiles[bp + size] = new_tiles[bp + size], new_tiles[bp]
            neighbors.append(("DOWN", PuzzleState(tuple(new_tiles), size)))

        # LEFT: blank moves left → swap blank with tile at (bp - 1)
        if bp % size != 0:
            new_tiles = list(tiles)
            new_tiles[bp], new_tiles[bp - 1] = new_tiles[bp - 1], new_tiles[bp]
            neighbors.append(("LEFT", PuzzleState(tuple(new_tiles), size)))

        # RIGHT: blank moves right → swap blank with tile at (bp + 1)
        if bp % size != size - 1:
            new_tiles = list(tiles)
            new_tiles[bp], new_tiles[bp + 1] = new_tiles[bp + 1], new_tiles[bp]
            neighbors.append(("RIGHT", PuzzleState(tuple(new_tiles), size)))

        return neighbors

    # ------------------------------------------------------------------
    # Goal check
    # ------------------------------------------------------------------

    def is_goal(self) -> bool:
        """Goal state: tiles 1..N²-1 in order, then 0."""
        n = self.size * self.size
        return self.tiles == tuple(range(1, n)) + (0,)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def display(self) -> str:
        """Return a formatted grid string suitable for printing."""
        size = self.size
        max_val = size * size - 1
        width = len(str(max_val))
        rows = []
        for r in range(size):
            row_tiles = self.tiles[r * size: (r + 1) * size]
            row_str = " ".join(
                " " * width if t == 0 else str(t).rjust(width)
                for t in row_tiles
            )
            rows.append(f"| {row_str} |")
        separator = "+" + "-" * (size * (width + 1) + 1) + "+"
        lines = [separator] + rows + [separator]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Solvability
    # ------------------------------------------------------------------

    @staticmethod
    def is_solvable(tiles: tuple, size: int) -> bool:
        """
        Determine whether a puzzle configuration is solvable.

        For odd grid width (e.g. 3×3):
            Solvable iff the number of inversions is even.

        For even grid width (e.g. 4×4):
            Let blank_row_from_bottom = size - (blank_index // size).
            Solvable iff (inversions + blank_row_from_bottom) is odd.
        """
        # Count inversions: pairs (i, j) where i < j, tiles[i] > tiles[j], neither is 0
        flat = [t for t in tiles if t != 0]
        inversions = 0
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                if flat[i] > flat[j]:
                    inversions += 1

        if size % 2 == 1:
            # Odd width: solvable iff inversions even
            return inversions % 2 == 0
        else:
            # Even width: use blank row position from bottom
            blank_idx = tiles.index(0)
            blank_row_from_bottom = size - (blank_idx // size)
            return (inversions + blank_row_from_bottom) % 2 == 1

    # ------------------------------------------------------------------
    # Random generation
    # ------------------------------------------------------------------

    @staticmethod
    def generate_random(size: int) -> "PuzzleState":
        """Generate a random solvable puzzle of the given size."""
        n = size * size
        tiles = list(range(n))
        while True:
            random.shuffle(tiles)
            t = tuple(tiles)
            if PuzzleState.is_solvable(t, size):
                return PuzzleState(t, size)
