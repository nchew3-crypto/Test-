"""
Traveling Salesman Problem (TSP) Solver

Algorithms:
  - Brute force (exact, feasible for n <= 10)
  - Nearest neighbor heuristic (fast greedy approximation)
  - 2-opt local search (improves any initial tour)
"""

import math
import itertools
import random
import time


def euclidean(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def tour_length(tour, dist):
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


def build_dist_matrix(cities):
    n = len(cities)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i][j] = euclidean(cities[i], cities[j])
    return dist


# ---------------------------------------------------------------------------
# 1. Brute force (exact)
# ---------------------------------------------------------------------------

def brute_force(cities):
    """Exact solution via exhaustive permutation search. O(n!) — use n <= 10."""
    n = len(cities)
    if n == 0:
        return [], 0.0

    dist = build_dist_matrix(cities)
    best_tour = None
    best_len = float("inf")

    for perm in itertools.permutations(range(1, n)):
        tour = [0] + list(perm)
        length = tour_length(tour, dist)
        if length < best_len:
            best_len = length
            best_tour = tour[:]

    return best_tour, best_len


# ---------------------------------------------------------------------------
# 2. Nearest-neighbor heuristic
# ---------------------------------------------------------------------------

def nearest_neighbor(cities, start=0):
    """Greedy nearest-neighbor tour. O(n^2)."""
    n = len(cities)
    if n == 0:
        return [], 0.0

    dist = build_dist_matrix(cities)
    visited = [False] * n
    tour = [start]
    visited[start] = True

    for _ in range(n - 1):
        current = tour[-1]
        nearest = min(
            (j for j in range(n) if not visited[j]),
            key=lambda j: dist[current][j],
        )
        tour.append(nearest)
        visited[nearest] = True

    return tour, tour_length(tour, dist)


# ---------------------------------------------------------------------------
# 3. 2-opt local search
# ---------------------------------------------------------------------------

def two_opt(cities, initial_tour=None):
    """
    Improve a tour with 2-opt swaps until no improvement is found.
    If no initial tour is provided, starts from nearest-neighbor.
    """
    n = len(cities)
    if n == 0:
        return [], 0.0

    dist = build_dist_matrix(cities)

    if initial_tour is None:
        tour, _ = nearest_neighbor(cities)
    else:
        tour = initial_tour[:]

    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                # Reverse the segment between i and j
                new_tour = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
                if tour_length(new_tour, dist) < tour_length(tour, dist):
                    tour = new_tour
                    improved = True

    return tour, tour_length(tour, dist)


# ---------------------------------------------------------------------------
# Convenience: solve with the best available algorithm
# ---------------------------------------------------------------------------

def solve(cities, algorithm="auto"):
    """
    Solve TSP for a list of (x, y) city coordinates.

    algorithm:
      "auto"            — brute_force if n<=10, else 2-opt
      "brute_force"     — exact (slow for n>10)
      "nearest_neighbor"— fast greedy
      "two_opt"         — 2-opt improvement on nearest-neighbor tour
    """
    n = len(cities)
    if algorithm == "auto":
        algorithm = "brute_force" if n <= 10 else "two_opt"

    if algorithm == "brute_force":
        return brute_force(cities)
    elif algorithm == "nearest_neighbor":
        return nearest_neighbor(cities)
    elif algorithm == "two_opt":
        return two_opt(cities)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm!r}")


# ---------------------------------------------------------------------------
# Demo / CLI
# ---------------------------------------------------------------------------

def _random_cities(n, seed=42):
    rng = random.Random(seed)
    return [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]


def _print_result(label, tour, length, elapsed):
    route = " -> ".join(str(c) for c in tour) + f" -> {tour[0]}"
    print(f"[{label}]")
    print(f"  Tour   : {route}")
    print(f"  Length : {length:.4f}")
    print(f"  Time   : {elapsed*1000:.2f} ms\n")


if __name__ == "__main__":
    # Small example — compare all three algorithms
    small_cities = _random_cities(8)
    print(f"Cities ({len(small_cities)}):")
    for i, c in enumerate(small_cities):
        print(f"  {i}: ({c[0]:.1f}, {c[1]:.1f})")
    print()

    for algo in ("brute_force", "nearest_neighbor", "two_opt"):
        t0 = time.perf_counter()
        tour, length = solve(small_cities, algorithm=algo)
        elapsed = time.perf_counter() - t0
        _print_result(algo, tour, length, elapsed)

    # Larger example — 2-opt scales well
    large_cities = _random_cities(50, seed=7)
    print(f"--- Larger instance: {len(large_cities)} cities ---\n")
    for algo in ("nearest_neighbor", "two_opt"):
        t0 = time.perf_counter()
        tour, length = solve(large_cities, algorithm=algo)
        elapsed = time.perf_counter() - t0
        _print_result(algo, tour, length, elapsed)
