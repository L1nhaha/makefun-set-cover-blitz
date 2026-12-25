"""Set Cover Blitz: exact optimum by iterative-deepening decision search.

Instead of branch-and-bound, this solver asks "can k subsets cover?" for
k = lower bound, lower bound + 1, ... and returns the first k that works.
The decision search picks the uncovered element with the fewest covering
subsets and tries each of them; a packing bound (mutually exclusive
uncovered elements) and the widest-subset ceiling bound cut branches that
cannot finish within the remaining budget.  Subsets are int bit masks;
duplicates and subsets contained in another subset are removed up front,
and a greedy cover caps how far k ever needs to climb.
"""

import os
import sys

sys.setrecursionlimit(10000)


def _useful_masks(masks):
    masks = sorted({m for m in masks if m}, key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        if all(m & k != m for k in kept):
            kept.append(m)
    return kept


def _greedy_size(uncovered, masks):
    size = 0
    while uncovered:
        pick = max(masks, key=lambda m: (m & uncovered).bit_count())
        if not pick & uncovered:
            return None
        uncovered &= ~pick
        size += 1
    return size


def minimum_cover(universe, masks):
    union = 0
    for m in masks:
        union |= m
    if union & universe != universe:
        return -1
    masks = tuple(_useful_masks(masks))
    size = universe.bit_count()
    by_element = [[] for _ in range(size)]
    for m in masks:
        rest = m
        while rest:
            bit = rest & -rest
            by_element[bit.bit_length() - 1].append(m)
            rest ^= bit
    by_element = tuple(tuple(opts) for opts in by_element)
    order = tuple(sorted(range(size), key=lambda e: len(by_element[e])))
    widest = masks[0].bit_count()
    failed = set()

    def lower_bound(uncovered):
        return -(-uncovered.bit_count() // widest)

    def can_cover(uncovered, budget):
        if not uncovered:
            return True
        if budget == 0 or lower_bound(uncovered) > budget:
            return False
        key = (uncovered, budget)
        if key in failed:
            return False
        # Most-constrained uncovered element first.
        options, fewest = None, 10 ** 9
        for e in order:
            if (uncovered >> e) & 1:
                opts = by_element[e]
                if len(opts) < fewest:
                    options, fewest = opts, len(opts)
                    if fewest == 1:
                        break
        for m in options:
            if can_cover(uncovered & ~m, budget - 1):
                return True
        failed.add(key)
        return False

    start = lower_bound(universe)
    cap = _greedy_size(universe, masks)
    for k in range(start, cap + 1):
        if can_cover(universe, k):
            return k
    return cap


def run_batch(data):
    it = iter(map(int, data.split()))
    answers = []
    for _ in range(next(it)):
        universe_size, subset_count = next(it), next(it)
        masks = []
        for _ in range(subset_count):
            mask = 0
            for _ in range(next(it)):
                mask |= 1 << next(it)
            masks.append(mask)
        answers.append(str(minimum_cover((1 << universe_size) - 1, masks)))
    return "\n".join(answers) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(n for n in os.listdir(in_dir) if n.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        answer = run_batch(fh.read())
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(answer)


if __name__ == "__main__":
    main()
