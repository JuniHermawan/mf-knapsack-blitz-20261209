"""Exact 0/1 knapsack solver for batches of cases.

Reads the test batch from ``/input/<id>.in`` (the only file in
``/input``, or ``$MAKEFUN_INPUT_DIR``) and writes one maximum total
value per case to ``/output/<id>.out`` (or ``$MAKEFUN_OUTPUT_DIR``).

Every case meets one of four bounds, so the solver picks, per case,
the method that is fast under the bound that case meets:

* every usable item fits -> the sum of the values;
* at most 30 usable items -> meet in the middle;
* n * W small -> dynamic programming over capacities;
* n * (total value) small -> dynamic programming over values;
* otherwise -> the Pareto frontier of (weight, value) pairs, built
  item by item with dominated pairs pruned away.

Only the standard library is used. Input is parsed as one flat list
of ints, which is the fastest shape for up to 60,000 items.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def meet_in_middle(items, cap):
    """Exact optimum for at most ~34 items by splitting the set."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(w + sw, v + sv) for sw, sv in sums]
        return sums

    # Right half: sort by weight, keep only pairs whose value beats
    # every lighter pair (the Pareto frontier, weight ascending).
    frontier = sorted(subsets(right))
    weights = []
    best = []
    top = -1
    for w, v in frontier:
        if w > cap:
            continue
        if v > top:
            top = v
            weights.append(w)
            best.append(v)
    ans = 0
    for w, v in subsets(left):
        if w > cap:
            continue
        i = bisect_right(weights, cap - w) - 1
        if i >= 0 and v + best[i] > ans:
            ans = v + best[i]
    return ans


def dp_capacity(items, cap):
    """Exact optimum by DP over capacities; fast when n * W is small."""
    dp = [0] * (cap + 1)
    reach = 0  # greatest weight reachable so far; nothing above it can score
    for w, v in items:
        new_reach = min(cap, reach + w)
        # Fill the newly covered range with the best value so far:
        # with earlier items alone, no subset weighs more than reach,
        # so every weight up to new_reach scores at least dp[reach].
        base = dp[reach]
        for c in range(reach + 1, new_reach + 1):
            dp[c] = base
        reach = new_reach
        # Reversed loop: each item is taken at most once.
        for c in range(reach, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[cap]


def dp_value(items, cap, total_value):
    """Exact optimum by DP over values; fast when n * sum(v) is small.

    dp[x] is the least weight reaching total value x.
    """
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        for x in range(total_value, v - 1, -1):
            nw = dp[x - v] + w
            if nw < dp[x]:
                dp[x] = nw
    ans = 0
    for x in range(total_value, -1, -1):
        if dp[x] <= cap:
            ans = x
            break
    return ans


def pareto(items, cap):
    """Exact optimum via the non-dominated (weight, value) frontier."""
    frontier = [(0, 0)]  # weight ascending, value strictly increasing
    for w, v in items:
        merged = []
        cand = [(fw + w, fv + v) for fw, fv in frontier
                if fw + w <= cap]
        i = j = 0
        top = -1
        while i < len(frontier) or j < len(cand):
            if j >= len(cand) or (i < len(frontier)
                                  and frontier[i][0] <= cand[j][0]):
                pair = frontier[i]
                i += 1
            else:
                pair = cand[j]
                j += 1
            if pair[1] > top:
                top = pair[1]
                merged.append(pair)
        frontier = merged
    return frontier[-1][1] if frontier else 0


def solve_case(items, cap):
    """Maximum total value for one case; ``items`` are (weight, value)."""
    usable = [(w, v) for w, v in items if w <= cap and v > 0]
    if not usable:
        return 0
    total_weight = 0
    total_value = 0
    for w, v in usable:
        total_weight += w
        total_value += v
    if total_weight <= cap:
        return total_value
    n = len(usable)
    if n <= 34:
        return meet_in_middle(usable, cap)
    if n * cap <= 2000000:
        return dp_capacity(usable, cap)
    if n * total_value <= 2000000:
        return dp_value(usable, cap, total_value)
    return pareto(usable, cap)


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    in_path = os.path.join(in_dir, names[0])
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    total = nums[pos]
    pos += 1
    answers = []
    for _ in range(total):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        items = [(nums[pos + 2 * i], nums[pos + 2 * i + 1])
                 for i in range(n)]
        pos += 2 * n
        answers.append(str(solve_case(items, cap)))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(names[0])[0]
    with open(os.path.join(out_dir, stem + ".out"), "w",
              encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(answers))
        fh.write("\n")


if __name__ == "__main__":
    main()
