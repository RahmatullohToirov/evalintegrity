"""Exact loss comparisons for overlapping, right-padded action chunks."""

from fractions import Fraction
from itertools import combinations, product

from evalintegrity import audit_reduction

# (episode length, prediction horizon), in frames. Each prediction is a scalar.
EPISODES = ((6, 6), (7, 3))
# (CPU workers, chunks per worker)
LAYOUTS = ((1, 2), (1, 4), (2, 2))


def chunks(trace, horizon):
    """A frame has the same error in every window containing it."""
    return [tuple(map(int, trace[i : i + horizon])) for i in range(len(trace))]


def batches(windows, workers, size):
    """Stride over chunk starts by rank, retaining only real forwards."""
    for rank in range(workers):
        shard = windows[rank::workers]
        for start in range(0, len(shard), size):
            yield shard[start : start + size]


def mean(windows):
    return Fraction(sum(map(sum, windows)), sum(map(len, windows)))


def reported(windows, layout):
    weighted = sum(len(batch) * mean(batch) for batch in batches(windows, *layout))
    return weighted / len(windows)


def all_scores(frames, horizon):
    """Two reference means and three batch layouts for every binary error trace."""
    results = {}
    for bits in product("01", repeat=frames):
        trace = "".join(bits)
        windows = chunks(trace, horizon)
        results[trace] = {
            "chunk": sum(mean([w]) for w in windows) / frames,
            "position": mean(windows),
            **{layout: reported(windows, layout) for layout in LAYOUTS},
        }
    return results


def reversals(results, single_size):
    """List pairs where both references and one worker agree, but two reverse."""
    eligible = 0
    flipped = []
    for left, right in combinations(results, 2):
        a, b = results[left], results[right]
        chunk = a["chunk"] - b["chunk"]
        position = a["position"] - b["position"]
        if chunk * position <= 0:
            continue
        eligible += 1
        single = a[1, single_size] - b[1, single_size]
        double = a[2, 2] - b[2, 2]
        if chunk * single > 0 and chunk * double < 0:
            flipped.append((left, right) if chunk < 0 else (right, left))
    return eligible, flipped


def check_pair(pair, horizon, layout, logged):
    """Audit logged scores against one vote per valid scalar using batch sums."""
    if len(pair[0]) != len(pair[1]):
        raise ValueError("Both predictions must cover the same frames")
    first, second = (batches(chunks(t, horizon), *layout) for t in pair)
    groups = []
    for i, (a, b) in enumerate(zip(first, second, strict=True)):
        groups.append(
            dict(
                id=i,
                count=sum(map(len, a)),
                baseline=sum(map(sum, a)),
                candidate=sum(map(sum, b)),
            )
        )
    n = len(pair[0])
    return audit_reduction(
        groups,
        reported=logged,
        sums=True,
        expected_count=sum(min(i, horizon) for i in range(1, n + 1)),
        lower_is_better=True,
        atol=1e-7,
    )


if __name__ == "__main__":
    for frames, horizon in EPISODES:
        results = all_scores(frames, horizon)
        for size in (4, 2):
            eligible, flipped = reversals(results, size)
            print(
                f"{frames} frames, horizon {horizon}, 1x{size} to 2x2: "
                f"{len(flipped)}/{eligible} strict reversals among reference agreements"
            )
            for pair in flipped:
                logged = tuple(float(results[t][2, 2]) for t in pair)
                report = check_pair(pair, horizon, (2, 2), logged)
                corrected = check_pair(pair, horizon, (2, 2), report.pooled.means)
                if not report.reversed or not corrected.ok:
                    raise ValueError(f"Unexpected reduction for {pair}")
                print(*pair, "per position", report.pooled.means, "two workers", logged)
