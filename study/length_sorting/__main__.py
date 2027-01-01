"""Run the offline length sorting replay from the repository root."""

from . import BETA, DRAWS, SEED, replay


def main():
    result = replay()
    print(f"Verified both scoring passes and {DRAWS} paired orders (seed {SEED}).")
    print(f"Reversals from file order: {len(result.file_pairs)}")
    for n, count in sorted(result.histogram.items()):
        print(f"Shuffles with {n} reversals: {count}")
    for (i, j), count in sorted(result.winners.items()):
        print(f"Winning beta {BETA[i]} -> {BETA[j]}: {count} draws")
    print(f"Pairwise ties across shuffled and sorted orders: {result.ties}")
    print("Beta pair       File reversal    Shuffled reversals")
    for i, j in sorted(set(result.file_pairs) | set(result.frequencies)):
        in_file = "yes" if (i, j) in result.file_pairs else "no"
        print(f"{BETA[i]}/{BETA[j]}     {in_file:17}{result.frequencies[i, j]}")


if __name__ == "__main__":
    main()
