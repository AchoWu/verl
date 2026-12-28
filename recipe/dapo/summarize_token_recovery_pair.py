"""Compare the validation checkpoints selected for the A/positive_only experiment."""

import argparse
import json
from pathlib import Path
from statistics import mean

ACCURACY = "val-core/math_dapo/acc/mean@1"
PRIMARY_STEP = 120
LATE_STEPS = (140, 160, 180)
STEPS = (PRIMARY_STEP, *LATE_STEPS)


def read_accuracy(latest: Path) -> dict[int, float]:
    # FileLogger creates a new file on resume. Use older segments only before the
    # first logged step of the newer segment, stopping at a fresh training run.
    accuracy = {}
    cutoff = None
    modified = latest.stat().st_mtime_ns
    older = (p for p in latest.parent.glob("metrics-*.jsonl") if p != latest and p.stat().st_mtime_ns <= modified)
    for path in [latest, *sorted(older, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)]:
        first_step = None
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):  # An interrupted writer can leave a partial last record.
                        break
                    raise
                step = entry["step"]
                if first_step is None:
                    first_step = step
                data = entry["data"]
                if step in STEPS and (cutoff is None or step < cutoff) and ACCURACY in data:
                    accuracy[step] = data[ACCURACY]
        if first_step is None:
            if path == latest:
                break
            continue
        cutoff = first_step if cutoff is None else min(first_step, cutoff)
        if cutoff <= 1 or all(step in accuracy for step in STEPS):
            break
    return accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("positive_only", type=Path)
    args = parser.parse_args()
    baseline = read_accuracy(args.baseline)
    positive = read_accuracy(args.positive_only)

    print(f"\nPaired validation accuracy (primary step {PRIMARY_STEP}; delta = positive_only minus A)")
    print(f"{'step':>18} {'A':>10} {'positive_only':>14} {'delta (pp)':>12}")
    rows = [(str(step), baseline.get(step), positive.get(step)) for step in STEPS]
    late_means = [
        mean(group[step] for step in LATE_STEPS) if all(step in group for step in LATE_STEPS) else None
        for group in (baseline, positive)
    ]
    rows.append(("mean(140,160,180)", *late_means))
    for label, a, b in rows:
        delta = f"{100 * (b - a):+.2f}" if a is not None and b is not None else "N/A"
        a_pct = f"{a:.2%}" if a is not None else "N/A"
        b_pct = f"{b:.2%}" if b is not None else "N/A"
        print(f"{label:>18} {a_pct:>10} {b_pct:>14} {delta:>12}")


if __name__ == "__main__":
    main()
