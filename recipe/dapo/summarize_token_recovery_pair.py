"""Report the validation checkpoints used for token recovery comparisons."""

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
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("positive_only", type=Path, nargs="?")
    parser.add_argument("--up-dapo", type=Path, help="Report UP-DAPO alone or alongside A and positive_only.")
    args = parser.parse_args()
    groups = {}
    if args.baseline is not None:
        if args.positive_only is None:
            parser.error("supply both A and positive_only logs for a comparison")
        groups.update(A=read_accuracy(args.baseline), positive_only=read_accuracy(args.positive_only))
    if args.up_dapo is not None:
        groups["up_dapo"] = read_accuracy(args.up_dapo)
    if not groups:
        parser.error("provide the A and positive_only logs, or --up-dapo LOG")

    comparison = list(groups)[-2:]
    if len(comparison) == 2:
        left, right = comparison
        print(f"\nPaired validation accuracy (primary step {PRIMARY_STEP}; delta = {right} minus {left})")
    else:
        print(f"UP-DAPO validation accuracy (primary step {PRIMARY_STEP})")
    print(f"{'step':>18}" + "".join(f" {name:>14}" for name in groups) + ("   delta (pp)" if len(groups) > 1 else ""))
    rows = [(str(step), [group.get(step) for group in groups.values()]) for step in STEPS]
    late_means = [
        mean(group[step] for step in LATE_STEPS) if all(step in group for step in LATE_STEPS) else None
        for group in groups.values()
    ]
    rows.append(("mean(140,160,180)", late_means))
    for label, values in rows:
        cells = [f"{v:.2%}" if v is not None else "N/A" for v in values]
        if len(groups) > 1:
            a, b = values[-2:]
            cells.append(f"{100 * (b - a):+.2f}" if a is not None and b is not None else "N/A")
        print(f"{label:>18}" + "".join(f" {cell:>14}" for cell in cells))


if __name__ == "__main__":
    main()
