"""
Average the supervised-router statistics of a training log over the steps from --min_step on.

    python pkq_configs/local_scripts/qrouter_sup_stats.py <nohup_monitor.log> [--min_step 200]
"""

import argparse
import re

PATTERN = re.compile(
    r"\[loss step=(\d+)\] kl L16=([\d.]+) L26=([\d.]+) router_loss=([\d.]+) .*?"
    r"best layer L16=([\d.]+) L26=[\d.]+ queries routed L16=([\d.]+) L26=[\d.]+ "
    r"mean router prob L16=([\d.]+) L26=[\d.]+ router_accuracy=([\d.]+) router_entropy=([\d.]+)"
)
FIELDS = ["kl_16", "kl_26", "router_loss", "best_16", "routed_16", "prob_16", "accuracy", "entropy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--min_step", type=int, default=200)
    args = parser.parse_args()

    rows = []
    with open(args.log, errors="replace") as f:
        for match in PATTERN.finditer(f.read()):
            step = int(match.group(1))
            if step >= args.min_step:
                rows.append([float(x) for x in match.groups()[1:]])
    n = len(rows)
    print(f"steps >= {args.min_step}: {n}")
    for i, name in enumerate(FIELDS):
        values = [r[i] for r in rows]
        print(f"{name}: mean {sum(values) / n:.4f} min {min(values):.4f} max {max(values):.4f}")
    majority = [max(r[3], 1 - r[3]) for r in rows]
    print(f"majority best-layer share: mean {sum(majority) / n:.4f}")
    extreme = sum(1 for r in rows if r[4] in (0.0, 1.0))
    print(f"steps with all queries routed to one layer: {extreme}/{n}")
    gap = [abs(r[0] - r[1]) for r in rows]
    print(f"|kl_16 - kl_26| of step means: mean {sum(gap) / n:.4f}")


if __name__ == "__main__":
    main()
