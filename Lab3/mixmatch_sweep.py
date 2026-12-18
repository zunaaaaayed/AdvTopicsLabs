"""Validation sweep of the MixMatch fine-tuning learning rate (25% configuration).

The main run used lr 0.01, which first lowered validation accuracy for both
MixMatch and its labelled-only control. This script repeats Exercise 1 at 25%
with smaller learning rates, loading the Exercise 0 baseline from the main
artifacts. Only validation accuracy is used to choose; test is recorded.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semi_supervised as lab  # noqa: E402

classification = lab.classification


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main-artifacts", default=str(lab.LAB3 / "artifacts"))
    parser.add_argument(
        "--output-dir", default=str(lab.LAB3 / "artifacts/mixmatch_sweep")
    )
    parser.add_argument("--ratio", type=float, default=0.25)
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.001, 0.003])
    cli = parser.parse_args()
    sys.argv = [sys.argv[0], "--output-dir", cli.output_dir]
    args = lab.parse_args()
    run = lab.Runner(args)
    main_artifacts = Path(cli.main_artifacts)
    run.checkpoints.rmdir()
    run.checkpoints = main_artifacts / "checkpoints"
    run._data[cli.ratio] = lab.SemiSupervisedCifar100(
        cli.ratio,
        args.data_dir,
        args.split,
        main_artifacts / "subsets",
        args.seed,
        "cuda",
    )
    lab.write_config(args, run.output, ["mixmatch_sweep"])
    rows = []
    for lr in cli.lrs:
        args.mixmatch_lr = lr
        for control in (False, True):
            method = "mixup_control" if control else "mixmatch"
            name = f"{method}_{lab.tag(cli.ratio)}_lr{lr:g}"
            generator, _ = run.start()
            model = run.classifier(f"baseline_{lab.tag(cli.ratio)}")
            began = time.perf_counter()
            history, best = classification.train_mixmatch(
                model, run.data(cli.ratio), args, generator, name, control
            )
            seconds = time.perf_counter() - began
            lab.write_rows(run.histories / f"{name}.csv", history)
            row = lab.classifier_row(
                model, run.data(cli.ratio), method, cli.ratio, best, seconds
            )
            rows.append({**row, "lr": lr})
    run.finish("mixmatch_sweep", rows)


if __name__ == "__main__":
    main()
