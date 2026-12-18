import torch

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import classification  # noqa: E402
import metric_learning  # noqa: E402
from common import (  # noqa: E402
    LAB1,
    LAB3,
    ConvNet,
    EmbeddingNet,
    environment_info,
    file_sha256,
    load_model,
    seed_everything,
    write_json,
    write_rows,
)
from dataset import SemiSupervisedCifar100  # noqa: E402

BASELINE_VALIDATION, BASELINE_TEST = 0.7361, 0.7323
RATIOS = (0.25, 0.5)

"""
The goal is to implement two methods for semi-supervised learning based on the MixMatch approach (Exercise 2) and a
distance-based learning approach (Exercise 3). Similar to the previous labs, we will be using the Cifar-100 dataset in
2 different configurations: using 25% and 50% of the original labels, while the rest will be unlabelled and used for
the semi-supervision. To fairly compare these methods, you'll have to build one baseline for each configuration
(exercises 0 and 2)

Recommendations:

For each configuration, the same subsets of data must be used to train the baseline and the methods for each exercise.
For fair comparison, the test set will be kept untouched, and the same will be used to evaluate all models.
When building the sub-set, it is recommended to keep the data balanced as in the original dataset. This can be done by
randomly sampling the data for each class separately.
The architecture from previous labs can be reused if the model with the full data was around 60% accuracy. Otherwise,
it is advised to use a better model.
When doing semi-supervised learning, always initialize the models with the baseline ( the model trained using
supervision on the same data).
"""


class Runner:
    """Datasets, checkpoints and result files shared by every exercise."""

    def __init__(self, args):
        self.args = args
        self.output = Path(args.output_dir)
        self.checkpoints = self.output / "checkpoints"
        self.histories = self.output / "histories"
        for path in (self.output, self.checkpoints, self.histories):
            path.mkdir(parents=True, exist_ok=True)
        self._data = {}

    def data(self, ratio):
        if ratio not in self._data:
            self._data[ratio] = SemiSupervisedCifar100(
                ratio,
                self.args.data_dir,
                self.args.split,
                Path(self.args.subset_dir or self.output / "subsets"),
                self.args.seed,
                "cuda",
                self.args.download,
            )
        return self._data[ratio]

    def start(self, offset=0):
        """Reset every random source before a run, so each run is reproducible alone."""
        seed = self.args.seed + offset
        seed_everything(seed)
        return (
            torch.Generator(device="cuda").manual_seed(seed),
            np.random.default_rng(seed),
        )

    def checkpoint(self, name):
        return self.checkpoints / f"{name}.pt"

    def save(self, model, name, history):
        torch.save(model.state_dict(), self.checkpoint(name))
        write_rows(self.histories / f"{name}.csv", history)

    def classifier(self, name):
        if name == "baseline_100":
            return load_model(self.args.baseline, "cuda")
        return load_model(self.checkpoint(name), "cuda")

    def embedding(self, name):
        model = EmbeddingNet().cuda()
        model.load_state_dict(
            torch.load(self.checkpoint(name), map_location="cuda", weights_only=True)
        )
        return model

    def finish(self, exercise, rows):
        write_json(self.output / f"{exercise}_results.json", rows)
        flat = [
            {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
            for row in rows
        ]
        write_rows(self.output / f"{exercise}_results.csv", flat)


def tag(ratio):
    return round(100 * ratio)


def classifier_row(model, data, method, ratio, best_epoch, seconds):
    return {
        "method": method,
        "ratio": ratio,
        "labelled": len(data.labelled_idx),
        "unlabelled": len(data.unlabelled_idx),
        "best_epoch": best_epoch,
        "val_accuracy": classification.evaluate(model, data, "val")["accuracy"],
        "test_accuracy": classification.evaluate(model, data, "test")["accuracy"],
        "train_seconds": seconds,
    }


"""
Exercise 0: building baselines
Build a class to construct the dataset for each configuration. Then, for each configuration, train a baseline model
using only the retained labelled data. For a full comparison, also train a model using all data (100% ratio -
supervised learning).

[Question 1] Draw the accuracy / retained label ratio curve. Conclude on the importance of labelled data. Which model
would you keep, and why?
"""


def exercise0(run):
    args, rows = run.args, []
    for ratio in RATIOS:
        data = run.data(ratio)
        generator, _ = run.start()
        model = ConvNet().cuda()
        began = time.perf_counter()
        history, best = classification.train_supervised(
            model,
            data,
            args.epochs,
            args.lr,
            args.batch_size,
            generator,
            f"baseline {tag(ratio)}%",
        )
        seconds = time.perf_counter() - began
        run.save(model, f"baseline_{tag(ratio)}", history)
        rows.append(classifier_row(model, data, "supervised", ratio, best, seconds))
    data = run.data(1.0)
    row = classifier_row(
        run.classifier("baseline_100"), data, "supervised", 1.0, None, None
    )
    row["source"] = "Lab 1 baseline (same recipe, 200 epochs, 40,000 labels)"
    if (round(row["val_accuracy"], 4), round(row["test_accuracy"], 4)) != (
        BASELINE_VALIDATION,
        BASELINE_TEST,
    ):
        raise RuntimeError("The Lab 1 baseline does not reproduce its accuracy.")
    rows.append(row)
    run.finish("exercise0", rows)


def exercise0_full(run):
    """Retrain the 100% model with the same recipe instead of reusing Lab 1's."""
    args, data = run.args, run.data(1.0)
    generator, _ = run.start()
    model = ConvNet().cuda()
    began = time.perf_counter()
    history, best = classification.train_supervised(
        model, data, args.epochs, args.lr, args.batch_size, generator, "baseline 100%"
    )
    seconds = time.perf_counter() - began
    run.save(model, "baseline_100_retrained", history)
    row = classifier_row(model, data, "supervised", 1.0, best, seconds)
    row["source"] = "retrained in Lab 3 (Lab 1 recipe, 200 epochs, 40,000 labels)"
    lab1 = classifier_row(
        run.classifier("baseline_100"), data, "supervised", 1.0, None, None
    )
    lab1["source"] = "Lab 1 baseline (reference)"
    run.finish("exercise0_full", [row, lab1])


"""
Exercise 1: semi-supervised learning with MixMatch
Implement the MixMatch method as illustrated in the course. As a reminder, you must create a batch composed of (1)
labelled data, (2) unlabelled data with pseudo-labels. To generate the pseudo-labels of a given image, you must apply
data augmentation to generate K different images, do the K forward passes of the network to get their labels, and
average their labels. Then, you produce an augmented image using the MixUp algorithm between labelled data and
pseudo-labelled data. The lambda parameters should be high enough so that the generated samples are closer to the
labelled data.

As a starter, try K = 5 and lambda uniformly sampled between 0.7 and 0.95.

Warning: When doing the training, be sure to only back-propagate the loss on the network after the MixUp. More
precisely, the generated pseudo-labels should be used as fixed labels, so no gradient should be generated for the K
forward passes.

[Question 1] Run the MixMatch algorithm for the 2 previous configurations, and draw the accuracy / retained label ratio
curve. How does it compare to the baseline? Which model would you keep and why?
"""


def exercise1(run):
    rows = []
    for ratio in RATIOS:
        data = run.data(ratio)
        for control in (False, True):
            name = f"{'mixup_control' if control else 'mixmatch'}_{tag(ratio)}"
            generator, _ = run.start()
            model = run.classifier(f"baseline_{tag(ratio)}")
            began = time.perf_counter()
            history, best = classification.train_mixmatch(
                model, data, run.args, generator, name, control
            )
            seconds = time.perf_counter() - began
            run.save(model, name, history)
            rows.append(
                classifier_row(
                    model, data, name.rsplit("_", 1)[0], ratio, best, seconds
                )
            )
    run.finish("exercise1", rows)


"""
Exercise 2: distance-based learning
Modify the architecture of the previous model by removing the classification part. Add a linear layer with 512 output
dimension and an L2 normalization.

To train a distance-based network, you can use the files provided alongside this exercise:

Contrastive loss is implemented using either cosine similarity (i.e., dot product). The loss expect a batch of size
N x 512 and labels of size N x 1 (works also with N). Default margins are 0.8 for the positive pairs, and 0.5 for the
negative pairs.
A M-N Sampler that generate batches composed of M classes and N samples per class.
You can use the number of active pairs as a batch metric (see active_pairs in metrics.py) to check if the training is
going well
recall_at is a metric to evaluate performances of the learned embedding on the validation set.

[Question 1] Pre-train a distance-based network for each configuration, using only the labelled data for the 2
configurations, as well as the full dataset. Using a k-NN classifier (cross-validate the value of K), draw the
accuracy-retained label ratio curve. How does this model compare to a standard classification model?
"""


def embedding_row(model, data, method, ratio, best_epoch, seconds, ks):
    return {
        "method": method,
        "ratio": ratio,
        "labelled": len(data.labelled_idx),
        "best_epoch": best_epoch,
        "train_seconds": seconds,
        **metric_learning.select_k(model, data, ks),
    }


def exercise2(run):
    args, rows = run.args, []
    for ratio in (*RATIOS, 1.0):
        data = run.data(ratio)
        generator, rng = run.start()
        model = EmbeddingNet(run.classifier(f"baseline_{tag(ratio)}")).cuda()
        steps = len(data.labelled_idx) // (args.cls_per_batch * args.sample_per_cls)
        began = time.perf_counter()
        history, best = metric_learning.train_embedding(
            model,
            data,
            args,
            "labelled",
            f"embedding {tag(ratio)}%",
            generator,
            rng,
            args.embedding_epochs,
            args.embedding_lr,
            steps,
        )
        seconds = time.perf_counter() - began
        run.save(model, f"embedding_{tag(ratio)}", history)
        rows.append(
            embedding_row(model, data, "contrastive", ratio, best, seconds, args.knn_k)
        )
    run.finish("exercise2", rows)


def exercise2_scratch(run):
    """Exercise 2 with a randomly initialised network instead of the baseline's
    convolutional layers. Same sampler and loss; an epoch is len(labelled)//256
    steps, so 200 epochs show as many images as the 200-epoch classifier."""
    args, rows = run.args, []
    for ratio in args.scratch_ratios:
        data = run.data(ratio)
        generator, rng = run.start()
        model = EmbeddingNet(ConvNet()).cuda()
        steps = len(data.labelled_idx) // (args.cls_per_batch * args.sample_per_cls)
        began = time.perf_counter()
        history, best = metric_learning.train_embedding(
            model,
            data,
            args,
            "labelled",
            f"embedding scratch {tag(ratio)}%",
            generator,
            rng,
            args.scratch_epochs,
            args.scratch_lr,
            steps,
        )
        seconds = time.perf_counter() - began
        run.save(model, f"embedding_scratch_{tag(ratio)}", history)
        rows.append(
            embedding_row(
                model, data, "contrastive_scratch", ratio, best, seconds, args.knn_k
            )
        )
    run.finish("exercise2_scratch", rows)


"""
Exercise 3: distance-based semi-supervised learning
For each configuration, fine-tune the corresponding pre-trained model by generating pseudo labels for unlabelled
samples. The simplest way is to build another batch_sampler that will select only the "valid" pseudo-labels when a new
epoch starts:

All unlabelled and labelled data are passed through the network to get their corresponding embedding
Only unlabelled samples with a similarity higher than 0.8 with a labelled data are kept for the eppoch
A training step sample from both labelled and unlabelled sets, and do the forward pass and compute the loss on the
concatenation of both.
[Question 1] Train the model for the 2 configurations, and draw the accuracy / retained label ratio curve. How does it
compare to the baseline and the MixMatch approaches? Which model would you keep and why?
"""


def fine_tune_embeddings(run, exercise, modes):
    """Fine-tune each Exercise 2 embedding; every mode uses the same step budget."""
    args, rows = run.args, []
    for ratio in RATIOS:
        data = run.data(ratio)
        steps = (len(data.labelled_idx) + len(data.unlabelled_idx)) // (
            args.cls_per_batch * args.sample_per_cls
        )
        for mode, method in modes:
            name = f"{method}_{tag(ratio)}"
            generator, rng = run.start()
            model = run.embedding(f"embedding_{tag(ratio)}")
            began = time.perf_counter()
            history, best = metric_learning.train_embedding(
                model,
                data,
                args,
                mode,
                name,
                generator,
                rng,
                args.ssl_epochs,
                args.ssl_lr,
                steps,
            )
            seconds = time.perf_counter() - began
            run.save(model, name, history)
            row = embedding_row(model, data, method, ratio, best, seconds, args.knn_k)
            if mode != "labelled":
                last = history[-1]
                row.update(
                    final_kept=last["kept"],
                    final_pseudo_label_accuracy=last["pseudo_label_accuracy"],
                )
            rows.append(row)
    run.finish(exercise, rows)


def exercise3(run):
    fine_tune_embeddings(
        run,
        "exercise3",
        [("nearest", "nearest_pseudo"), ("labelled", "labelled_control")],
    )


"""
Bonus Exercise: clustering-based approach
Instead of only relying on the closest labelled, we will compute pseudo-labels for each unlabelled sample at the
beginning of an epoch using a clustering method. Use a K-means algorithm to produce the pseudo-labels.

[Question 1] Using K=100 as the number of clusters, train a model for the 2 configurations. How does it compare to the
previous methods?
"""


def bonus(run):
    fine_tune_embeddings(run, "bonus", [("kmeans", "kmeans_pseudo")])


EXERCISES = {
    "0": exercise0,
    "0-full": exercise0_full,
    "1": exercise1,
    "2": exercise2,
    "2-scratch": exercise2_scratch,
    "3": exercise3,
    "bonus": bonus,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="CIFAR100 semi-supervised exercises 0-3"
    )
    parser.add_argument("--exercise", choices=("all", *EXERCISES), default="all")
    parser.add_argument("--output-dir", default=str(LAB3 / "artifacts"))
    parser.add_argument("--data-dir", default=str(LAB1 / "data"))
    parser.add_argument(
        "--split", default=str(LAB1 / "artifacts/baseline/train_val_split.pt")
    )
    parser.add_argument(
        "--baseline", default=str(LAB1 / "artifacts/baseline/best_model_params.pt")
    )
    parser.add_argument(
        "--subset-dir", default=None, help="default: <output-dir>/subsets"
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--mixmatch-epochs", type=int, default=100)
    parser.add_argument("--mixmatch-lr", type=float, default=0.01)
    parser.add_argument("--mixmatch-k", type=int, default=5)
    parser.add_argument("--mixmatch-temperature", type=float, default=1.0)
    parser.add_argument("--lambda-min", type=float, default=0.7)
    parser.add_argument("--lambda-max", type=float, default=0.95)
    parser.add_argument("--cls-per-batch", type=int, default=32)
    parser.add_argument("--sample-per-cls", type=int, default=8)
    parser.add_argument("--embedding-epochs", type=int, default=100)
    parser.add_argument("--embedding-lr", type=float, default=0.01)
    parser.add_argument("--scratch-epochs", type=int, default=200)
    parser.add_argument("--scratch-lr", type=float, default=0.1)
    parser.add_argument(
        "--scratch-ratios", type=float, nargs="+", default=[0.25, 0.5, 1.0]
    )
    parser.add_argument("--ssl-epochs", type=int, default=30)
    parser.add_argument("--ssl-lr", type=float, default=0.005)
    parser.add_argument("--pseudo-per-cls", type=int, default=4)
    parser.add_argument("--pseudo-threshold", type=float, default=0.8)
    parser.add_argument("--kmeans-clusters", type=int, default=100)
    parser.add_argument("--kmeans-iterations", type=int, default=50)
    parser.add_argument(
        "--knn-k", type=int, nargs="+", default=[1, 3, 5, 7, 10, 15, 20, 30, 50]
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Lab 3 keeps the data on the GPU; CUDA is required.")
    return args


def write_config(args, output_dir, exercises):
    sources = [
        LAB3 / "semi_supervised.py",
        LAB3 / "dataset.py",
        LAB3 / "losses.py",
        LAB3 / "metrics.py",
        *sorted((LAB3 / "src").glob("*.py")),
    ]
    write_json(
        output_dir / f"config_{'_'.join(exercises)}.json",
        {
            **vars(args),
            "exercises": exercises,
            "environment": environment_info(),
            "baseline_sha256": file_sha256(args.baseline),
            "split_sha256": file_sha256(args.split),
            "lab3_source_sha256": {
                str(path.relative_to(LAB3)): file_sha256(path) for path in sources
            },
            "selection": "validation (Lab 1 split) selects epochs and k; test is reported only",
            "determinism": "Lab 1 seed_everything before every run",
        },
    )


def main():
    args = parse_args()
    run = Runner(args)
    exercises = list(EXERCISES) if args.exercise == "all" else [args.exercise]
    write_config(args, run.output, exercises)
    for name in exercises:
        began = time.perf_counter()
        EXERCISES[name](run)
        print(
            f"Exercise {name} done in {time.perf_counter() - began:.0f} s", flush=True
        )


if __name__ == "__main__":
    main()
