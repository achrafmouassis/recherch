"""Evaluate fixed-budget review policies with a frozen AnomalyDINO detector."""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.backbones import get_model
from src.post_eval import mean_top1p
from src.utils import limit_cpu_threads

SEED = 15027
CALIBRATION_SIZE = 40
BANK_COUNT = 5
BANK_IMAGES = 16
BUDGETS = (5, 10, 20)
RANDOM_TRIALS = 100
CATEGORIES = ("bottle", "cable", "screw")
HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", nargs="+", choices=CATEGORIES, default=["bottle"])
    parser.add_argument("--data-root", type=Path, default=HERE.parent / "data/mvtec_anomaly_detection")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the results.")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cpu", help="PyTorch device for DINOv2. FAISS runs on CPU.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1 or args.seed < 0:
        parser.error("--repeats and --threads must be positive, and --seed nonnegative")
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.objects = list(dict.fromkeys(args.objects))
    return args


def load_paths(root, seed):
    normal_paths = sorted((root / "train/good").glob("*.png"))
    test_paths = sorted((root / "test").glob("*/*.png"))
    required = CALIBRATION_SIZE + BANK_COUNT * BANK_IMAGES
    if len(normal_paths) < required or not test_paths:
        raise ValueError(f"Incomplete MVTec AD category: {root}. Need {required} normal training images and a test set.")
    # Assign IDs in shuffled order so adjacent IDs do not encode defect folders.
    ids = np.random.default_rng(seed).permutation(len(test_paths))
    return normal_paths, [test_paths[i] for i in ids]


def extract_tokens(model, paths, device, description):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    tokens = []
    for path in tqdm(paths, desc=description, unit="image"):
        with Image.open(path) as image:
            tensor, _ = model.prepare_image(image.convert("RGB"))
        tokens.append(model.extract_features(tensor))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    features = np.ascontiguousarray(tokens, dtype=np.float32)
    # The frozen 224 x 224 DINOv2 grid has the same shape on these three categories.
    faiss.normalize_L2(features.reshape(-1, features.shape[-1]))
    return features, time.perf_counter() - start


def score_images(index, tokens):
    n_images, n_patches, dimension = tokens.shape
    distances, _ = index.search(tokens.reshape(-1, dimension), 1)
    cosine_distances = distances.reshape(n_images, n_patches) / 2
    return np.array([mean_top1p(distances) for distances in cosine_distances], dtype=np.float64)


def score_banks(normal, test, calibration_indices, bank_indices):
    calibration = normal[calibration_indices]
    scores, calibration_scores, build_times, search_times = [], [], [], []
    for members in bank_indices:
        start = time.perf_counter()
        vectors = normal[members].reshape(-1, normal.shape[-1])
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        build_times.append(time.perf_counter() - start)
        calibration_scores.append(score_images(index, calibration))
        start = time.perf_counter()
        scores.append(score_images(index, test))
        search_times.append(time.perf_counter() - start)
    return np.column_stack(scores), np.column_stack(calibration_scores), build_times, search_times


def rank_review(scores, thresholds, rng):
    tie_order = rng.permutation(len(scores))
    start = time.perf_counter()
    margin = np.abs(scores[:, 0] - thresholds[0])
    near = np.lexsort((tie_order, margin))
    margin_time = time.perf_counter() - start
    start = time.perf_counter()
    # Measure vote and disagreement computation with the ranking.
    votes = scores > thresholds
    positive_votes = votes.sum(axis=1)
    disagreement = np.minimum(positive_votes, votes.shape[1] - positive_votes)
    split = np.lexsort((tie_order, -disagreement))
    disagreement_time = time.perf_counter() - start
    random = [rng.permutation(len(scores)) for _ in range(RANDOM_TRIALS)]
    return votes[:, 0], disagreement, near, split, random, margin_time, disagreement_time


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics(category, repetition, percent, policy, trial, reviewed, initial, labels):
    predicted = initial.copy()
    predicted[reviewed] = labels[reviewed]
    missed = int(np.count_nonzero(labels & ~predicted))
    false_rejects = int(np.count_nonzero(~labels & predicted))
    corrected = int(np.count_nonzero(initial[reviewed] != labels[reviewed]))
    return {
        "category": category, "repetition": repetition, "budget_percent": percent,
        "policy": policy, "trial": trial, "reviewed": len(reviewed),
        "missed_defects": missed, "false_rejects": false_rejects,
        "missed_defect_rate": missed / int(labels.sum()),
        "false_reject_rate": false_rejects / int((~labels).sum()),
        "errors_corrected": corrected,
        "errors_per_review": corrected / len(reviewed) if len(reviewed) else None,
    }


def run_category(model, args, category, paths, device, output):
    normal_paths, test_paths = paths
    normal, normal_seconds = extract_tokens(model, normal_paths, device, f"{category} train")
    test, test_seconds = extract_tokens(model, test_paths, device, f"{category} test")
    ids = [f"{category}-{i:04d}" for i in range(len(test))]
    root = args.data_root / category
    score_columns = [f"bank_{i}_score" for i in range(BANK_COUNT)]
    rows, comparisons = [], []
    output.mkdir()
    write_json(output / "extraction.json", {
        "train_seconds": normal_seconds, "test_seconds": test_seconds,
        "train_token_bytes": normal.nbytes, "test_token_bytes": test.nbytes,
    })
    for repetition in range(args.repeats):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, CATEGORIES.index(category), repetition]))
        draws = rng.permutation(len(normal_paths))
        calibration_indices = draws[:CALIBRATION_SIZE]
        bank_indices = draws[CALIBRATION_SIZE:CALIBRATION_SIZE + BANK_COUNT * BANK_IMAGES].reshape(BANK_COUNT, BANK_IMAGES)
        scores, calibration, builds, searches = score_banks(normal, test, calibration_indices, bank_indices)
        thresholds = np.quantile(calibration, 0.95, axis=0, method="higher")
        initial, disagreement, near, split, random, margin_time, disagreement_time = rank_review(scores, thresholds, rng)

        run = output / f"repeat_{repetition:02d}"
        run.mkdir()
        write_json(run / "setup.json", {
            "reference_files": [[normal_paths[i].relative_to(root).as_posix() for i in bank] for bank in bank_indices],
            "calibration_files": [normal_paths[i].relative_to(root).as_posix() for i in calibration_indices],
            "thresholds": thresholds.tolist(), "decision_bank": 0,
            "bank_build_seconds": builds, "test_search_and_aggregation_seconds": searches,
            "proximity_ranking_seconds": margin_time, "disagreement_ranking_seconds": disagreement_time,
            "disagreement_counts": np.bincount(disagreement, minlength=3).tolist(),
        })
        write_csv(run / "calibration_scores.csv", score_columns, calibration)
        write_csv(run / "test_scores.csv", ["image_id", *score_columns, "initial_decision", "disagreement"],
                  ((identifier, *scores[i], int(initial[i]), int(disagreement[i])) for i, identifier in enumerate(ids)))

        selections = [(0, "no_review", 0, np.empty(0, dtype=int))]
        for percent in BUDGETS:
            budget = math.ceil(percent * len(test) / 100)
            selections.extend([(percent, "proximity", 0, near[:budget]), (percent, "disagreement", 0, split[:budget])])
            selections.extend((percent, "random", i, order[:budget]) for i, order in enumerate(random))
        write_csv(run / "review_selections.csv", ["budget_percent", "policy", "trial", "review_rank", "image_id"],
                  ((pct, policy, trial, rank, ids[i]) for pct, policy, trial, chosen in selections
                   for rank, i in enumerate(chosen, 1)))

        # Ground truth is introduced only after every review list has been saved.
        labels = np.array([path.parent.name != "good" for path in test_paths], dtype=bool)
        if not labels.any() or labels.all():
            raise ValueError(f"Both test classes are required for {category}")
        for percent, policy, trial, reviewed in selections:
            rows.append(metrics(category, repetition, percent, policy, trial, reviewed, initial, labels))
        deterministic = {(row["budget_percent"], row["policy"]): row
                         for row in rows[-len(selections):] if row["policy"] != "random"}
        for percent in BUDGETS:
            budget = math.ceil(percent * len(test) / 100)
            proximity = deterministic[percent, "proximity"]
            bank_split = deterministic[percent, "disagreement"]
            comparisons.append({
                "category": category, "repetition": repetition, "budget_percent": percent,
                "delta_errors_per_review": bank_split["errors_per_review"] - proximity["errors_per_review"],
                "delta_missed_defects": bank_split["missed_defects"] - proximity["missed_defects"],
                "delta_false_rejects": bank_split["false_rejects"] - proximity["false_rejects"],
                "review_overlap": len(set(near[:budget]) & set(split[:budget])) / budget,
            })
        print(f"{category}: completed {repetition + 1}/{args.repeats} repetitions", flush=True)
    write_csv(output / "test_labels.csv", ["image_id", "label", "relative_path"],
              ((identifier, int(label), path.relative_to(root).as_posix())
               for identifier, label, path in zip(ids, labels, test_paths)))
    return rows, comparisons


def summarize_pairs(pairs, categories):
    summary = {}
    fields = ("delta_errors_per_review", "delta_missed_defects", "delta_false_rejects", "review_overlap")
    for budget in BUDGETS:
        by_category = {}
        for category in categories:
            matches = [row for row in pairs if row["budget_percent"] == budget and row["category"] == category]
            by_category[category] = {}
            for field in fields:
                values = [row[field] for row in matches]
                by_category[category][field] = {
                    "mean": float(np.mean(values)),
                    "sd_across_reference_draws": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                }
        summary[str(budget)] = {
            "by_category": by_category,
            "macro_mean": {
                field: float(np.mean([values[field]["mean"] for values in by_category.values()]))
                for field in fields
            },
        }
    return summary


def main():
    args = parse_args()
    device = torch.device(args.device)
    limit_cpu_threads(args.threads)
    paths = {
        category: load_paths(args.data_root / category, args.seed + CATEGORIES.index(category))
        for category in args.objects
    }
    model = get_model("dinov2_vits14", device, smaller_edge_size=224)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only completed results so a failed run can be retried with the same command.
    with TemporaryDirectory(prefix="g15-review-", dir=args.output.parent) as temp:
        output = Path(temp) / "results"
        output.mkdir()
        write_json(output / "experiment.json", {
            "objects": args.objects, "repetitions": args.repeats, "base_seed": args.seed,
            "detector": "dinov2_vits14", "resolution": 224, "device": str(device),
            "calibration_size": CALIBRATION_SIZE, "banks": BANK_COUNT, "images_per_bank": BANK_IMAGES,
            "review_budgets_percent": BUDGETS, "random_trials": RANDOM_TRIALS,
            "threads": args.threads, "torch": str(torch.__version__),
            "faiss": faiss.__version__, "numpy": np.__version__,
        })
        all_rows, all_pairs = [], []
        for category, images in paths.items():
            rows, pairs = run_category(model, args, category, images, device, output / category)
            all_rows.extend(rows)
            all_pairs.extend(pairs)
        for name, rows in [("review_metrics.csv", all_rows), ("paired_comparison.csv", all_pairs)]:
            write_csv(output / name, rows[0].keys(), (row.values() for row in rows))
        write_json(output / "summary.json", summarize_pairs(all_pairs, args.objects))
        output.rename(args.output)
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
