#!/usr/bin/env python3

"""
Split images from ExtraDataset into a binary dataset while PRESERVING any
existing Train/Test split found under Dataset/ExtraDataset.

What this script can do (choose one scenario):
1) Preserve existing Train/Test as-is (default)
   - Use when ExtraDataset already has Train/ and Test/ and you want to keep
     Test fully unseen and unchanged.
   - Command:
       python3 split_extra_dataset_preserve_test_train.py

2) Enforce an overall 80:20 ratio by trimming TEST only (keep all Train)
   - Useful when Train is larger than desired and you prefer reducing Test if
     possible. If Test is too small to reach the target, nothing is trimmed.
   - Command:
       python3 split_extra_dataset_preserve_test_train.py --enforce-ratio

3) Enforce an overall 80:20 ratio by trimming TRAIN only (keep all Test)
   - Use this when you must keep Test fully unchanged and are OK to downsample
     Train proportionally by category to reach the target ratio.
   - Command:
       python3 split_extra_dataset_preserve_test_train.py --enforce-ratio-train-trim

4) No nested Train/Test present → create a fresh split
   - If ExtraDataset does NOT contain Train/ and Test/, the script performs a
     per-category split using --train-ratio (default 0.8).
   - Command examples:
       python3 split_extra_dataset_preserve_test_train.py
       python3 split_extra_dataset_preserve_test_train.py --train-ratio 0.75

Notes:
- Categories: NotSuspicious = only class folders like Normal_Videos; otherwise Suspicious.
- Output: Dataset/BinaryDataset/Train|Test/{Suspicious, NotSuspicious}.
- Filenames are flattened and prefixed with their source class; name collisions are avoided.
- Deterministic: operations are reproducible via a fixed random seed.
- Single-pool mode splits at the file level; if frames from the same video exist,
  consider a group-aware split to avoid leakage across Train/Test.

Quick usage reference:
  python3 split_extra_dataset_preserve_test_train.py                    # preserve split
  python3 split_extra_dataset_preserve_test_train.py --dry-run          # preview only
  python3 split_extra_dataset_preserve_test_train.py --enforce-ratio    # keep Train, trim Test
  python3 split_extra_dataset_preserve_test_train.py --enforce-ratio-train-trim  # keep Test, trim Train
  python3 split_extra_dataset_preserve_test_train.py --train-ratio 0.8  # used only if no Train/Test exists
  python3 split_extra_dataset_preserve_test_train.py --only-test        # copy only Test into output; do not touch Train
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from shutil import copy2
from typing import Dict, List, Tuple, Optional


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}
RANDOM_SEED = 42


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def normalize_for_compare(name: str) -> str:
    # Keep alphanumerics only and lowercase to normalize folder names for comparison
    return re.sub(r"[^0-9a-zA-Z]+", "", name).lower()


def determine_category_from_class_dir(class_dir_name: str) -> str:
    normalized = normalize_for_compare(class_dir_name)
    # Treat only Normal_Videos (robust to minor naming differences) as NotSuspicious
    if normalized in {"normalvideos", "normal", "normalvideo"}:
        return "NotSuspicious"
    return "Suspicious"


def _scan_class_dir_into(bucket: Dict[str, List[Tuple[Path, str]]], class_dir: Path) -> None:
    class_name = class_dir.name
    category = determine_category_from_class_dir(class_name)
    for path in class_dir.rglob("*"):
        if is_image_file(path):
            bucket[category].append((path, class_name))


def collect_separate_train_test(
    extra_dir: Path,
) -> Tuple[bool, Dict[str, List[Tuple[Path, str]]], Optional[Dict[str, List[Tuple[Path, str]]]]]:
    """Collect images, optionally returning separate train/test buckets.

    Returns:
      (has_nested_split, train_bucket, test_bucket_or_none)
    """
    if not extra_dir.exists():
        raise FileNotFoundError(f"ExtraDataset not found: {extra_dir}")

    train_bucket: Dict[str, List[Tuple[Path, str]]] = {"Suspicious": [], "NotSuspicious": []}
    test_bucket: Dict[str, List[Tuple[Path, str]]] = {"Suspicious": [], "NotSuspicious": []}

    train_dir = extra_dir / "Train"
    test_dir = extra_dir / "Test"

    # Case: Nested Train/Test present → keep them separate
    if train_dir.is_dir() or test_dir.is_dir():
        if train_dir.is_dir():
            for class_dir in sorted(train_dir.iterdir()):
                if class_dir.is_dir():
                    _scan_class_dir_into(train_bucket, class_dir)
        if test_dir.is_dir():
            for class_dir in sorted(test_dir.iterdir()):
                if class_dir.is_dir():
                    _scan_class_dir_into(test_bucket, class_dir)
        return True, train_bucket, test_bucket

    # Case: Classes directly under extra_dir → single pool
    single_pool: Dict[str, List[Tuple[Path, str]]] = {"Suspicious": [], "NotSuspicious": []}
    for entry in sorted(extra_dir.iterdir()):
        if entry.is_dir():
            _scan_class_dir_into(single_pool, entry)
    return False, single_pool, None


def split_train_test(items: List[Tuple[Path, str]], train_ratio: float) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1 (exclusive)")
    num_total = len(items)
    num_train = int(num_total * train_ratio)
    return items[:num_train], items[num_train:]


def ensure_output_dirs(root_train: Path, root_test: Path) -> None:
    for base in (root_train, root_test):
        (base / "Suspicious").mkdir(parents=True, exist_ok=True)
        (base / "NotSuspicious").mkdir(parents=True, exist_ok=True)


def sanitize_filename(name: str) -> str:
    # Replace spaces and disallowed characters; keep it safe for most file systems
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^0-9a-zA-Z._-]", "", name)
    return name


def build_unique_target(target_dir: Path, class_name: str, src_file: Path) -> Path:
    """Create a unique flattened filename under target_dir with class prefix.

    Example: Shoplifting__frame_1.jpg; if exists, append _1, _2, ...
    """
    base_name = f"{sanitize_filename(class_name)}__{sanitize_filename(src_file.stem)}"
    candidate = target_dir / f"{base_name}{src_file.suffix.lower()}"
    counter = 1
    while candidate.exists():
        candidate = target_dir / f"{base_name}_{counter}{src_file.suffix.lower()}"
        counter += 1
    return candidate


def copy_files(file_tuples: List[Tuple[Path, str]], dest_category_dir: Path, dry_run: bool) -> int:
    count = 0
    for src, class_name in file_tuples:
        dest_path = build_unique_target(dest_category_dir, class_name, src)
        if dry_run:
            count += 1
            continue
        dest_category_dir.mkdir(parents=True, exist_ok=True)
        copy2(src, dest_path)
        count += 1
    return count


def _fmt(n: int) -> str:
    return f"{n:,}"


def print_nested_metrics(
    orig_train: Dict[str, int],
    orig_test: Dict[str, int],
    final_train: Dict[str, int],
    final_test: Dict[str, int],
    desired_ratio: Optional[float],
    achieved_ratio: float,
    target_test_total: Optional[int] = None,
    target_train_total: Optional[int] = None,
    notes: Optional[str] = None,
) -> None:
    categories = ("NotSuspicious", "Suspicious")
    print("")
    print("=== Detailed Metrics (Preserve Nested Train/Test) ===")
    if notes:
        print(f"Note: {notes}")
    # Header
    header = (
        "Split        Category           Before         After          Delta"
    )
    print(header)
    print("-" * len(header))

    def row(split: str, cat: str, before: int, after: int) -> None:
        delta = after - before
        delta_str = f"{delta:+,}"
        print(
            f"{split:<12} {cat:<18} {_fmt(before):>10}   {_fmt(after):>10}   {delta_str:>8}"
        )

    # Train rows
    train_before_total = 0
    train_after_total = 0
    for cat in categories:
        b = int(orig_train.get(cat, 0))
        a = int(final_train.get(cat, 0))
        train_before_total += b
        train_after_total += a
        row("Train", cat, b, a)
    row("Train", "Total", train_before_total, train_after_total)

    # Test rows
    test_before_total = 0
    test_after_total = 0
    for cat in categories:
        b = int(orig_test.get(cat, 0))
        a = int(final_test.get(cat, 0))
        test_before_total += b
        test_after_total += a
        row("Test", cat, b, a)
    row("Test", "Total", test_before_total, test_after_total)

    total_before = train_before_total + test_before_total
    total_after = train_after_total + test_after_total
    print("-")
    print(f"Overall before total: {_fmt(total_before)}")
    print(f"Overall after total : {_fmt(total_after)}")
    if desired_ratio is not None:
        print(f"Desired train proportion: {desired_ratio:.3f}")
    print(f"Achieved train proportion: {achieved_ratio:.3f}")
    if target_test_total is not None:
        print(f"Target Test size to reach desired ratio: {_fmt(target_test_total)}")
        reduced = test_before_total - test_after_total
        print(f"Actual Test size after trimming: {_fmt(test_after_total)} (reduced by {_fmt(reduced)})")
        # Per-category reductions
        for cat in categories:
            red_cat = int(orig_test.get(cat, 0)) - int(final_test.get(cat, 0))
            print(f"  Reduced Test {cat}: {_fmt(red_cat)}")
    if target_train_total is not None:
        print(f"Target Train size to reach desired ratio: {_fmt(target_train_total)}")
        reduced_tr = train_before_total - train_after_total
        print(f"Actual Train size after trimming: {_fmt(train_after_total)} (reduced by {_fmt(reduced_tr)})")
        for cat in categories:
            red_cat_tr = int(orig_train.get(cat, 0)) - int(final_train.get(cat, 0))
            print(f"  Reduced Train {cat}: {_fmt(red_cat_tr)}")


def print_single_pool_metrics(
    pool_counts: Dict[str, int],
    final_train: Dict[str, int],
    final_test: Dict[str, int],
    desired_ratio: float,
    achieved_ratio: float,
) -> None:
    categories = ("NotSuspicious", "Suspicious")
    print("")
    print("=== Detailed Metrics (Single-Pool Split) ===")
    header = "Category           Pool Count     Train After    Test After"
    print(header)
    print("-" * len(header))

    pool_total = 0
    train_total = 0
    test_total = 0
    for cat in categories:
        pool_n = int(pool_counts.get(cat, 0))
        tr_n = int(final_train.get(cat, 0))
        te_n = int(final_test.get(cat, 0))
        pool_total += pool_n
        train_total += tr_n
        test_total += te_n
        print(f"{cat:<18} {_fmt(pool_n):>10}     {_fmt(tr_n):>10}     {_fmt(te_n):>10}")

    print("-" * len(header))
    print(f"{'Total':<18} {_fmt(pool_total):>10}     {_fmt(train_total):>10}     {_fmt(test_total):>10}")
    print(f"Desired train proportion: {desired_ratio:.3f}")
    print(f"Achieved train proportion: {achieved_ratio:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split ExtraDataset into Train/Test with Suspicious/NotSuspicious categories, "
            "PRESERVING existing Train/Test if present."
        )
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help=(
            "Portion for Train when ExtraDataset lacks Train/Test (default: 0.8). "
            "Ignored if Train/Test folders are present."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Show planned actions without copying any files")
    parser.add_argument(
        "--only-test",
        action="store_true",
        help=(
            "Copy only the Test split into Dataset/BinaryDataset/Test and leave "
            "Dataset/BinaryDataset/Train completely untouched."
        ),
    )
    parser.add_argument(
        "--enforce-ratio",
        action="store_true",
        help=(
            "When Train/Test exist, keep ALL Train items and TRIM ONLY Test to achieve the given --train-ratio "
            "(deterministic). If Test is too small to reach the target ratio, leaves it unchanged."
        ),
    )
    parser.add_argument(
        "--enforce-ratio-train-trim",
        action="store_true",
        help=(
            "When Train/Test exist, trim TRAIN (not Test) to achieve the given --train-ratio. "
            "This keeps Test fully unseen and adjusts Train downwards proportionally by category."
        ),
    )
    args = parser.parse_args()

    if args.only_test and args.enforce_ratio_train_trim:
        raise SystemExit("Error: --only-test cannot be combined with --enforce-ratio-train-trim")

    dataset_root = Path(__file__).resolve().parent
    extra_dir = dataset_root / "ExtraDataset"
    train_root = dataset_root / "BinaryDataset/Train"
    test_root = dataset_root / "BinaryDataset/Test"

    random.seed(RANDOM_SEED)
    if args.only_test:
        # Ensure only Test directories exist; do not create or modify Train dirs
        (test_root / "Suspicious").mkdir(parents=True, exist_ok=True)
        (test_root / "NotSuspicious").mkdir(parents=True, exist_ok=True)
    else:
        ensure_output_dirs(train_root, test_root)

    has_nested, train_bucket_or_pool, test_bucket = collect_separate_train_test(extra_dir)

    # If Train/Test exist, optionally enforce ratio by trimming only Test
    if has_nested:
        # Compute initial counts
        initial_train_counts = {c: len(train_bucket_or_pool.get(c, [])) for c in ("NotSuspicious", "Suspicious")}
        initial_test_counts = {c: len(test_bucket.get(c, [])) for c in ("NotSuspicious", "Suspicious")}
        total_train_initial = sum(initial_train_counts.values())
        total_test_initial = sum(initial_test_counts.values())

        # If not enforcing ratio (neither flag), copy as-is
        if not args.enforce_ratio and not args.enforce_ratio_train_trim:
            train_counts = {}
            test_counts = {}
            for category in ("NotSuspicious", "Suspicious"):
                train_items = train_bucket_or_pool.get(category, [])
                test_items = test_bucket.get(category, []) if test_bucket is not None else []

                train_dest = train_root / category
                test_dest = test_root / category

                train_copied = 0 if args.only_test else copy_files(train_items, train_dest, args.dry_run)
                test_copied = copy_files(test_items, test_dest, args.dry_run)

                train_counts[category] = train_copied
                test_counts[category] = test_copied

            total_train = sum(train_counts.values())
            total_test = sum(test_counts.values())
            total_all = total_train + total_test

            if args.only_test:
                print("Copied only Test split (Train untouched)" + (" (dry-run)" if args.dry_run else "") + ":")
                print(
                    f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                    f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
                )
            else:
                print("Preserved existing Train/Test split" + (" (dry-run)" if args.dry_run else "") + ":")
                print(
                    f"  Train -> NotSuspicious: {train_counts.get('NotSuspicious', 0)}, "
                    f"Suspicious: {train_counts.get('Suspicious', 0)}, Total: {total_train}"
                )
                print(
                    f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                    f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
                )
                if total_all > 0:
                    achieved_train_ratio = total_train / total_all
                    print(f"  Train proportion of total: {achieved_train_ratio:.3f} (source-defined)")
                print_nested_metrics(
                    orig_train=initial_train_counts,
                    orig_test=initial_test_counts,
                    final_train={"NotSuspicious": train_counts.get("NotSuspicious", 0), "Suspicious": train_counts.get("Suspicious", 0)},
                    final_test={"NotSuspicious": test_counts.get("NotSuspicious", 0), "Suspicious": test_counts.get("Suspicious", 0)},
                    desired_ratio=None,
                    achieved_ratio=(total_train / total_all if total_all > 0 else 0.0),
                    target_test_total=None,
                    notes="No trimming; preserved source distribution.",
                )
            return

        # Enforce ratio: choose Test-trim (default) or Train-trim
        desired_ratio = args.train_ratio
        # Target test size to achieve desired ratio (when trimming Test only): Tt = Tr * (1 - r) / r
        target_test_total = int(total_train_initial * (1.0 - desired_ratio) / desired_ratio)
        # Target train size to achieve desired ratio (when trimming Train only): Tr = Tt * r / (1 - r)
        target_train_total = int(total_test_initial * desired_ratio / (1.0 - desired_ratio)) if desired_ratio < 1.0 else total_train_initial

        if args.enforce_ratio and not args.enforce_ratio_train_trim and target_test_total >= total_test_initial:
            # Cannot enlarge test; leave unchanged
            train_counts = {}
            test_counts = {}
            for category in ("NotSuspicious", "Suspicious"):
                train_items = train_bucket_or_pool.get(category, [])
                test_items = test_bucket.get(category, []) if test_bucket is not None else []

                train_dest = train_root / category
                test_dest = test_root / category

                train_copied = 0 if args.only_test else copy_files(train_items, train_dest, args.dry_run)
                test_copied = copy_files(test_items, test_dest, args.dry_run)

                train_counts[category] = train_copied
                test_counts[category] = test_copied

            total_train = sum(train_counts.values())
            total_test = sum(test_counts.values())
            total_all = total_train + total_test

            if args.only_test:
                print("Test preserved (too small to reach target); Train untouched" + (" (dry-run)" if args.dry_run else "") + ":")
                print(
                    f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                    f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
                )
            else:
                print("Preserved Train/Test; test too small to reach target ratio" + (" (dry-run)" if args.dry_run else "") + ":")
                print(
                    f"  Train -> NotSuspicious: {train_counts.get('NotSuspicious', 0)}, "
                    f"Suspicious: {train_counts.get('Suspicious', 0)}, Total: {total_train}"
                )
                print(
                    f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                    f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
                )
                if total_all > 0:
                    achieved_train_ratio = total_train / total_all
                    print(f"  Achieved train proportion: {achieved_train_ratio:.3f} (unchanged; insufficient test size)")
                print_nested_metrics(
                    orig_train=initial_train_counts,
                    orig_test=initial_test_counts,
                    final_train={"NotSuspicious": train_counts.get("NotSuspicious", 0), "Suspicious": train_counts.get("Suspicious", 0)},
                    final_test={"NotSuspicious": test_counts.get("NotSuspicious", 0), "Suspicious": test_counts.get("Suspicious", 0)},
                    desired_ratio=desired_ratio,
                    achieved_ratio=(total_train / total_all if total_all > 0 else 0.0),
                    target_test_total=target_test_total,
                    notes="Test set smaller than target; no trimming applied.",
                )
            return

        if args.enforce_ratio_train_trim:
            # Trim Train proportionally by category
            allocations_tr = {}
            remainders_tr = []  # (fractional_part, category)
            running_sum_tr = 0
            for category in ("NotSuspicious", "Suspicious"):
                current_cat = initial_train_counts.get(category, 0)
                if total_train_initial == 0:
                    expected = 0.0
                else:
                    expected = current_cat * (target_train_total / total_train_initial)
                base = int(expected)
                allocations_tr[category] = base
                running_sum_tr += base
                remainders_tr.append((expected - base, category))

            leftover_tr = target_train_total - running_sum_tr
            if leftover_tr > 0:
                remainders_tr.sort(reverse=True)
                for i in range(leftover_tr):
                    _, cat = remainders_tr[i % len(remainders_tr)]
                    allocations_tr[cat] += 1

            rng = random.Random(RANDOM_SEED)
            train_counts = {}
            test_counts = {}
            for category in ("NotSuspicious", "Suspicious"):
                train_items_full = list(train_bucket_or_pool.get(category, []))
                rng.shuffle(train_items_full)
                keep_n_tr = max(0, min(allocations_tr.get(category, 0), len(train_items_full)))
                train_items = train_items_full[:keep_n_tr]
                test_items = list(test_bucket.get(category, []))

                train_dest = train_root / category
                test_dest = test_root / category

                train_copied = copy_files(train_items, train_dest, args.dry_run)
                test_copied = copy_files(test_items, test_dest, args.dry_run)

                train_counts[category] = train_copied
                test_counts[category] = test_copied

            total_train = sum(train_counts.values())
            total_test = sum(test_counts.values())
            total_all = total_train + total_test

            print("Enforced ratio by trimming Train only" + (" (dry-run)" if args.dry_run else "") + ":")
            print(
                f"  Train -> NotSuspicious: {train_counts.get('NotSuspicious', 0)}, "
                f"Suspicious: {train_counts.get('Suspicious', 0)}, Total: {total_train}"
            )
            print(
                f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
            )
            if total_all > 0:
                achieved_train_ratio = total_train / total_all
                print(f"  Achieved train proportion: {achieved_train_ratio:.3f} (target: {desired_ratio:.3f})")
            print_nested_metrics(
                orig_train=initial_train_counts,
                orig_test=initial_test_counts,
                final_train={"NotSuspicious": train_counts.get("NotSuspicious", 0), "Suspicious": train_counts.get("Suspicious", 0)},
                final_test={"NotSuspicious": test_counts.get("NotSuspicious", 0), "Suspicious": test_counts.get("Suspicious", 0)},
                desired_ratio=desired_ratio,
                achieved_ratio=(total_train / total_all if total_all > 0 else 0.0),
                target_test_total=None,
                target_train_total=target_train_total,
                notes="Trimmed Train proportionally by category to reach target ratio.",
            )
            return

        # Default path: trim Test only
        # Allocate target per category proportionally to current test distribution
        allocations = {}
        remainders = []  # (fractional_part, category)
        running_sum = 0
        for category in ("NotSuspicious", "Suspicious"):
            current_cat = initial_test_counts.get(category, 0)
            if total_test_initial == 0:
                expected = 0.0
            else:
                expected = current_cat * (target_test_total / total_test_initial)
            base = int(expected)
            allocations[category] = base
            running_sum += base
            remainders.append((expected - base, category))

        # Distribute leftover due to rounding
        leftover = target_test_total - running_sum
        if leftover > 0:
            remainders.sort(reverse=True)  # highest fractional first
            for i in range(leftover):
                _, cat = remainders[i % len(remainders)]
                allocations[cat] += 1

        # Prepare trimmed test lists deterministically
        rng = random.Random(RANDOM_SEED)
        train_counts = {}
        test_counts = {}
        for category in ("NotSuspicious", "Suspicious"):
            train_items = list(train_bucket_or_pool.get(category, []))
            test_items_full = list(test_bucket.get(category, []))
            rng.shuffle(test_items_full)
            keep_n = max(0, min(allocations.get(category, 0), len(test_items_full)))
            test_items = test_items_full[:keep_n]

            train_dest = train_root / category
            test_dest = test_root / category

            train_copied = 0 if args.only_test else copy_files(train_items, train_dest, args.dry_run)
            test_copied = copy_files(test_items, test_dest, args.dry_run)

            train_counts[category] = train_copied
            test_counts[category] = test_copied

        total_train = sum(train_counts.values())
        total_test = sum(test_counts.values())
        total_all = total_train + total_test

        if args.only_test:
            print("Enforced ratio by trimming Test only (Train untouched)" + (" (dry-run)" if args.dry_run else "") + ":")
            print(
                f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
            )
        else:
            print("Enforced ratio by trimming Test only" + (" (dry-run)" if args.dry_run else "") + ":")
            print(
                f"  Train -> NotSuspicious: {train_counts.get('NotSuspicious', 0)}, "
                f"Suspicious: {train_counts.get('Suspicious', 0)}, Total: {total_train}"
            )
            print(
                f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
                f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
            )
            if total_all > 0:
                achieved_train_ratio = total_train / total_all
                print(f"  Achieved train proportion: {achieved_train_ratio:.3f} (target: {desired_ratio:.3f})")
            print_nested_metrics(
                orig_train=initial_train_counts,
                orig_test=initial_test_counts,
                final_train={"NotSuspicious": train_counts.get("NotSuspicious", 0), "Suspicious": train_counts.get("Suspicious", 0)},
                final_test={"NotSuspicious": test_counts.get("NotSuspicious", 0), "Suspicious": test_counts.get("Suspicious", 0)},
                desired_ratio=desired_ratio,
                achieved_ratio=(total_train / total_all if total_all > 0 else 0.0),
                target_test_total=target_test_total,
                target_train_total=None,
                notes="Trimmed Test proportionally by category to reach target ratio.",
            )
        return

    # Otherwise, fall back to single-pool 80:20 split (per category)
    # Shuffle within each category for a fair split
    for key in train_bucket_or_pool:
        random.shuffle(train_bucket_or_pool[key])

    train_counts = {}
    test_counts = {}

    for category in ("NotSuspicious", "Suspicious"):
        items = train_bucket_or_pool.get(category, [])
        train_items, test_items = split_train_test(items, args.train_ratio)

        train_dest = train_root / category
        test_dest = test_root / category

        train_copied = 0 if args.only_test else copy_files(train_items, train_dest, args.dry_run)
        test_copied = copy_files(test_items, test_dest, args.dry_run)

        train_counts[category] = train_copied
        test_counts[category] = test_copied

    total_train = sum(train_counts.values())
    total_test = sum(test_counts.values())
    total_all = total_train + total_test

    if args.only_test:
        print("Single-pool split (only Test copied; Train untouched)" + (" (dry-run)" if args.dry_run else "") + ":")
        print(
            f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
            f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
        )
    else:
        print("Single-pool split" + (" (dry-run)" if args.dry_run else "") + ":")
        print(
            f"  Train -> NotSuspicious: {train_counts.get('NotSuspicious', 0)}, "
            f"Suspicious: {train_counts.get('Suspicious', 0)}, Total: {total_train}"
        )
        print(
            f"  Test  -> NotSuspicious: {test_counts.get('NotSuspicious', 0)}, "
            f"Suspicious: {test_counts.get('Suspicious', 0)}, Total: {total_test}"
        )
        if total_all > 0:
            achieved_ratio = total_train / total_all
            print(f"  Achieved train ratio (of total): {achieved_ratio:.3f}")
        print_single_pool_metrics(
            pool_counts={
                "NotSuspicious": len(train_bucket_or_pool.get("NotSuspicious", [])),
                "Suspicious": len(train_bucket_or_pool.get("Suspicious", [])),
            },
            final_train={"NotSuspicious": train_counts.get("NotSuspicious", 0), "Suspicious": train_counts.get("Suspicious", 0)},
            final_test={"NotSuspicious": test_counts.get("NotSuspicious", 0), "Suspicious": test_counts.get("Suspicious", 0)},
            desired_ratio=args.train_ratio,
            achieved_ratio=(total_train / total_all if total_all > 0 else 0.0),
        )


if __name__ == "__main__":
    main()


