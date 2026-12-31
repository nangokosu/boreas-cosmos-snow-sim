"""One-off: list the synthetic clips to reject from the hood-artifact review labels.

Reads the by-eye review labels (`review_index,clip_id,label`) and the clips registry
(`clips.csv`, needs a `clip_id` column), checks that both cover the same clip ids, and prints
the clip ids whose label is not KEEP_LABEL as YAML list items for `rejected_clips` in
configs/synthetic.yaml.
"""

import argparse
import csv
from collections import Counter

# Every label other than "clean" is rejected (artifact and borderline).
KEEP_LABEL = "clean"


def rejected_clip_ids(label_rows):
    """Return the sorted clip ids whose label is not KEEP_LABEL.

    label_rows: iterable of dicts with keys `clip_id` and `label`.
    """
    rejected_ids = [row["clip_id"] for row in label_rows if row["label"] != KEEP_LABEL]
    return sorted(rejected_ids)


def read_csv_rows(csv_path):
    """Read a CSV file into a list of dicts keyed by its header row."""
    with open(csv_path, newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def parse_arguments():
    """Parse the command-line arguments: label CSV path and clips registry path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--labels",
        default="data/diagnostics/hood_artifact_review_labels.csv",
        help="review labels CSV with columns review_index,clip_id,label",
    )
    parser.add_argument(
        "--clips",
        required=True,
        help="clips.csv registry with a clip_id column",
    )
    return parser.parse_args()


def main():
    """Check label/registry coverage, then print label counts and the rejected clip ids."""
    arguments = parse_arguments()
    label_rows = read_csv_rows(arguments.labels)
    clip_rows = read_csv_rows(arguments.clips)

    labelled_ids = {row["clip_id"] for row in label_rows}
    registry_ids = {row["clip_id"] for row in clip_rows}
    unknown_ids = sorted(labelled_ids - registry_ids)
    unlabelled_ids = sorted(registry_ids - labelled_ids)
    if unknown_ids or unlabelled_ids:
        raise SystemExit(
            f"labelled clip ids not in registry: {unknown_ids}; "
            f"registry clip ids not labelled: {unlabelled_ids}"
        )

    label_counts = Counter(row["label"] for row in label_rows)
    rejected_ids = rejected_clip_ids(label_rows)

    print("label counts:")
    for label_name, label_count in sorted(label_counts.items()):
        print(f"  {label_name}: {label_count}")
    print(f"rejected: {len(rejected_ids)}")
    for clip_id in rejected_ids:
        print(f"  - {clip_id}")


if __name__ == "__main__":
    main()
