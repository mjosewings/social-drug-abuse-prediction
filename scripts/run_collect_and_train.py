"""
End-to-end: collect from Reddit (if credentials set), merge with sample data, train model.
Usage: python scripts/run_collect_and_train.py [--model random_forest|svm|mlp] [--no-reddit]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["random_forest", "svm", "mlp"], default="random_forest")
    parser.add_argument("--no-reddit", action="store_true", help="Skip Reddit; use only sample data")
    args = parser.parse_args()

    dfs = []
    sample_path = ROOT / "data" / "processed" / "sample_labeled.csv"

    if sample_path.exists():
        dfs.append(pd.read_csv(sample_path))
        print(f"Loaded sample data: {len(dfs[-1])} rows")
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        from generate_sample_data import generate_sample_dataset
        generate_sample_dataset(sample_path)
        dfs.append(pd.read_csv(sample_path))

    if not args.no_reddit:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
            from src.data_collection import RedditCollector
            from config.settings import SUBREDDITS
            collector = RedditCollector()
            reddit_df = collector.collect_multiple_subreddits(SUBREDDITS, limit_per_sub=50)
            reddit_df["label"] = -1
            dfs.append(reddit_df)
            print(f"Collected Reddit: {len(reddit_df)} rows (unlabeled)")
        except Exception as e:
            print(f"Reddit collection skipped: {e}")

    df = pd.concat(dfs, ignore_index=True)
    labeled = df[df["label"] >= 0].copy()
    if labeled.empty:
        print("No labeled data. Add labels or use sample data.")
        sys.exit(1)

    print(f"Training on {len(labeled)} labeled rows with model={args.model}")
    from src.models.train import train_and_evaluate
    train_and_evaluate(
        labeled,
        text_column="text",
        label_column="label",
        model_type=args.model,
        save_dir=ROOT / "models",
    )
