"""
Generate a small labeled sample dataset for training and demonstration when no real API data exists.
Labels are synthetic (keyword-based) for demonstration only.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

SAMPLES = [
    ("I've been sober for 6 months and feeling great. Recovery is possible.", 0),
    ("Last night I relapsed. I don't know how to tell my family.", 1),
    ("Just got my 1 year chip at NA. Grateful for this community.", 0),
    ("The cravings are unbearable. I need help.", 1),
    ("Went to a party and everyone was drinking. I stayed strong.", 0),
    ("I can't stop thinking about using again. It's taking over.", 1),
    ("Meditation and exercise have been key to my recovery.", 0),
    ("Withdrawal is hell. I don't think I can do this alone.", 1),
    ("Celebrating 90 days clean today. One day at a time.", 0),
    ("I've been lying to everyone about my use. I'm so ashamed.", 1),
    ("Support groups saved my life. If you're struggling, reach out.", 0),
    ("I overdosed last week. Woke up in the hospital.", 1),
    ("Detox was the hardest thing I've ever done but worth it.", 0),
    ("I'm using again and I don't know how to stop.", 1),
    ("My therapist helped me understand my triggers.", 0),
    ("I lost my job because of my addiction. I need to get clean.", 1),
    ("Rehab gave me the tools I needed. Forever grateful.", 0),
    ("I'm hiding my use from everyone. It's getting worse.", 1),
    ("Sober living house changed my life. Accountability matters.", 0),
    ("I want to quit but the withdrawal scares me too much.", 1),
]


def generate_sample_dataset(output_path=None):
    """Write sample labeled (text, label) rows to CSV. Returns path to file."""
    if output_path is None:
        output_path = ROOT / "data" / "processed" / "sample_labeled.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"text": t, "label": l} for t, l in SAMPLES])
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    out_path = generate_sample_dataset()
    print(f"Saved {len(SAMPLES)} rows to {out_path}")
