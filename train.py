from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "twitter_training.csv"
MODEL_PATH = ROOT / "sentiment_model.joblib"


def load_tweets():
    df = pd.read_csv(DATA_PATH)
    df = df[["tweet", "label"]].dropna()
    df["tweet"] = (
        df["tweet"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df = df[df["tweet"].str.len() >= 3]

    label_counts = df.groupby("tweet")["label"].nunique()
    mixed = label_counts[label_counts > 1].index
    df = df[~df["tweet"].isin(mixed)].drop_duplicates(subset="tweet")

    return df.reset_index(drop=True)


def build_pipeline(classifier):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    strip_accents="unicode",
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=250_000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", classifier),
        ]
    )


def main():
    df = load_tweets()
    print(f"using {len(df):,} tweets after cleaning")

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    candidates = {
        "LogisticRegression": LogisticRegression(C=4.0, max_iter=1000),
        "LinearSVC": LinearSVC(C=0.5, dual="auto", random_state=42),
        "ComplementNB": ComplementNB(alpha=0.3),
    }

    best_name = None
    best_score = -1.0
    best_model = None

    for name, classifier in candidates.items():
        print(f"training {name}...")
        model = build_pipeline(classifier)
        model.fit(train_df["tweet"], train_df["label"])
        predictions = model.predict(test_df["tweet"])
        score = f1_score(test_df["label"], predictions, average="weighted")
        accuracy = accuracy_score(test_df["label"], predictions)
        print(f"{name}: f1={score:.4f} accuracy={accuracy:.4f}")

        if score > best_score:
            best_name = name
            best_score = score
            best_model = model

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nsaved {best_name} to {MODEL_PATH}")
    print(
        classification_report(
            test_df["label"],
            best_model.predict(test_df["tweet"]),
            digits=3,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
