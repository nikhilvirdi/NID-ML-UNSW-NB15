from pathlib import Path

import pandas as pd

from inference import load_artifacts, predict_attack_cat, predict_binary


def main():
    data_path = Path("data/processed/cleaned_deduped.pkl")
    sample_df = pd.read_pickle(data_path).sample(n=1000, random_state=42)

    artifacts = load_artifacts("artifacts")
    binary_preds = predict_binary(sample_df, artifacts=artifacts)
    attack_preds = predict_attack_cat(sample_df, artifacts=artifacts)

    print(f"Input shape: {sample_df.shape}")
    print(f"Binary predictions shape: {binary_preds.shape}")
    print("Binary label counts:")
    print(binary_preds["label"].value_counts().to_string())
    print(f"Binary probability range: [{binary_preds['probability'].min():.6f}, {binary_preds['probability'].max():.6f}]")

    print(f"\nMulticlass predictions shape: {attack_preds.shape}")
    print("Multiclass label counts:")
    print(attack_preds.value_counts().to_string())


if __name__ == "__main__":
    main()
