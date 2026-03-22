"""
data_processor.py — Load and preprocess the CSV dataset.

Concepts: Pandas DataFrames, NumPy arrays, type hints,
          train/val split, label encoding, data cleaning.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Configuration for data loading — all tunable from one place."""
    data_path: str = "data/dataset.csv"
    text_col: str = "text"
    label_col: str = "label"
    test_size: float = 0.2
    random_state: int = 42
    min_text_length: int = 5


@dataclass
class ProcessedData:
    """Holds the final split datasets and label mapping."""
    train_texts: list[str]
    val_texts: list[str]
    train_labels: np.ndarray
    val_labels: np.ndarray
    label_encoder: LabelEncoder
    label_names: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.label_names = list(self.label_encoder.classes_)


class DataProcessor:
    """
    Loads a CSV dataset, cleans it, encodes labels,
    and splits it into train/validation sets.
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self.label_encoder = LabelEncoder()

    def load(self) -> pd.DataFrame:
        """Read the CSV and do basic validation."""
        path = Path(self.config.data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at {path}")

        df = pd.read_csv(path)
        logger.info(f"Loaded {len(df)} rows from {path}")

        # Validate required columns exist
        for col in [self.config.text_col, self.config.label_col]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing from dataset")

        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove nulls, duplicates, and too-short texts."""
        original_len = len(df)

        # Drop rows with null text or label
        df = df.dropna(subset=[self.config.text_col, self.config.label_col])

        # Drop exact duplicate rows
        df = df.drop_duplicates(subset=[self.config.text_col])

        # Remove texts that are too short to be meaningful
        df = df[df[self.config.text_col].str.strip().str.len() >= self.config.min_text_length]

        # Strip leading/trailing whitespace from text
        df[self.config.text_col] = df[self.config.text_col].str.strip()

        logger.info(f"Cleaned: {original_len} → {len(df)} rows "
                    f"(removed {original_len - len(df)})")
        return df.reset_index(drop=True)

    def encode_labels(self, df: pd.DataFrame) -> np.ndarray:
        """
        Convert string labels → integer indices using sklearn LabelEncoder.
        e.g. ['negative', 'neutral', 'positive'] → [0, 1, 2]
        """
        raw_labels = df[self.config.label_col].values       # NumPy array of strings
        encoded = self.label_encoder.fit_transform(raw_labels)  # → int array
        logger.info(f"Labels encoded: {dict(enumerate(self.label_encoder.classes_))}")
        return encoded

    def get_stats(self, df: pd.DataFrame) -> None:
        """Print class distribution — important for spotting imbalance."""
        counts = df[self.config.label_col].value_counts()
        pcts = df[self.config.label_col].value_counts(normalize=True) * 100
        print("\n── Dataset statistics ──────────────────")
        for label in counts.index:
            print(f"  {label:12s}  {counts[label]:4d} samples  ({pcts[label]:.1f}%)")
        print(f"  {'TOTAL':12s}  {len(df):4d} samples")
        print("────────────────────────────────────────\n")

    def process(self) -> ProcessedData:
        """Full pipeline: load → clean → encode → split."""
        df = self.load()
        df = self.clean(df)
        self.get_stats(df)

        encoded_labels: np.ndarray = self.encode_labels(df)
        texts: list[str] = df[self.config.text_col].tolist()

        # Train / validation split (stratified to preserve class ratios)
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts,
            encoded_labels,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=encoded_labels,       # keeps class balance in both splits
        )

        logger.info(f"Split → train: {len(train_texts)}, val: {len(val_texts)}")

        return ProcessedData(
            train_texts=train_texts,
            val_texts=val_texts,
            train_labels=train_labels,
            val_labels=val_labels,
            label_encoder=self.label_encoder,
        )


if __name__ == "__main__":
    config = DataConfig(data_path="data/dataset.csv")
    processor = DataProcessor(config)
    data = processor.process()

    print(f"Train samples : {len(data.train_texts)}")
    print(f"Val samples   : {len(data.val_texts)}")
    print(f"Label names   : {data.label_names}")
    print(f"Train labels  : {data.train_labels}")   # NumPy int array
