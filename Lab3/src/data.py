"""Loads the Wine dataset and makes a fixed train/test split."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# API-friendly feature names, in the same order as the dataset's columns
FEATURES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]

# The 3 grape cultivars the wines come from
CLASS_NAMES = ["cultivar_1", "cultivar_2", "cultivar_3"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data():
    """Return the 178 wine samples (13 features each) and their class labels (0, 1 or 2)"""
    X, y = load_wine(return_X_y=True)
    return X, y


def split_data(X, y):
    """Same 80/20 split every time, stratified so each class is in the test set"""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
