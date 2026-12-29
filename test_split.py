"""Compatibility smoke check."""
from src.data import ROWS

def test_disjoint():
    train = {r["group"] for r in ROWS if r["split"] == "train"}
    test = {r["group"] for r in ROWS if r["split"] == "test"}
    assert len(train) == 121 and len(test) == 49 and train.isdisjoint(test)

if __name__ == "__main__":
    test_disjoint()
