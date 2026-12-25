"""Load the canonical reduced Titanic training set; do not redistribute source."""
from pathlib import Path
from io import BytesIO
import hashlib
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

SEED = 42
URL = "https://raw.githubusercontent.com/gradio-app/hub-titanic/b2159830d88e2e36daa5e2792f3382293e51b3b6/train.csv"
SOURCE_SHA256 = "7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f"
COLUMNS = ["passengerid", "survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
CAT = ["pclass", "sex", "embarked"]
NUM = [c for c in FEATURES if c not in CAT]

def load_data(path: Path):
    if not path.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == SOURCE_SHA256, "Upstream file differs"
        frame = pd.read_csv(BytesIO(response.content))
        frame.columns = frame.columns.str.lower()
        frame = frame[COLUMNS]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.lower()
    frame = frame[COLUMNS]
    canonical_sha = hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    if canonical_sha != "a8f286001a8cc98fcef9e104ad903d392561876e9c0bc5408a059b9b04e5453b":
        raise ValueError("CSV differs from the canonical 891-row Titanic training data")
    assert len(frame) == 891 and frame.passengerid.is_unique
    assert set(frame.survived.unique()) == {0, 1}
    assert set(frame.sex.unique()) == {"female", "male"}
    return frame

def split_data(frame):
    clean = frame.copy()
    for c in CAT:
        clean[c] = clean[c].fillna("Unknown").astype(str)
    train, holdout = train_test_split(clean, test_size=0.5, stratify=clean.survived, random_state=SEED)
    ref, pool = train_test_split(holdout, test_size=0.6, stratify=holdout.survived, random_state=SEED)
    sets = [set(x.passengerid) for x in (train, ref, pool)]
    assert not any(a & b for i, a in enumerate(sets) for b in sets[i+1:])
    assert set.union(*sets) == set(frame.passengerid)
    return train, ref, pool

def scenarios(pool):
    base = pool.sample(n=150, random_state=SEED)
    target = pd.concat([
        pool.loc[pool.survived.eq(1)].sample(n=15, random_state=SEED),
        pool.loc[pool.survived.eq(0)].sample(n=135, random_state=SEED),
    ]).sample(frac=1, random_state=SEED)
    def age_shift(x):
        return x.assign(age=x.age + 5)
    return {"baseline": base, "age_drift": age_shift(base),
            "target_drift": target, "combined_drift": age_shift(target)}
