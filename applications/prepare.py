"""Reconstruct the original analysis matrices from public source records."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent


def array_hash(array):
    """Fingerprint the values, shape and element type, independent of ZIP compression."""
    array = np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def verify_arrays(name, arrays):
    expected = json.loads((ROOT / "fingerprints.json").read_text())[name]
    actual = {k: array_hash(arrays[k]) for k in arrays}
    if actual != expected:
        changed = sorted(k for k in expected if actual.get(k) != expected[k])
        raise ValueError(f"{name}: analysis inputs differ from the study snapshot: {changed}. "
                         "Check source version, original row order and category coding.")


def sparcs(path):
    import pandas as pd
    age, cost, severity, admission, diagnosis = cols = [
        "Age Group", "Total Costs", "APR Severity of Illness Code",
        "Type of Admission", "CCSR Diagnosis Code"]
    data = pd.read_csv(path, usecols=cols, dtype=str)
    data = data.loc[data[age].isin(["18-29", "30-49", "50-69", "70 or Older"])].copy()
    dollars = pd.to_numeric(data[cost], errors="coerce")
    eligible = (dollars.notna() & (dollars >= 0) & data[severity].isin(list("1234"))
                & data[admission].isin(["Emergency", "Elective", "Urgent", "Trauma"])
                & data[diagnosis].str.fullmatch("[A-Z]{3}[0-9]{3}", na=False))
    y = dollars[eligible].to_numpy()
    data = data.loc[eligible].copy()
    prefix = data[diagnosis].str[:3]
    freq = prefix.value_counts(normalize=True)
    data["diagnosis"] = prefix.where(prefix.isin(freq[freq >= .01].index), "Other")
    factors = [age, severity, admission, "diagnosis"]
    g = data.groupby(factors, sort=True).ngroup().to_numpy()
    groups = data[factors].assign(group=g).drop_duplicates().sort_values("group")
    indicators = pd.get_dummies(groups[factors], drop_first=True, dtype=float)
    return dict(Z=np.column_stack([np.ones(len(indicators)), indicators]),
                g=g.astype("uint16"), y=y, labels=np.array(["intercept", *indicators.columns]))


def diabetes(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            member, = [n for n in z.namelist() if Path(n).name == "diabetic_data.csv"]
            with z.open(member) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    cohort = {}
    for row in sorted(rows, key=lambda row: int(row["encounter_id"])):
        if int(row["discharge_disposition_id"]) not in {9,11,12,13,14,18,19,20,21,25,26}:
            cohort.setdefault(row["patient_nbr"], row)
    retained = list(cohort.values())
    age = np.array([int(row["age"][1:].split("-")[0]) for row in retained])
    prior = np.array([int(row["number_inpatient"]) for row in retained])
    stay = np.array([int(row["time_in_hospital"]) for row in retained])
    admit = np.array([int(row["admission_type_id"]) for row in retained])
    y = np.array([row["readmitted"] == "<30" for row in retained], dtype=float)
    X = np.column_stack([np.ones(len(y)), prior == 1, prior >= 2, stay-4, age >= 30,
                         age >= 50, age >= 70, admit == 2, admit == 3, np.isin(admit,[4,5,6,7,8])])
    labels = ["intercept","prior_1","prior_2plus","stay_days_minus4","age_ge30",
              "age_ge50","age_ge70","urgent","elective","other_unknown"]
    return dict(X=X, y=y, labels=np.array(labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["sparcs", "diabetes"])
    parser.add_argument("download", type=Path)
    args = parser.parse_args()
    arrays = {"sparcs": sparcs, "diabetes": diabetes}[args.dataset](args.download)
    verify_arrays(args.dataset, arrays)
    output = ROOT / args.dataset / "data.npz"
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(output)
    print(f"{args.dataset}: {len(arrays['y']):,} records. All arrays match the study. Wrote {output.name}.")
