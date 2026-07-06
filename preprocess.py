"""
MIMIC-IV preprocessing: raw hosp/ tables -> patient-centered visit timeline ->
temporal features -> Task A / Task B labels -> patient-level train/val/test split.

Task A (occurrence): visits where the patient has no hypertension/diabetes diagnosis
yet -> label = whether HTN/DM is newly diagnosed within `task_a_days`.
Task B (failure): visits where the patient already has HTN/DM -> label = whether,
within `task_b_days`, HbA1c rises, an antihypertensive/antidiabetic prescription is
discontinued, or the patient is readmitted. Blood-pressure rise is not computed: BP is
recorded in the chartevents/vitalsign tables, which are out of scope (only patients,
admissions, diagnoses_icd, prescriptions, labevents are read here).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HTN_ICD9_PREFIXES = ("401", "402", "403", "404", "405")
HTN_ICD10_PREFIXES = ("I10", "I11", "I12", "I13", "I15")
DM_ICD9_PREFIXES = ("250",)
DM_ICD10_PREFIXES = ("E08", "E09", "E10", "E11", "E13")


def _flag_htn_dm(diagnoses: pd.DataFrame) -> pd.DataFrame:
    diagnoses = diagnoses.copy()
    icd9 = diagnoses["icd_version"] == 9
    icd10 = diagnoses["icd_version"] == 10

    diagnoses["is_htn"] = (icd9 & diagnoses["icd_code"].str.startswith(HTN_ICD9_PREFIXES)) | \
                           (icd10 & diagnoses["icd_code"].str.startswith(HTN_ICD10_PREFIXES))
    diagnoses["is_dm"] = (icd9 & diagnoses["icd_code"].str.startswith(DM_ICD9_PREFIXES)) | \
                          (icd10 & diagnoses["icd_code"].str.startswith(DM_ICD10_PREFIXES))
    return diagnoses


class Preprocessor:
    def __init__(self, config):
        self.raw_dir = Path(config["raw"])
        self.processed_dir = Path(config["processed_path"])

        self.labs = config["labs"]  # name -> itemid
        self.task_a_days = config["task_windows"]["task_a_days"]
        self.task_b_days = config["task_windows"]["task_b_days"]
        self.hba1c_rise_threshold = config["hba1c_rise_threshold"]
        self.drug_keywords = config["drug_keywords"]
        self.split_cfg = config["split"]

        self.temporal_feature_cols = None

    def run(self):
        patients = self._load_patients()
        admissions = self._load_admissions()
        diagnoses = self._load_diagnoses()
        prescriptions = self._load_prescriptions()
        labevents = self._load_labevents()

        visits = self._build_visit_timeline(patients, admissions, diagnoses)
        visits = self._attach_temporal_features(visits, labevents)
        visits = self._label_task_a(visits)
        visits = self._label_task_b(visits, prescriptions)
        visits = self._assign_patient_split(visits)

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        visits.to_parquet(self.processed_dir / "visits.parquet")
        diagnoses[["subject_id", "hadm_id", "icd_code"]].to_parquet(self.processed_dir / "diagnoses.parquet")
        prescriptions[["subject_id", "hadm_id", "drug"]].to_parquet(self.processed_dir / "prescriptions.parquet")

        return visits, diagnoses, prescriptions

    # ---- raw table loading -------------------------------------------------

    def _read_table(self, name, usecols=None, dtype=None, parse_dates=None):
        for ext in (".csv.gz", ".csv"):
            path = self.raw_dir / f"{name}{ext}"
            if path.exists():
                return pd.read_csv(path, usecols=usecols, dtype=dtype, parse_dates=parse_dates)
        raise FileNotFoundError(f"Could not find {name}.csv(.gz) under {self.raw_dir}")

    def _load_patients(self):
        return self._read_table("patients", usecols=["subject_id", "gender", "anchor_age"])

    def _load_admissions(self):
        df = self._read_table(
            "admissions",
            usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
            parse_dates=["admittime", "dischtime"],
        )
        return df.sort_values(["subject_id", "admittime"]).reset_index(drop=True)

    def _load_diagnoses(self):
        df = self._read_table(
            "diagnoses_icd",
            usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
            dtype={"icd_code": str},
        )
        df["icd_code"] = df["icd_code"].str.strip()
        return _flag_htn_dm(df)

    def _load_prescriptions(self):
        df = self._read_table(
            "prescriptions",
            usecols=["subject_id", "hadm_id", "starttime", "drug"],
            parse_dates=["starttime"],
            dtype={"drug": str},
        )
        drug_lower = df["drug"].str.lower()
        antihtn_pattern = "|".join(self.drug_keywords["antihypertensive"])
        antidm_pattern = "|".join(self.drug_keywords["antidiabetic"])
        df["is_antihypertensive"] = drug_lower.str.contains(antihtn_pattern, regex=True, na=False)
        df["is_antidiabetic"] = drug_lower.str.contains(antidm_pattern, regex=True, na=False)
        return df

    def _load_labevents(self):
        itemids = set(self.labs.values())
        usecols = ["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]

        for ext in (".csv.gz", ".csv"):
            path = self.raw_dir / f"labevents{ext}"
            if not path.exists():
                continue

            chunks = []
            for chunk in pd.read_csv(path, usecols=usecols, parse_dates=["charttime"], chunksize=1_000_000):
                chunk = chunk[chunk["itemid"].isin(itemids) & chunk["hadm_id"].notna() & chunk["valuenum"].notna()]
                if len(chunk):
                    chunks.append(chunk)

            if not chunks:
                return pd.DataFrame(columns=usecols + ["lab_name"])

            labs = pd.concat(chunks, ignore_index=True)
            itemid_to_name = {v: k for k, v in self.labs.items()}
            labs["lab_name"] = labs["itemid"].map(itemid_to_name)
            return labs

        raise FileNotFoundError(f"Could not find labevents.csv(.gz) under {self.raw_dir}")

    # ---- patient-centered timeline ------------------------------------------

    def _build_visit_timeline(self, patients, admissions, diagnoses):
        visit_dx = diagnoses.groupby("hadm_id")[["is_htn", "is_dm"]].any().reset_index()

        visits = admissions.merge(patients, on="subject_id", how="left")
        visits = visits.merge(visit_dx, on="hadm_id", how="left")
        visits["is_htn"] = visits["is_htn"].fillna(False).astype(bool)
        visits["is_dm"] = visits["is_dm"].fillna(False).astype(bool)

        visits = visits.sort_values(["subject_id", "admittime"]).reset_index(drop=True)

        # baseline_htn_dm[i] = HTN/DM diagnosed at this visit or any earlier visit
        cum = visits.groupby("subject_id")[["is_htn", "is_dm"]].cumsum()
        visits["baseline_htn_dm"] = (cum["is_htn"] > 0) | (cum["is_dm"] > 0)

        prev_admittime = visits.groupby("subject_id")["admittime"].shift(1)
        visits["delta_t_days"] = (visits["admittime"] - prev_admittime).dt.total_seconds() / 86400
        visits["delta_t_days"] = visits["delta_t_days"].fillna(0.0)

        return visits

    def _attach_temporal_features(self, visits, labevents):
        lab_names = list(self.labs.keys())

        visit_lab = (
            labevents.groupby(["hadm_id", "lab_name"])["valuenum"]
            .mean()
            .unstack("lab_name")
            .reindex(columns=lab_names)
        )
        visits = visits.merge(visit_lab, on="hadm_id", how="left")

        feature_cols = []
        for lab in lab_names:
            grouped = visits.groupby("subject_id")[lab]

            # "recent 3 measurements" is approximated as the last 3 visits (missing
            # values within that window are simply excluded from the mean/std, matching
            # pandas' rolling-window NaN handling).
            recent3_mean = grouped.transform(lambda s: s.rolling(window=3, min_periods=1).mean())
            rolling_std = grouped.transform(lambda s: s.rolling(window=3, min_periods=1).std())

            ffilled = grouped.transform(lambda s: s.ffill())
            prev_val = ffilled.groupby(visits["subject_id"]).shift(1)
            rate_of_change = visits[lab] - prev_val

            visits[f"{lab}_recent3_mean"] = recent3_mean.fillna(0.0)
            visits[f"{lab}_rate_of_change"] = rate_of_change.fillna(0.0)
            visits[f"{lab}_rolling_std"] = rolling_std.fillna(0.0)

            feature_cols += [f"{lab}_recent3_mean", f"{lab}_rate_of_change", f"{lab}_rolling_std"]

        feature_cols.append("delta_t_days")
        self.temporal_feature_cols = feature_cols
        return visits

    # ---- labels --------------------------------------------------------------

    def _label_task_a(self, visits):
        window = pd.Timedelta(days=self.task_a_days)
        labels = np.full(len(visits), np.nan)
        eligible = np.zeros(len(visits), dtype=bool)

        for _, grp in visits.groupby("subject_id", sort=False):
            idx = grp.index.to_numpy()
            t = grp["admittime"].to_numpy()
            onset = (grp["is_htn"].to_numpy() | grp["is_dm"].to_numpy())
            baseline = grp["baseline_htn_dm"].to_numpy()
            last_t = t[-1]

            for i in range(len(idx)):
                if baseline[i]:
                    continue
                future_mask = (t > t[i]) & (t <= t[i] + window)
                future_positive = onset[future_mask].any()
                has_followup = (last_t - t[i]) >= window

                if future_positive:
                    labels[idx[i]] = 1
                    eligible[idx[i]] = True
                elif has_followup:
                    labels[idx[i]] = 0
                    eligible[idx[i]] = True
                # else: insufficient follow-up and no observed event -> excluded

        visits = visits.copy()
        visits["task_a_label"] = labels
        visits["task_a_eligible"] = eligible
        return visits

    def _label_task_b(self, visits, prescriptions):
        window = pd.Timedelta(days=self.task_b_days)
        labels = np.full(len(visits), np.nan)
        eligible = np.zeros(len(visits), dtype=bool)

        med_mask = prescriptions["is_antihypertensive"] | prescriptions["is_antidiabetic"]
        presc = prescriptions[med_mask].dropna(subset=["starttime"])
        presc_by_subject = {sid: g.sort_values("starttime") for sid, g in presc.groupby("subject_id")}

        for subject_id, grp in visits.groupby("subject_id", sort=False):
            idx = grp.index.to_numpy()
            t = grp["admittime"].to_numpy()
            dischtime = grp["dischtime"].to_numpy()
            baseline = grp["baseline_htn_dm"].to_numpy()
            hba1c = grp["hba1c"].to_numpy() if "hba1c" in grp else np.full(len(idx), np.nan)
            last_t = t[-1]

            p = presc_by_subject.get(subject_id)
            p_start = p["starttime"].to_numpy() if p is not None else None

            for i in range(len(idx)):
                if not baseline[i]:
                    continue

                window_end = t[i] + window
                future_mask = (t > t[i]) & (t <= window_end)
                has_followup = (last_t - t[i]) >= window

                readmission = future_mask.any()

                hba1c_rise = False
                prior_vals = hba1c[: i + 1]
                prior_vals = prior_vals[~pd.isna(prior_vals)]
                future_vals = hba1c[future_mask]
                future_vals = future_vals[~pd.isna(future_vals)]
                if len(prior_vals) and len(future_vals):
                    hba1c_rise = bool(future_vals.max() - prior_vals[-1] > self.hba1c_rise_threshold)

                med_discontinued = False
                if p_start is not None:
                    # anchor both sides on dischtime so a prescription started during
                    # the stay itself isn't double-counted as both "already on
                    # medication" and "continued into the follow-up window"
                    had_med_before = (p_start <= dischtime[i]).any()
                    has_med_in_window = (
                        (p_start > dischtime[i]) & (p_start <= dischtime[i] + window)
                    ).any()
                    med_discontinued = bool(had_med_before and not has_med_in_window)

                positive = readmission or hba1c_rise or med_discontinued

                if positive:
                    labels[idx[i]] = 1
                    eligible[idx[i]] = True
                elif has_followup:
                    labels[idx[i]] = 0
                    eligible[idx[i]] = True

        visits = visits.copy()
        visits["task_b_label"] = labels
        visits["task_b_eligible"] = eligible
        return visits

    # ---- split -----------------------------------------------------------------

    def _assign_patient_split(self, visits):
        rng = np.random.default_rng(self.split_cfg["seed"])
        subjects = visits["subject_id"].unique()
        rng.shuffle(subjects)

        n = len(subjects)
        n_train = int(self.split_cfg["train"] * n)
        n_val = int(self.split_cfg["val"] * n)

        split_map = {}
        split_map.update({s: "train" for s in subjects[:n_train]})
        split_map.update({s: "val" for s in subjects[n_train:n_train + n_val]})
        split_map.update({s: "test" for s in subjects[n_train + n_val:]})

        visits = visits.copy()
        visits["split"] = visits["subject_id"].map(split_map)
        return visits


def main():
    from utils import load_config
    from cli_args import parse_preprocess_args, apply_preprocess_overrides

    args = parse_preprocess_args()
    config = load_config(args.config)
    config = apply_preprocess_overrides(config, args)
    Preprocessor(config).run()


if __name__ == "__main__":
    main()
