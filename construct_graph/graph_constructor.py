import pickle
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch


class GraphConstructor:
    """
    Builds the patient/visit/diagnosis/prescription heterograph directly from
    preprocess.py's output (no pyhealth dependency).
    """

    def __init__(self, config_graph):
        self.config_graph = config_graph
        self.dataset_name = config_graph["dataset_name"]
        self.processed_path = Path(config_graph["processed_path"])
        self.graph_path = Path(config_graph["graph_output_path"])

        self.graph = None
        self.mappings = None
        self.visits = None
        self.diagnoses = None
        self.prescriptions = None

    def load_processed(self):
        self.visits = pd.read_parquet(self.processed_path / "visits.parquet")
        self.diagnoses = pd.read_parquet(self.processed_path / "diagnoses.parquet")
        self.prescriptions = pd.read_parquet(self.processed_path / "prescriptions.parquet")

    def construct_graph(self):
        graph_data, self.mappings = self._build_graph_data()
        self.graph = dgl.heterograph(graph_data)

        self.graph_path.mkdir(parents=True, exist_ok=True)
        with open(self.graph_path / f"{self.dataset_name}_entity_mapping.pkl", "wb") as outp:
            pickle.dump(self.mappings, outp, pickle.HIGHEST_PROTOCOL)

    def _build_graph_data(self):
        patients_dict = {s: i for i, s in enumerate(self.visits["subject_id"].unique())}
        visits_dict = {h: i for i, h in enumerate(self.visits["hadm_id"].unique())}
        diagnosis_dict = {c: i for i, c in enumerate(self.diagnoses["icd_code"].unique())}
        prescription_dict = {d: i for i, d in enumerate(self.prescriptions["drug"].unique())}

        patient_visit_edges = [
            (patients_dict[s], visits_dict[h])
            for s, h in zip(self.visits["subject_id"], self.visits["hadm_id"])
        ]
        visit_diagnosis_edges = [
            (visits_dict[h], diagnosis_dict[c])
            for h, c in zip(self.diagnoses["hadm_id"], self.diagnoses["icd_code"])
            if h in visits_dict
        ]
        visit_prescription_edges = [
            (visits_dict[h], prescription_dict[d])
            for h, d in zip(self.prescriptions["hadm_id"], self.prescriptions["drug"])
            if h in visits_dict
        ]

        graph_data = {
            ("patient", "makes", "visit"): self._edges(patient_visit_edges),
            ("visit", "diagnosed", "diagnosis"): self._edges(visit_diagnosis_edges),
            ("visit", "prescribed", "prescription"): self._edges(visit_prescription_edges),
        }

        mappings = {
            "patient": patients_dict,
            "visit": visits_dict,
            "diagnosis": diagnosis_dict,
            "prescription": prescription_dict,
        }
        return graph_data, mappings

    @staticmethod
    def _edges(pairs):
        if not pairs:
            return torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64)
        src, dst = zip(*pairs)
        return torch.tensor(src, dtype=torch.int64), torch.tensor(dst, dtype=torch.int64)

    def build_temporal_features_and_labels(self, feature_cols):
        vm = self.mappings["visit"]
        n_visits = self.graph.num_nodes("visit")

        node_idx = torch.from_numpy(self.visits["hadm_id"].map(vm).to_numpy(dtype=np.int64))
        values = torch.tensor(self.visits[feature_cols].to_numpy(dtype="float32"))

        temporal_feat = torch.zeros(n_visits, len(feature_cols))
        temporal_feat[node_idx] = values

        labels = {}
        for task, elig_col, label_col in [
            ("task_a", "task_a_eligible", "task_a_label"),
            ("task_b", "task_b_eligible", "task_b_label"),
        ]:
            elig = self.visits[self.visits[elig_col]]
            idxs = elig["hadm_id"].map(vm).to_numpy()
            labs = elig[label_col].to_numpy(dtype=int)
            labels[task] = {int(i): int(l) for i, l in zip(idxs, labs)}

        return temporal_feat, labels

    def build_splits(self):
        vm = self.mappings["visit"]
        splits = {}
        for task, elig_col in [("task_a", "task_a_eligible"), ("task_b", "task_b_eligible")]:
            elig = self.visits[self.visits[elig_col]]
            splits[task] = {}
            for split_name in ("train", "val", "test"):
                node_ids = elig.loc[elig["split"] == split_name, "hadm_id"].map(vm).to_numpy(dtype=np.int64)
                splits[task][split_name] = node_ids
        return splits

    def save_graph(self):
        self.graph_path.mkdir(parents=True, exist_ok=True)
        with open(self.graph_path / f"{self.dataset_name}.pkl", "wb") as outp:
            pickle.dump(self.graph, outp, pickle.HIGHEST_PROTOCOL)

    def save_temporal_features(self, temporal_feat):
        with open(self.graph_path / f"{self.dataset_name}_temporal_features.pkl", "wb") as outp:
            pickle.dump(temporal_feat, outp, pickle.HIGHEST_PROTOCOL)

    def save_labels(self, labels):
        with open(self.graph_path / f"{self.dataset_name}_labels.pkl", "wb") as outp:
            pickle.dump(labels, outp, pickle.HIGHEST_PROTOCOL)

    def save_splits(self, splits):
        with open(self.graph_path / f"{self.dataset_name}_splits.pkl", "wb") as outp:
            pickle.dump(splits, outp, pickle.HIGHEST_PROTOCOL)
