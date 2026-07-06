import json
from collections import OrderedDict
from pathlib import Path

import dgl
import numpy as np
import torch
import wandb
from tqdm import tqdm

from .trainer import Trainer
from parse import parse_optimizer, parse_gnn_model, parse_loss
from data import load_graph
from sampling import undersample, oversample
from metrics import binary_task_metrics


class TaskABTrainer(Trainer):
    """
    Joint trainer for Task A (new-onset HTN/DM occurrence) and Task B (management
    failure). One shared HGT encoder + optimizer; each task keeps its own linear head,
    loss function (CE for Task A, Focal for Task B) and class-imbalance sampling
    strategy (undersample for Task A, oversample for Task B). Per-task losses are
    summed into a single backward pass each epoch.
    """

    def __init__(self, config: OrderedDict):
        super().__init__(config)

        self.initialize_logger(config["name"])

        self.config_gnn = config["GNN"]
        self.tasks = ["task_a", "task_b"]

        graph_path = self.config_data["graph_path"]
        labels_path = self.config_data["labels_path"]
        temporal_features_path = self.config_data["temporal_features_path"]
        splits_path = self.config_data["splits_path"]

        self.graph, self.labels, self.temporal_feat, self.train_mask, self.val_mask, self.test_mask = load_graph(
            graph_path, labels_path, temporal_features_path, splits_path,
            feat_dim=self.config_gnn["in_dim"],
        )
        self.graph = dgl.AddReverse()(self.graph)

        self.node_dict = {tp: torch.arange(self.graph.num_nodes(tp)) for tp in self.graph.ntypes}

        self.gnn = parse_gnn_model(self.config_gnn, self.graph, self.tasks).to(self.device)
        self.optimizer = parse_optimizer(self.config_optim, self.gnn)

        self.loss_fns = {t: parse_loss(self.config_train, t) for t in self.tasks}
        self.samplers = {"task_a": undersample, "task_b": oversample}

        # Model selection: best-so-far checkpoint, judged on the average of both
        # tasks' validation AUROC (or AUPRC, via train.best_metric).
        self.best_metric = self.config_train.get("best_metric", "roc_auc")
        self.best_val_score = float("-inf")
        self.best_epoch = None

    def train(self) -> None:
        print("Start training GNN")
        training_range = tqdm(range(self.n_epoch))

        for epoch in training_range:
            self.gnn.train()
            self.optimizer.zero_grad()

            losses = []
            train_metrics = {}
            for t in self.tasks:
                indices, labels = self.get_indices_labels(t, "train", sample=True)
                preds = self.forward_task(t, indices, train=True)

                loss = self.loss_fns[t](preds, labels)
                losses.append(loss)
                train_metrics.update(binary_task_metrics(preds, labels, prefix=f"tr_{t}"))

            total_loss = sum(losses)
            total_loss.backward()
            self.optimizer.step()

            val_metrics = self.evaluate("val", prefix="val")
            val_score = self.combined_val_score(val_metrics)

            training_range.set_description(
                "Epoch {} | loss: {:.4f} | val_A_auc: {:.4f} | val_B_auc: {:.4f} | best: {:.4f}".format(
                    epoch,
                    total_loss.item(),
                    val_metrics.get("val_task_a_roc_auc", float("nan")),
                    val_metrics.get("val_task_b_roc_auc", float("nan")),
                    self.best_val_score,
                )
            )

            epoch_stats = {"Epoch": epoch + 1, "train_loss": total_loss.item(), "val_score": val_score}
            epoch_stats.update(train_metrics)
            epoch_stats.update(val_metrics)

            if val_score > self.best_val_score:
                self.best_val_score = val_score
                self.best_epoch = epoch + 1
                self.checkpoint_manager.save_best_model(self.gnn.state_dict())

            self.logging(total_loss, train_metrics, val_metrics)
            self.checkpoint_manager.write_new_version(self.config, self.gnn.state_dict(), epoch_stats)
            self.checkpoint_manager.remove_old_version()

        test_metrics = self.evaluate("test", prefix="test")
        wandb.log(test_metrics)

        print(f"Best epoch: {self.best_epoch} (val_score={self.best_val_score:.4f})")
        print(f"Test metrics: {test_metrics}")
        self.save_results(test_metrics)

    def combined_val_score(self, val_metrics):
        """Average of both tasks' validation AUROC/AUPRC (train.best_metric), used
        as the best-checkpoint criterion for this multi-task setup."""
        scores = [val_metrics.get(f"val_{t}_{self.best_metric}", float("nan")) for t in self.tasks]
        scores = [s for s in scores if not np.isnan(s)]
        return float(np.mean(scores)) if scores else float("-inf")

    def save_results(self, test_metrics):
        results = {
            "name": self.config["name"],
            "hyperparameters": {
                "lr": self.config_optim["lr"],
                "weight_decay": self.config_optim["weight_decay"],
                "hidden_dim": self.config_gnn["hidden_dim"],
                "num_layers": self.config_gnn["num_layers"],
                "num_heads": self.config_gnn["num_heads"],
                "temporal_dim": self.config_gnn.get("temporal_dim", 0),
                "batch_size": self.config_train["batch_size"],
                "num_epochs": self.config_train["num_epochs"],
                "losses": self.config_train.get("losses", {}),
                "focal_gamma": self.config_train.get("focal_gamma", 2.0),
            },
            "best_epoch": self.best_epoch,
            "best_val_score": self.best_val_score,
            "test_metrics": test_metrics,
        }

        results_path = Path(self.config_checkpoint["path"]) / "results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved test results to {results_path}")

    def evaluate(self, split, prefix):
        self.gnn.eval()
        metrics_out = {}
        with torch.no_grad():
            for t in self.tasks:
                indices, labels = self.get_indices_labels(t, split, sample=False)
                preds = self.forward_task(t, indices, train=False)
                metrics_out.update(binary_task_metrics(preds, labels, prefix=f"{prefix}_{t}"))
        return metrics_out

    def forward_task(self, t, indices, train):
        """
        Builds the visit-node subgraph over the *unique* sampled indices (subgraph
        extraction does not support duplicate node ids), then expands the resulting
        embeddings back out to match `indices` (which may contain oversampled
        duplicates) before the task head is applied.
        """
        unique_indices, inverse = np.unique(indices, return_inverse=True)

        sg = self.get_subgraph(torch.from_numpy(unique_indices), train=train)
        temporal_feat = self.temporal_feat[torch.from_numpy(unique_indices)].to(self.device)

        preds_unique = self.gnn(sg, "visit", t, temporal_feat)
        return preds_unique[torch.from_numpy(inverse).to(self.device)]

    def get_subgraph(self, indices, train=True):
        d = self.node_dict.copy()
        d["visit"] = self.node_dict["visit"][indices]
        return self.graph.subgraph(d).to(self.device)

    def get_indices_labels(self, t, split, sample):
        indices = {"train": self.train_mask, "val": self.val_mask, "test": self.test_mask}[split][t]
        labels_np = np.array([self.labels[t][int(i)] for i in indices])

        if sample:
            indices = self.samplers[t](indices, labels_np)
            labels_np = np.array([self.labels[t][int(i)] for i in indices])

        labels = torch.LongTensor(labels_np).to(self.device)
        return indices, labels

    def logging(self, loss, train_metrics, val_metrics):
        wandb.log({"loss": loss.item()})
        wandb.log(train_metrics)
        wandb.log(val_metrics)
