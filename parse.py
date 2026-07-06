from torch import optim, nn

from models import HGT
from losses import FocalLoss


def parse_optimizer(config_optim, model):
    opt_method = config_optim["opt_method"].lower()
    alpha = config_optim["lr"]
    weight_decay = config_optim["weight_decay"]
    if opt_method == "adagrad":
        optimizer = optim.Adagrad(
            model.parameters(),
            lr=alpha,
            lr_decay=weight_decay,
            weight_decay=weight_decay,
        )
    elif opt_method == "adadelta":
        optimizer = optim.Adadelta(
            model.parameters(),
            lr=alpha,
            weight_decay=weight_decay,
        )
    elif opt_method == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=alpha,
            weight_decay=weight_decay,
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=alpha,
            weight_decay=weight_decay,
        )
    return optimizer


def parse_gnn_model(config_gnn, g, tasks):
    gnn_name = config_gnn["name"]

    if gnn_name == "HGT":
        return HGT(
            g,
            n_inp=config_gnn["in_dim"],
            n_hid=config_gnn["hidden_dim"],
            n_layers=config_gnn["num_layers"],
            n_heads=config_gnn["num_heads"],
            dropout=config_gnn["feat_drop"],
            tasks=tasks,
            temporal_dim=config_gnn.get("temporal_dim", 0),
        )
    else:
        raise NotImplementedError("This GNN model is not implemented")


def parse_loss(config_train, task):
    losses_cfg = config_train.get("losses", {"task_a": "CE", "task_b": "focal"})
    loss_name = losses_cfg[task]

    if loss_name == "CE":
        return nn.CrossEntropyLoss()
    elif loss_name == "focal":
        gamma = config_train.get("focal_gamma", 2.0)
        return FocalLoss(gamma=gamma)
    else:
        raise NotImplementedError(f"Loss '{loss_name}' is not implemented")
