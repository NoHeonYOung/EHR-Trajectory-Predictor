import argparse


def parse_preprocess_args():
    """CLI args for preprocess.py / get_graph.py (raw-data + output paths)."""
    parser = argparse.ArgumentParser(description="MIMIC-IV preprocessing / graph construction")
    parser.add_argument("--config", type=str, default="construct_graph/MIMIC4.yml",
                         help="Config yaml filename under ./configs/")
    parser.add_argument("--data_path", type=str, default=None,
                         help="Override the raw MIMIC-IV hosp/ directory path (config['raw'])")
    parser.add_argument("--processed_path", type=str, default=None,
                         help="Override the preprocessed-output directory (config['processed_path'])")
    parser.add_argument("--graph_output_path", type=str, default=None,
                         help="Override the graph-output directory (config['graph_output_path'])")
    return parser.parse_args()


def apply_preprocess_overrides(config, args):
    if args.data_path is not None:
        config["raw"] = args.data_path
    if args.processed_path is not None:
        config["processed_path"] = args.processed_path
    if args.graph_output_path is not None:
        config["graph_output_path"] = args.graph_output_path
    return config


def parse_train_args():
    """CLI args for main.py (hyperparameter overrides on top of the yaml config)."""
    parser = argparse.ArgumentParser(description="Train the HGT Task A/B model")
    parser.add_argument("--config", type=str, default="HGT_TaskAB_MIMIC4.yml",
                         help="Config yaml filename under ./configs/")
    parser.add_argument("--lr", type=float, default=None, help="Override optimizer.lr")
    parser.add_argument("--batch_size", type=int, default=None, help="Override train.batch_size")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.num_epochs")
    parser.add_argument("--hidden_dim", type=int, default=None, help="Override GNN.hidden_dim")
    parser.add_argument("--focal_gamma", type=float, default=None, help="Override train.focal_gamma (Task B)")
    parser.add_argument("--gpu_ids", type=str, default=None, help="Override gpu_ids")
    return parser.parse_args()


def apply_train_overrides(config, args):
    if args.lr is not None:
        config["optimizer"]["lr"] = args.lr
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.epochs is not None:
        config["train"]["num_epochs"] = args.epochs
    if args.hidden_dim is not None:
        config["GNN"]["hidden_dim"] = args.hidden_dim
    if args.focal_gamma is not None:
        config["train"]["focal_gamma"] = args.focal_gamma
    if args.gpu_ids is not None:
        config["gpu_ids"] = args.gpu_ids
    return config
