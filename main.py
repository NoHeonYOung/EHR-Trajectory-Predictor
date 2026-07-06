import random
import torch

from trainers import TaskABTrainer
from utils import load_config
from cli_args import parse_train_args, apply_train_overrides

# Set seed
seed = 612
random.seed(seed)
torch.manual_seed(seed)


def main():
    args = parse_train_args()
    config = load_config(args.config)
    config = apply_train_overrides(config, args)

    if config["train_type"] == "task-ab":
        trainer = TaskABTrainer(config)
    else:
        raise NotImplementedError("This type of model is not implemented")

    trainer.train()


if __name__ == "__main__":
    main()
