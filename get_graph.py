from preprocess import Preprocessor
from construct_graph import GraphConstructor
from utils import load_config
from cli_args import parse_preprocess_args, apply_preprocess_overrides


def main():
    args = parse_preprocess_args()
    config = load_config(args.config)
    config = apply_preprocess_overrides(config, args)

    preprocessor = Preprocessor(config)
    preprocessor.run()

    graph_constructor = GraphConstructor(config)
    graph_constructor.load_processed()
    graph_constructor.construct_graph()

    temporal_feat, labels = graph_constructor.build_temporal_features_and_labels(
        preprocessor.temporal_feature_cols
    )
    splits = graph_constructor.build_splits()

    graph_constructor.save_graph()
    graph_constructor.save_temporal_features(temporal_feat)
    graph_constructor.save_labels(labels)
    graph_constructor.save_splits(splits)


if __name__ == '__main__':
    main()
