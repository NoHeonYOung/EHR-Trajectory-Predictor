import pickle

import torch


def load_graph(graph_path, labels_path, temporal_features_path, splits_path, feat_dim=128):
    with open(graph_path, 'rb') as inp:
        g = pickle.Unpickler(inp).load()

    with open(labels_path, 'rb') as inp:
        labels = pickle.Unpickler(inp).load()

    with open(temporal_features_path, 'rb') as inp:
        temporal_feat = pickle.Unpickler(inp).load()

    with open(splits_path, 'rb') as inp:
        splits = pickle.Unpickler(inp).load()

    for tp in g.ntypes:
        n_nodes = g.num_nodes(tp)
        g.nodes[tp].data["feat"] = torch.randn(n_nodes, feat_dim)

    train_masks = {t: splits[t]["train"] for t in splits}
    val_masks = {t: splits[t]["val"] for t in splits}
    test_masks = {t: splits[t]["test"] for t in splits}

    return g, labels, temporal_feat, train_masks, val_masks, test_masks
