"""
This script computes the compatibility score of each outfit, by processing each
outfit as an independent graph.
"""

import json
import tensorflow as tf
import argparse
import numpy as np
import scipy.sparse as sp
import time
from sklearn.metrics import roc_auc_score
from collections import namedtuple

from utils import get_degree_supports, sparse_to_tuple, normalize_nonsym_adj
from model.CompatibilityGAE import CompatibilityGAE
from dataloaders import DataLoaderPolyvore, DataLoaderFashionGen

def to_sparse_tensor(sparse_matrix):
    if not isinstance(sparse_matrix, sp.coo_matrix):
        sparse_matrix = sp.coo_matrix(sparse_matrix)
    sparse_tuple = sparse_to_tuple(sparse_matrix)
    return tf.SparseTensor(indices=sparse_tuple[0], values=sparse_tuple[1], dense_shape=sparse_tuple[2])


def compute_auc(preds, labels):
    return roc_auc_score(labels.astype(int), preds)

def test_compatibility(args):
    args = namedtuple("Args", args.keys())(*args.values())
    load_from = args.load_from
    config_file = load_from + '/results.json'

    with open(config_file) as f:
        config = json.load(f)

    # Dataloader
    DATASET = config['dataset']
    if DATASET == 'polyvore':
        # load dataset
        dl = DataLoaderPolyvore()
        orig_test_features, _, _, _, _ = dl.get_phase('test')
        dl.setup_test_compatibility(resampled=args.resampled)
    elif DATASET == 'fashiongen': # 'ssense' in original file, but 'fashiongen' in train.py
        dl = DataLoaderFashionGen()
        orig_test_features, _, _, _, _ = dl.get_phase('test')
        dl.setup_test_compatibility(resampled=args.resampled)
    else:
        raise NotImplementedError('A data loader for dataset {} does not exist'.format(DATASET))

    ADJ_SELF_CONNECTIONS = True

    def norm_adj(adj_to_norm):
        return normalize_nonsym_adj(adj_to_norm)

    # Normalize features
    _, mean, std = dl.normalize_features(dl.get_phase('train')[0], get_moments=True)
    test_features = dl.normalize_features(orig_test_features, mean=mean, std=std)
    test_features = tf.convert_to_tensor(test_features, dtype=tf.float32)

    model = CompatibilityGAE(
        hidden=config['hidden'],
        num_support=config['degree'] + 1,
        batch_norm=config['batch_norm']
    )

    checkpoint = tf.train.Checkpoint(model=model)
    status = checkpoint.restore(tf.train.latest_checkpoint(load_from))
    status.expect_partial() # to avoid errors from optimizer not being restored

    prob_act = tf.nn.sigmoid

    count = 0
    preds = []
    labels = []

    K = args.k
    for outfit in dl.comp_outfits:
        before_item = time.time()
        items, score = outfit

        num_new = test_features.shape[0]
        new_adj = sp.csr_matrix((num_new, num_new)) # no connections

        if args.k > 0:
            available_adj = dl.test_adj.copy().tolil()
            i = 0
            for idx_from in items[:-1]:
                for idx_to in items[i+1:]:
                    available_adj[idx_to, idx_from] = 0
                    available_adj[idx_from, idx_to] = 0
                i += 1
            available_adj = available_adj.tocsr()
            available_adj.eliminate_zeros()

        if args.subset: # use only a subset (of size 3) of the outfit
            items = np.random.choice(items, 3, replace=False)

        # predict edges between the items
        query_r = []
        query_c = []
        i = 0
        for idx_from in items[:-1]:
            for idx_to in items[i+1:]:
                query_r.append(idx_from)
                query_c.append(idx_to)
            i += 1

        if args.k > 0 and 'G' not in locals():
            from utils import Graph
            G = Graph(available_adj)

        if args.k > 0:
            nodes_to_expand = np.unique(items)
            for node in nodes_to_expand:
                edges = G.run_K_BFS(node, K)
                for edge in edges:
                    u, v = edge
                    new_adj[u, v] = 1
                    new_adj[v, u] = 1

        query_r = tf.convert_to_tensor(np.array(query_r), dtype=tf.int32)
        query_c = tf.convert_to_tensor(np.array(query_c), dtype=tf.int32)

        new_adj = new_adj.tocsr()

        new_support = get_degree_supports(new_adj, config['degree'], adj_self_con=ADJ_SELF_CONNECTIONS, verbose=False)
        for i in range(1, len(new_support)):
            new_support[i] = norm_adj(new_support[i])

        new_support_sp = [to_sparse_tensor(sup) for sup in new_support]

        inputs = (test_features, new_support_sp, query_r, query_c)
        pred = model(inputs, training=False)
        pred = prob_act(pred)

        predicted_score = tf.reduce_mean(pred).numpy()
        print("[{}] Mean scores between outfit: {:.4f}, label: {}".format(count, predicted_score, score))
        print("Total Elapsed: {:.4f}".format(time.time() - before_item))
        count += 1

        preds.append(predicted_score)
        labels.append(score)

    preds = np.array(preds)
    labels = np.array(labels)

    AUC = compute_auc(preds, labels)

    print('The AUC compat score is: {}'.format(AUC))
    print("mean positive prediction: {}".format(preds[labels.astype(bool)].mean()))
    print("mean negative prediction: {}".format(preds[np.logical_not(labels.astype(bool))].mean()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-lf", "--load_from", type=str,
                    required=True, help="Model used.")
    parser.add_argument('-subset', '--subset', dest='subset', action='store_true',
                        help='Use only a subset of the nodes that form the outfit (3 of them) and use the others as connections')
    parser.add_argument('-resampled', '--resampled', dest='resampled', action='store_true',
                        help='Use the resampled test, where the invalid outfits are harder.')
    parser.add_argument("-k", type=int, default=1,
                    help="K used for the variable number of edges case")
    args = parser.parse_args()
    test_compatibility(vars(args))
