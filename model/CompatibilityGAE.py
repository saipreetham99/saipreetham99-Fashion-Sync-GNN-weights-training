import tensorflow as tf
from .layers import GCN, MLPDecoder


class CompatibilityGAE(tf.keras.Model):
    def __init__(self, hidden, num_support, dropout=0., batch_norm=False, init='def', **kwargs):
        super(CompatibilityGAE, self).__init__(**kwargs)

        self.gcn_layers = []
        for l in range(len(hidden)):
            self.gcn_layers.append(GCN(output_dim=hidden[l],
                                       num_support=num_support,
                                       act=tf.nn.relu,
                                       use_bias=not batch_norm,
                                       dropout=dropout,
                                       use_batch_norm=batch_norm,
                                       init=init))

        self.decoder = MLPDecoder(dropout=0.,
                                  act=lambda x: x,
                                  n_out=1,
                                  use_bias=True)

    def call(self, inputs, training=False):
        features, supports, r_indices, c_indices = inputs

        x = features
        for layer in self.gcn_layers:
            x = layer((x, supports), training=training)

        # x is now the node embeddings

        output = self.decoder((x, r_indices, c_indices), training=training)

        return output
