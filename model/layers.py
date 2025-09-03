from .initializations import weight_variable_random_uniform, weight_variable_he_init, bias_variable_zero
import tensorflow as tf


class Dense(tf.keras.layers.Layer):
    """Dense layer"""
    def __init__(self, output_dim, dropout=0., act=tf.nn.relu,
                 use_bias=False, use_batch_norm=False, **kwargs):
        super(Dense, self).__init__(**kwargs)

        self.output_dim = output_dim
        self.dropout_rate = dropout
        self.act = act
        self.use_bias = use_bias
        self.use_batch_norm = use_batch_norm

        self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
        if self.use_batch_norm:
            self.batch_norm = tf.keras.layers.BatchNormalization()

    def build(self, input_shape):
        self.weights_var = self.add_weight(
            name='weights',
            shape=(input_shape[-1], self.output_dim),
            initializer=weight_variable_random_uniform(),
            trainable=True
        )
        if self.use_bias and not self.use_batch_norm:
            self.bias_var = self.add_weight(
                name='bias',
                shape=(self.output_dim,),
                initializer=bias_variable_zero(),
                trainable=True
            )

    def call(self, inputs, training=False):
        x = self.dropout(inputs, training=training)
        x = tf.matmul(x, self.weights_var)

        if self.use_bias and not self.use_batch_norm:
            x += self.bias_var

        x = self.act(x)

        if self.use_batch_norm:
            x = self.batch_norm(x, training=training)

        return x


class GCN(tf.keras.layers.Layer):
    """Graph convolution layer for multiple degree adjacencies"""
    def __init__(self, output_dim, num_support, dropout=0.,
                 act=tf.nn.relu, use_bias=False, use_batch_norm=False, init='def', **kwargs):
        super(GCN, self).__init__(**kwargs)

        if init == 'def':
            self.initializer = weight_variable_random_uniform()
        else:
            self.initializer = weight_variable_he_init()

        self.output_dim = output_dim
        self.num_support = num_support
        self.dropout_rate = dropout
        self.act = act
        self.use_bias = use_bias
        self.use_batch_norm = use_batch_norm

        self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
        if self.use_batch_norm:
            self.batch_norm = tf.keras.layers.BatchNormalization()

    def build(self, input_shape):
        features_shape = input_shape[0]
        self.weights_vars = [self.add_weight(name=f'weights_{i}',
                                            shape=(features_shape[-1], self.output_dim),
                                            initializer=self.initializer,
                                            trainable=True)
                           for i in range(self.num_support)]

        if self.use_bias:
            self.bias_var = self.add_weight(name='bias',
                                           shape=(self.output_dim,),
                                           initializer=bias_variable_zero(),
                                           trainable=True)

    def call(self, inputs, training=False):
        features, supports = inputs

        x = self.dropout(features, training=training)

        supports_agg = []
        for i in range(self.num_support):
            w = self.weights_vars[i]
            # multiply feature matrices with weights
            tmp = tf.matmul(x, w)
            support = supports[i]
            # then multiply with rating matrices
            supports_agg.append(tf.sparse.matmul(support, tmp))

        z = tf.add_n(supports_agg)

        if self.use_bias:
            z = tf.nn.bias_add(z, self.bias_var)

        outputs = self.act(z)

        if self.use_batch_norm:
            outputs = self.batch_norm(outputs, training=training)

        return outputs


class MLPDecoder(tf.keras.layers.Layer):
    """
    MLP-based decoder model layer for edge-prediction.
    """
    def __init__(self, dropout=0., act=lambda x: x, n_out=1, use_bias=False, **kwargs):
        super(MLPDecoder, self).__init__(**kwargs)

        self.dropout_rate = dropout
        self.act = act
        self.n_out = n_out
        self.use_bias = use_bias

        self.dropout = tf.keras.layers.Dropout(self.dropout_rate)

    def build(self, input_shape):
        node_embeddings_shape = input_shape[0]
        self.weights_var = self.add_weight(
            name='weights',
            shape=(node_embeddings_shape[-1], self.n_out),
            initializer=weight_variable_random_uniform(),
            trainable=True
        )
        if self.use_bias:
            self.bias_var = self.add_weight(
                name='bias',
                shape=(self.n_out,),
                initializer=bias_variable_zero(),
                trainable=True
            )

    def call(self, inputs, training=False):
        node_embeddings, r_indices, c_indices = inputs

        node_embeddings = self.dropout(node_embeddings, training=training)

        row_inputs = tf.gather(node_embeddings, r_indices)
        col_inputs = tf.gather(node_embeddings, c_indices)

        diff = tf.abs(row_inputs - col_inputs)

        outputs = tf.matmul(diff, self.weights_var)

        if self.use_bias:
            outputs += self.bias_var

        if self.n_out == 1:
            outputs = tf.squeeze(outputs, axis=-1)

        outputs = self.act(outputs)
        return outputs
