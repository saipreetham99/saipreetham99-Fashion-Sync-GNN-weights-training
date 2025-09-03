import tensorflow as tf

def weight_variable_he_init():
    """MSRA or He init"""
    return tf.keras.initializers.VarianceScaling(scale=2.0, mode='fan_in', distribution='truncated_normal')

def weight_variable_random_uniform():
    """Create a weight variable with variables drawn from a
    random uniform distribution. Parameters used are taken from paper by
    Xavier Glorot and Yoshua Bengio:
    http://jmlr.org/proceedings/papers/v9/glorot10a/glorot10a.pdf"""
    return tf.keras.initializers.GlorotUniform()

def bias_variable_zero():
    """Create a bias variable initialized as zero."""
    return tf.keras.initializers.Zeros()
