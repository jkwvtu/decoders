import tensorflow as tf
from neural.gf_ops import GFAlgebraTF, fwht


class GFDenseLayer(tf.keras.layers.Layer):
    """
    Полносвязный слой нейросети над конечным полем Галуа GF(2^m).
    Вход:  тензор распределений (batch_size, d_in, q)
    Выход: тензор распределений (batch_size, d_out, q)
    """
    def __init__(self, d_out: int, gf_algebra: GFAlgebraTF, activation: str = "inv", tau: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.d_out = d_out
        self.gf_tf = gf_algebra
        self.q = gf_algebra.q
        self.activation_type = activation
        self.tau = tf.Variable(tau, trainable=False, dtype=tf.float32)

    def build(self, input_shape):
        d_in = input_shape[1]
        self.w_logits = self.add_weight(
            name="w_logits",
            shape=(d_in, self.d_out, self.q),
            initializer=tf.keras.initializers.RandomNormal(stddev=1.0),
            trainable=True
        )
        self.b_logits = self.add_weight(
            name="b_logits",
            shape=(self.d_out, self.q),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.5),
            trainable=True
        )

    def call(self, inputs, training=None):
        w_prob = tf.nn.softmax(self.w_logits / self.tau, axis=-1)  # (d_in, d_out, q)
        b_prob = tf.nn.softmax(self.b_logits / self.tau, axis=-1)  # (d_out, q)

        # Попарное умножение в GF(2^m): (batch, d_in, 1, q) x (1, d_in, d_out, q) -> (batch, d_in, d_out, q)
        x_exp = tf.expand_dims(inputs, axis=2)
        w_exp = tf.expand_dims(w_prob, axis=0)
        prod_prob = self.gf_tf.mul_simplex(x_exp, w_exp)

        # Суммирование всех d_in входов и смещения b через FWHT-спектр
        spec_prod = fwht(prod_prob)                          # (batch, d_in, d_out, q)
        spec_sum = tf.reduce_prod(spec_prod, axis=1)         # (batch, d_out, q)
        spec_bias = fwht(b_prob)                             # (d_out, q)

        total_spec = spec_sum * tf.expand_dims(spec_bias, axis=0)
        z_prob = fwht(total_spec) / tf.cast(self.q, tf.float32)

        # Численная стабилизация симплекса
        z_prob = tf.nn.relu(z_prob)
        z_prob = z_prob / (tf.reduce_sum(z_prob, axis=-1, keepdims=True) + 1e-12)

        if self.activation_type == "inv":
            return self.gf_tf.inv_simplex(z_prob)
        return z_prob