import numpy as np
import tensorflow as tf

from core.bch_exact import ExactBCH
from neural.gf_ops import GFAlgebraTF
from neural.gf_decoder import BCHGaloisBridge, DifferentiableChienSearch


class FrobeniusLayer(tf.keras.layers.Layer):
    """Автоморфизм Фробениуса в GF(2^m): z -> z^(2^power)."""
    def __init__(self, gf_tf: GFAlgebraTF, power: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.gf = gf_tf.gf
        self.q = gf_tf.q
        perm = np.zeros(self.q, dtype=np.int32)
        for x in range(self.q):
            val = x
            for _ in range(power):
                val = self.gf.mul(val, val)
            perm[val] = x
        self.inv_perm = tf.constant(perm, dtype=tf.int32)

    def call(self, inputs):
        return tf.gather(inputs, self.inv_perm, axis=-1)


class GFPairwiseLayer(tf.keras.layers.Layer):
    """Парный алгебраический слой над GF(2^m): (u + v), (u * v), (u * v^-1)."""
    def __init__(self, n_pairs: int, gf_tf: GFAlgebraTF, **kwargs):
        super().__init__(**kwargs)
        self.n_pairs = n_pairs
        self.gf_tf = gf_tf
        self.tau = tf.Variable(1.0, trainable=False, dtype=tf.float32)

    def build(self, input_shape):
        d_in = input_shape[1]
        self.sel_u = self.add_weight(
            name="sel_u", shape=(d_in, self.n_pairs),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.1), trainable=True
        )
        self.sel_v = self.add_weight(
            name="sel_v", shape=(d_in, self.n_pairs),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.1), trainable=True
        )

    def call(self, inputs):
        alpha_u = tf.nn.softmax(self.sel_u / self.tau, axis=0)
        alpha_v = tf.nn.softmax(self.sel_v / self.tau, axis=0)

        u = tf.einsum('biq,io->boq', inputs, alpha_u)
        v = tf.einsum('biq,io->boq', inputs, alpha_v)

        out_add = self.gf_tf.add_simplex(u, v)
        out_mul = self.gf_tf.mul_simplex(u, v)
        out_div = self.gf_tf.mul_simplex(u, self.gf_tf.inv_simplex(v))

        return tf.concat([out_add, out_mul, out_div], axis=1)


class GFKeyEquationNet(tf.keras.Model):
    """
    Авторегрессионная алгебраическая нейросеть над GF(2^6):
    Сначала вычисляет (Lambda_1, Lambda_2), затем поверх них строит Lambda_3.
    """
    def __init__(self, bch: ExactBCH):
        super().__init__()
        self.bch = bch
        self.gf_tf = GFAlgebraTF(bch.gf)
        self.bridge = BCHGaloisBridge(bch)
        self.chien = DifferentiableChienSearch(self.bridge, self.gf_tf)
        self.tau = tf.Variable(1.0, trainable=False, dtype=tf.float32)

        self.frob_sq = FrobeniusLayer(self.gf_tf, power=1)
        self.blocks = [
            GFPairwiseLayer(n_pairs=6, gf_tf=self.gf_tf),  # -> +18 (29)
            GFPairwiseLayer(n_pairs=6, gf_tf=self.gf_tf),  # -> +18 (47)
            GFPairwiseLayer(n_pairs=6, gf_tf=self.gf_tf),  # -> +18 (65)
            GFPairwiseLayer(n_pairs=6, gf_tf=self.gf_tf),  # -> +18 (83)
        ]
        # Дополнительные 2 каскадных блока для вычисления Lambda_3 поверх Lambda_1, Lambda_2
        self.l3_block1 = GFPairwiseLayer(n_pairs=4, gf_tf=self.gf_tf)  # +12
        self.l3_block2 = GFPairwiseLayer(n_pairs=4, gf_tf=self.gf_tf)  # +12

        self.head_12 = None
        self.head_3 = None

    def set_temperature(self, tau_val: float):
        self.tau.assign(tau_val)
        for blk in self.blocks:
            blk.tau.assign(tau_val)
        self.l3_block1.tau.assign(tau_val)
        self.l3_block2.tau.assign(tau_val)

    def build(self, input_shape):
        # Выход (Lambda_1, Lambda_2) из 83 признаков
        self.head_12 = self.add_weight(
            name="head_12", shape=(83, 2),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.1), trainable=True
        )
        # Выход Lambda_3 из расширенного банка: 83 + 2 (lam_12) + 12 + 12 = 109 признаков
        self.head_3 = self.add_weight(
            name="head_3", shape=(109, 1),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.1), trainable=True
        )
        super().build(input_shape)

    def predict_lambdas(self, s_probs):
        batch_sz = tf.shape(s_probs)[0]
        c0 = tf.broadcast_to(tf.one_hot(0, depth=64, dtype=tf.float32)[None, None, :], [batch_sz, 1, 64])
        c1 = tf.broadcast_to(tf.one_hot(1, depth=64, dtype=tf.float32)[None, None, :], [batch_sz, 1, 64])

        s_sq = self.frob_sq(s_probs)
        s_inv = self.gf_tf.inv_simplex(s_probs)
        bank = tf.concat([c0, c1, s_probs, s_sq, s_inv], axis=1)  # 11

        for blk in self.blocks:
            bank = tf.concat([bank, blk(bank)], axis=1)

        # Предсказание Lambda_1 и Lambda_2
        w12 = tf.nn.softmax(self.head_12 / self.tau, axis=0)
        lam_12 = tf.einsum('biq,ik->bkq', bank, w12)  # (batch, 2, 64)

        # Каскадное вычисление Lambda_3 с прямым доступом к lam_12
        bank_l3 = tf.concat([bank, lam_12], axis=1)    # 85
        h3_1 = self.l3_block1(bank_l3)                 # 12
        bank_l3 = tf.concat([bank_l3, h3_1], axis=1)   # 97
        h3_2 = self.l3_block2(bank_l3)                 # 12
        bank_l3 = tf.concat([bank_l3, h3_2], axis=1)   # 109

        w3 = tf.nn.softmax(self.head_3 / self.tau, axis=0)
        lam_3 = tf.einsum('biq,ik->bkq', bank_l3, w3)  # (batch, 1, 64)

        return tf.concat([lam_12, lam_3], axis=1)      # (batch, 3, 64)

    def call(self, s_probs, training=None):
        return self.predict_lambdas(s_probs)

    def decode_bits(self, s_probs):
        lam_probs = self.predict_lambdas(s_probs)
        lam_hard = tf.one_hot(tf.argmax(lam_probs, axis=-1), depth=64, dtype=tf.float32)
        p_err = self.chien(lam_hard)
        return (p_err > 0.5)


def compute_exact_lambdas(e_batch: np.ndarray, bch: ExactBCH) -> np.ndarray:
    gf = bch.gf
    n = bch.n
    lambdas = np.zeros((len(e_batch), 3), dtype=np.int32)
    for b in range(len(e_batch)):
        pos = np.where(e_batch[b] > 0.5)[0]
        locs = [gf.exp_table[(n - 1 - p) % 63] for p in pos]
        if len(locs) >= 1:
            l1 = 0
            for x in locs:
                l1 ^= x
            lambdas[b, 0] = l1
        if len(locs) >= 2:
            l2 = 0
            for i in range(len(locs)):
                for j in range(i + 1, len(locs)):
                    l2 ^= gf.mul(locs[i], locs[j])
            lambdas[b, 1] = l2
        if len(locs) == 3:
            lambdas[b, 2] = gf.mul(gf.mul(locs[0], locs[1]), locs[2])
    return lambdas


class TauAnnealingCallback(tf.keras.callbacks.Callback):
    def __init__(self, tau_start=1.0, tau_end=0.12, total_epochs=35):
        super().__init__()
        self.tau_start = tau_start
        self.tau_end = tau_end
        self.total = total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        frac = min(1.0, epoch / max(1, self.total - 1))
        tau = self.tau_start * ((self.tau_end / self.tau_start) ** frac)
        self.model.set_temperature(tau)


if __name__ == "__main__":
    print("=== ОБУЧЕНИЕ АВТОРЕГРЕССИОННОЙ GFKeyEquationNet (t=0..3) ===")
    bch = ExactBCH("bch_63_45")
    model = GFKeyEquationNet(bch)

    def gen_bch_dataset(n_samples, probs=(0.05, 0.15, 0.35, 0.45)):
        e = np.zeros((n_samples, 63), dtype=np.float32)
        for i in range(n_samples):
            w = np.random.choice([0, 1, 2, 3], p=probs)
            if w > 0:
                pos = np.random.choice(63, size=w, replace=False)
                e[i, pos] = 1.0
        s_idx = model.bridge.compute_hard_syndromes(e)
        s_oh = tf.one_hot(s_idx, depth=64, dtype=tf.float32).numpy()
        lam_true = compute_exact_lambdas(e, bch)
        return s_oh, lam_true, e

    X_tr, lam_tr, e_tr = gen_bch_dataset(16000, probs=(0.05, 0.15, 0.35, 0.45))
    X_val, lam_val, e_val = gen_bch_dataset(1500, probs=(0.10, 0.30, 0.30, 0.30))

    # Взвешенный loss [1.0, 1.5, 2.5] для приоритета Lambda_2 и Lambda_3
    lam_weights = tf.constant([1.0, 1.5, 2.5], dtype=tf.float32)[None, :]

    def galois_simplex_ce(y_true, y_pred):
        y_true_oh = tf.one_hot(tf.cast(y_true, tf.int32), depth=64, dtype=tf.float32)
        ce = -tf.reduce_sum(y_true_oh * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)), axis=-1)
        return tf.reduce_mean(ce * lam_weights)

    model(X_tr[:1])
    EPOCHS = 35
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3e-2, decay_steps=EPOCHS * (16000 // 256)
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_sched),
        loss=galois_simplex_ce,
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="lam_acc")]
    )

    model.fit(
        X_tr, lam_tr,
        validation_data=(X_val, lam_val),
        epochs=EPOCHS,
        batch_size=256,
        callbacks=[TauAnnealingCallback(tau_start=1.0, tau_end=0.12, total_epochs=EPOCHS)],
        verbose=1
    )

    lam_pred_probs = model.predict(X_val, batch_size=256, verbose=0)
    lam_pred_idx = np.argmax(lam_pred_probs, axis=-1)
    for k in range(3):
        acc_k = np.mean(lam_pred_idx[:, k] == lam_val[:, k])
        print(f"Точность предсказания Lambda_{k+1}: {acc_k:.4f}")

    e_pred = model.decode_bits(tf.constant(X_val)).numpy().astype(np.float32)
    for w in [0, 1, 2, 3]:
        mask = (np.sum(e_val, axis=1) == w)
        if np.any(mask):
            fer_w = np.mean(np.any(e_pred[mask] != e_val[mask], axis=1))
            print(f"  FER при w={w} ошибках: {fer_w:.4f}")

    ber = np.mean(e_pred != e_val)
    fer = np.mean(np.any(e_pred != e_val, axis=1))
    print(f"\nИтоги БЧХ(63,45) через GFKeyEquationNet + Chien: BER = {ber:.4e}, FER = {fer:.4e}")