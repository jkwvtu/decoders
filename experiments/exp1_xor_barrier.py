import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from core.gf2_algebra import GF2m
from neural.gf_ops import GFAlgebraTF, fwht
from neural.gf_layers import GFDenseLayer


# ==============================================================================
# МОДЕЛИ (Model Subclassing для полной совместимости с Keras 3)
# ==============================================================================

class GFLinearAlgebraModel(tf.keras.Model):
    """
    GF-NN над полем GF(2^6): учит неизвестное алгебраическое преобразование
    y = (c_1 * x_1) ^ (c_2 * x_2) ^ b с нуля без знания весов.
    """
    def __init__(self, gf_tf: GFAlgebraTF):
        super().__init__()
        self.gf_tf = gf_tf
        self.gf_dense = GFDenseLayer(d_out=1, gf_algebra=gf_tf, activation="none", tau=0.4)

    def call(self, inputs, training=None):
        # inputs: целые элементы поля формы (batch, 2)
        x_simplex = tf.one_hot(tf.cast(inputs, tf.int32), depth=self.gf_tf.q, dtype=tf.float32)
        out_simplex = self.gf_dense(x_simplex, training=training)  # (batch, 1, 64)
        return out_simplex[:, 0, :]  # (batch, 64)


class GFParityCheckModel(tf.keras.Model):
    """
    GF-NN над полем GF(2): решает 28-битный XOR (строка матрицы H кода БЧХ)
    через FWHT-редукцию с обучаемыми весами ребер.
    """
    def __init__(self):
        super().__init__()
        gf2 = GF2m(m=1, prim_poly=0x3)
        self.gf2_tf = GFAlgebraTF(gf2)
        # Обучаемые логиты уверенности включения ребра (инициализация > 0)
        self.edge_logits = self.add_weight(
            name="edge_logits",
            shape=(28,),
            initializer=tf.keras.initializers.RandomUniform(minval=0.8, maxval=2.0),
            trainable=True
        )

    def call(self, inputs, training=None):
        # inputs: биты формы (batch, 28) in {0, 1}
        p_edge = tf.nn.sigmoid(self.edge_logits)  # вероятность w_i = 1
        # Распределение входа x_i * w_i на симплексе GF(2): [P(0), P(1)]
        p1 = inputs * tf.expand_dims(p_edge, axis=0)
        p0 = 1.0 - p1
        x_simplex = tf.stack([p0, p1], axis=-1)  # (batch, 28, 2)

        # Точная свёртка всех 28 бит через FWHT
        spec = fwht(x_simplex)                   # (batch, 28, 2)
        spec_prod = tf.reduce_prod(spec, axis=1) # (batch, 2)
        z_prob = fwht(spec_prod) / 2.0           # (batch, 2)
        z_prob = tf.clip_by_value(z_prob, 1e-7, 1.0)
        return z_prob / tf.reduce_sum(z_prob, axis=-1, keepdims=True)


# ==============================================================================
# ЭКСПЕРИМЕНТ 1A: 28-БИТНЫЙ ПАРИТЕТ (XOR-БАРЬЕР БЧХ)
# ==============================================================================

def run_exp_1a():
    print("\n=== ЭКСПЕРИМЕНТ 1А: 28-БИТНЫЙ ПАРИТЕТ (MLP vs GF-NN) ===")
    N_BITS = 28
    X_train = np.random.randint(0, 2, size=(12000, N_BITS)).astype(np.float32)
    y_train = (np.sum(X_train, axis=1) % 2).astype(np.int32)
    X_val = np.random.randint(0, 2, size=(2000, N_BITS)).astype(np.float32)
    y_val = (np.sum(X_val, axis=1) % 2).astype(np.int32)

    # 1. Классический MLP (3 слоя, ReLU)
    mlp = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(N_BITS,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    mlp.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("-> Обучение Classic MLP (ReLU)...")
    hist_mlp = mlp.fit(X_train, y_train, validation_data=(X_val, y_val),
                       epochs=30, batch_size=256, verbose=0)
    print(f"   Финальная точность MLP (28-бит XOR): {hist_mlp.history['val_accuracy'][-1]:.4f}")

    # 2. GF-NN над GF(2) через FWHT
    gf_parity = GFParityCheckModel()
    gf_parity.compile(optimizer=tf.keras.optimizers.Adam(5e-2),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("-> Обучение GF-NN (FWHT над GF(2))...")
    hist_gf = gf_parity.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=30, batch_size=256, verbose=0)
    print(f"   Финальная точность GF-NN (28-бит XOR): {hist_gf.history['val_accuracy'][-1]:.4f}")
    return hist_mlp, hist_gf


# ==============================================================================
# ЭКСПЕРИМЕНТ 1Б: ОБУЧЕНИЕ ПОЛИНОМУ В GF(2^6) С НУЛЯ (БЕЗ ЗНАНИЯ КОЭФФИЦИЕНТОВ)
# ==============================================================================

def run_exp_1b():
    print("\n=== ЭКСПЕРИМЕНТ 1Б: ПОИСК СЕКРЕТНЫХ ВЕСОВ В GF(2^6) ===")
    gf = GF2m(m=6, prim_poly=0x43)
    gf_tf = GFAlgebraTF(gf)

    # Секретная формула: y = (19 * x1) ^ (47 * x2) ^ 7  в поле GF(2^6)
    c1, c2, bias = 19, 47, 7

    def make_gf_data(n):
        X = np.random.randint(0, 64, size=(n, 2), dtype=np.int32)
        y = np.array([gf.add(gf.add(gf.mul(c1, a), gf.mul(c2, b)), bias) for a, b in X], dtype=np.int32)
        return X, y

    X_tr, y_tr = make_gf_data(10000)
    X_val, y_val = make_gf_data(2000)

    # Для MLP подаем бинарное представление (12 бит: 6 бит на x1, 6 бит на x2)
    def to_bits(X):
        bits = np.zeros((len(X), 12), dtype=np.float32)
        for i in range(6):
            bits[:, i] = (X[:, 0] >> i) & 1
            bits[:, 6 + i] = (X[:, 1] >> i) & 1
        return bits

    mlp_gf = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(12,)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dense(64, activation='softmax')
    ])
    mlp_gf.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                   loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    print("-> Обучение Classic MLP (12 бит -> 64 класса)...")
    hist_mlp_b = mlp_gf.fit(to_bits(X_tr), y_tr, validation_data=(to_bits(X_val), y_val),
                            epochs=40, batch_size=256, verbose=0)
    print(f"   Финальная точность MLP в GF(2^6): {hist_mlp_b.history['val_accuracy'][-1]:.4f}")

    # GF-NN со случайной инициализацией весов (используем logits -> loss)
    gf_model = GFLinearAlgebraModel(gf_tf)
    # Используем явный цикл с вычислением вероятностного кросс-энтропийного loss: -log(p_target)
    def prob_loss(y_true, y_pred):
        y_true_int = tf.cast(tf.squeeze(y_true), tf.int32)
        idx = tf.stack([tf.range(tf.shape(y_true_int)[0]), y_true_int], axis=1)
        p_target = tf.gather_nd(y_pred, idx)
        return -tf.reduce_mean(tf.math.log(tf.clip_by_value(p_target, 1e-7, 1.0)))

    gf_model.compile(optimizer=tf.keras.optimizers.Adam(1e-1),
                     loss=prob_loss, metrics=['accuracy'])
    print("-> Обучение GFDenseLayer (случайная инициализация в GF(2^6))...")
    hist_gf_b = gf_model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                             epochs=40, batch_size=256, verbose=0)
    print(f"   Финальная точность GF-NN в GF(2^6): {hist_gf_b.history['val_accuracy'][-1]:.4f}")

    # Проверим, угадала ли сеть секретные веса c1=19, c2=47, bias=7!
    w_est = tf.argmax(gf_model.gf_dense.w_logits[:, 0, :], axis=-1).numpy()
    b_est = tf.argmax(gf_model.gf_dense.b_logits[0, :]).numpy()
    print(f"   Истинные параметры: c1={c1}, c2={c2}, bias={bias}")
    print(f"   Выученные GF-NN:    c1={w_est[0]}, c2={w_est[1]}, bias={b_est}")
    return hist_mlp_b, hist_gf_b


if __name__ == "__main__":
    os.makedirs("experiments", exist_ok=True)
    h_mlp_a, h_gf_a = run_exp_1a()
    h_mlp_b, h_gf_b = run_exp_1b()

    # Сохраняем двойной график для отчёта и презентации
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(h_mlp_a.history['val_accuracy'], label='Classic MLP (ReLU, R)', linestyle='--', linewidth=2, color='crimson')
    ax1.plot(h_gf_a.history['val_accuracy'], label='GF-NN (FWHT над GF(2))', linewidth=2.5, color='green')
    ax1.set_title('Тест А: 28-битный паритет (проверка БЧХ)', fontsize=12)
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Точность (Val Accuracy)')
    ax1.set_ylim(0.45, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(h_mlp_b.history['val_accuracy'], label='Classic MLP (12 бит -> 64 кл.)', linestyle='--', linewidth=2, color='crimson')
    ax2.plot(h_gf_b.history['val_accuracy'], label='GF-NN (GFDenseLayer в GF(2^6))', linewidth=2.5, color='blue')
    ax2.set_title('Тест Б: Поиск весов в GF(2^6) с нуля', fontsize=12)
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Точность (Val Accuracy)')
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("experiments/exp1_xor_barrier.png", dpi=300)
    print("\n✓ График сохранён в experiments/exp1_xor_barrier.png")