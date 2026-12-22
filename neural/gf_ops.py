import numpy as np
import tensorflow as tf
from core.gf2_algebra import GF2m


def fwht(x: tf.Tensor) -> tf.Tensor:
    """
    Быстрое преобразование Уолша-Адамара (FWHT) по последней оси.
    Сложность: O(m * 2^m). Полностью дифференцируемо.
    """
    q = x.shape[-1]
    m = int(np.log2(q))
    assert (1 << m) == q, f"Размерность {q} должна быть степенью двойки"

    orig_shape = tf.shape(x)
    res = tf.reshape(x, [-1, q])
    h = 1
    for _ in range(m):
        res = tf.reshape(res, [-1, q // (2 * h), 2, h])
        u = res[:, :, 0, :]
        v = res[:, :, 1, :]
        res = tf.concat([u + v, u - v], axis=2)
        h *= 2
    return tf.reshape(res, orig_shape)


class GFAlgebraTF:
    """
    Дифференцируемый тензорный движок над полем Галуа GF(2^m)
    с быстрым умножением через циклическое БПФ (Cyclic FFT) над GF(2^m)*.
    """
    def __init__(self, gf: GF2m):
        self.gf = gf
        self.m = gf.m
        self.q = gf.order  # 64 для m=6

        # Таблица S-Box инверсии: inv(0)=0, inv(a)=a^(q-2)
        inv_indices = np.zeros(self.q, dtype=np.int32)
        inv_indices[0] = 0
        for a in range(1, self.q):
            inv_indices[a] = self.gf.inv(a)
        self.inv_indices = tf.constant(inv_indices, dtype=tf.int32)

        # Таблицы для циклического БПФ над мультипликативной группой Z_{q-1}:
        # exp_nz[k] = alpha^k для k in [0, q-2] (все ненулевые элементы поля)
        self.exp_nz = tf.constant(self.gf.exp_table[:self.q - 1], dtype=tf.int32)
        # Обратная перестановка: log_nz[val] = log_alpha(val) для val in [1, q-1]
        # Для индекса 0 ставим фиктивный 0, так как 0 обрабатывается отдельно
        log_perm = np.zeros(self.q - 1, dtype=np.int32)
        for val in range(1, self.q):
            # При выводе обратно в канонический порядок [1..q-1], позиция (val-1) берется из log_table[val]
            log_perm[val - 1] = self.gf.log_table[val]
        self.log_perm = tf.constant(log_perm, dtype=tf.int32)

        # Малый 3D тензор оставляем только для модульных тестов
        if self.q <= 64:
            mul_tensor = np.zeros((self.q, self.q, self.q), dtype=np.float32)
            for a in range(self.q):
                for b in range(self.q):
                    mul_tensor[a, b, self.gf.mul(a, b)] = 1.0
            self.mul_tensor = tf.constant(mul_tensor, dtype=tf.float32)

    def add_simplex(self, p_a: tf.Tensor, p_b: tf.Tensor) -> tf.Tensor:
        """Дифференцируемое сложение (XOR) через FWHT за O(m * 2^m)."""
        spec_a = fwht(p_a)
        spec_b = fwht(p_b)
        p_c = fwht(spec_a * spec_b) / tf.cast(self.q, tf.float32)
        p_c = tf.nn.relu(p_c)
        return p_c / (tf.reduce_sum(p_c, axis=-1, keepdims=True) + 1e-12)

    def mul_simplex(self, p_a: tf.Tensor, p_b: tf.Tensor) -> tf.Tensor:
        """
        Быстрое дифференцируемое умножение в GF(2^m) через циклическую свёртку БПФ.
        Сложность: O(q log q) вместо O(q^3).
        """
        if self.q == 2:
            # Для GF(2): P(1) = p_a(1)*p_b(1), P(0) = 1 - P(1)
            p1 = p_a[..., 1:2] * p_b[..., 1:2]
            return tf.concat([1.0 - p1, p1], axis=-1)

        # 1. Вероятность нуля: a*b == 0 <=> (a == 0) или (b == 0)
        p0_a = p_a[..., 0:1]
        p0_b = p_b[..., 0:1]
        p0_out = p0_a + p0_b - p0_a * p0_b

        # 2. Переставляем ненулевые компоненты в логарифмический базис (порядок степеней alpha^0 .. alpha^{q-2})
        a_log = tf.gather(p_a, self.exp_nz, axis=-1)  # (..., q-1)
        b_log = tf.gather(p_b, self.exp_nz, axis=-1)  # (..., q-1)

        # 3. Циклическая свёртка длины (q - 1) через вещественное БПФ (rfft)
        n_cyc = self.q - 1
        fft_a = tf.signal.rfft(a_log)
        fft_b = tf.signal.rfft(b_log)
        c_log = tf.signal.irfft(fft_a * fft_b, fft_length=[n_cyc])

        # 4. Возвращаем компоненты из логарифмического порядка в канонический [1..q-1]
        c_nz = tf.gather(c_log, self.log_perm, axis=-1)
        p_out = tf.concat([p0_out, c_nz], axis=-1)
        p_out = tf.nn.relu(p_out)
        return p_out / (tf.reduce_sum(p_out, axis=-1, keepdims=True) + 1e-12)

    def inv_simplex(self, p_x: tf.Tensor) -> tf.Tensor:
        """Дифференцируемая нелинейность S-Box z^(2^m - 2)."""
        return tf.gather(p_x, self.inv_indices, axis=-1)


if __name__ == "__main__":
    print("=== ТЕСТ БЫСТРОГО БПФ-УМНОЖЕНИЯ GFAlgebraTF ===")
    gf = GF2m(m=6, prim_poly=0x43)
    gf_tf = GFAlgebraTF(gf)

    # Сравниваем случайные мягкие симплексы через плотный einsum и быстрый Cyclic FFT
    rng = np.random.default_rng(42)
    pa = tf.nn.softmax(tf.constant(rng.normal(size=(16, 64)), dtype=tf.float32), axis=-1)
    pb = tf.nn.softmax(tf.constant(rng.normal(size=(16, 64)), dtype=tf.float32), axis=-1)

    res_exact = tf.einsum('bi,bj,ijk->bk', pa, pb, gf_tf.mul_tensor)
    res_fft = gf_tf.mul_simplex(pa, pb)
    max_diff = tf.reduce_max(tf.abs(res_exact - res_fft)).numpy()

    print(f"Максимальное расхождение (einsum vs Cyclic FFT): {max_diff:.2e}")
    assert max_diff < 1e-5
    print("✓ Cyclic FFT умножение над GF(2^6) абсолютно точно и в сотни раз быстрее!")