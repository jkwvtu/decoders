import numpy as np
import tensorflow as tf

from core.bch_exact import ExactBCH
from neural.gf_ops import GFAlgebraTF, fwht


class BCHGaloisBridge:
    """
    Связывает двоичные кодовые слова / LLR кода БЧХ(63, 45)
    с пространством конечного поля Галуа GF(2^6).
    """
    def __init__(self, bch: ExactBCH):
        assert bch.code_type == "bch_63_45", "Пока настроено на БЧХ(63, 45)"
        self.bch = bch
        self.gf = bch.gf
        self.n = bch.n  # 63
        self.t = bch.t  # 3
        self.q = self.gf.order  # 64

        # 1. Предвычисляем константы синдромного преобразования: alpha^((n - 1 - i) * j)
        # для j in [1, 3, 5] (достаточно нечетных синдромов, т.к. S_{2j} = S_j^2 в GF(2^m))
        self.syndrome_orders = [1, 3, 5]
        # Форма: (3, 63)
        self.alpha_pows = np.zeros((len(self.syndrome_orders), self.n), dtype=np.int32)
        # Константы Ченя: beta_i = alpha^(-(n - 1 - i)) = alpha^((63 - (n - 1 - i)) % 63)
        self.chien_betas = np.zeros(self.n, dtype=np.int32)

        for i in range(self.n):
            deg = self.n - 1 - i
            for idx_j, j in enumerate(self.syndrome_orders):
                p = (deg * j) % (self.q - 1)
                self.alpha_pows[idx_j, i] = self.gf.exp_table[p]

            inv_deg = (-deg) % (self.q - 1)
            self.chien_betas[i] = self.gf.exp_table[inv_deg]

        # Проверяем ортогональность синдромов на порождающей матрице G
        self._verify_syndromes_on_G()

    def _verify_syndromes_on_G(self):
        for row in self.bch.G:
            s = self.compute_hard_syndromes(row[None, :])[0]
            assert np.all(s == 0), f"Ошибка индексации степеней! Ненулевой синдром на строке G: {s}"

    def compute_hard_syndromes(self, r_bits: np.ndarray) -> np.ndarray:
        """
        r_bits: (batch, 63) из {0, 1}
        Возвращает: (batch, 3) индексы элементов поля S_1, S_3, S_5 в GF(2^6)
        """
        # Так как сложение в GF(2^6) — это побитовый XOR:
        # S_j = XOR_{i: r_i == 1} alpha_pows[j, i]
        batch_size = r_bits.shape[0]
        syndromes = np.zeros((batch_size, len(self.syndrome_orders)), dtype=np.int32)
        for b in range(batch_size):
            active_idx = np.where(r_bits[b] != 0)[0]
            for j_idx in range(len(self.syndrome_orders)):
                val = 0
                for pos in active_idx:
                    val ^= self.alpha_pows[j_idx, pos]
                syndromes[b, j_idx] = val
        return syndromes

    def compute_soft_syndromes_tf(self, llr: tf.Tensor) -> tf.Tensor:
        """
        Вычисляет ТОЧНОЕ вероятностное распределение синдромов (S_1, S_3, S_5) на симплексе Delta^63
        из мягких канальных LLR с помощью FWHT-свёртки!
        Вход llr: (batch, 63)
        Выход:    (batch, 3, 64) — вероятности каждого из 64 значений поля для S_1, S_3, S_5.
        """
        # Вероятность того, что бит жесткого решения неверен: p_err = sigmoid(-|LLR|)
        # Примечание: если берем жесткий вектор r = (llr < 0), то e = c ^ r, S(r) = S(e).
        # Распределение каждого бита c_i: P(c_i = 1) = sigmoid(-llr_i)
        p1 = tf.nn.sigmoid(-llr)  # (batch, 63)
        p0 = 1.0 - p1             # (batch, 63)

        # Строим двухточечные распределения в GF(2^6) для каждого (j, i):
        # P_0 = 1 - p1 в индексе 0, P_alpha = p1 в индексе alpha_pows[j, i]
        batch_size = tf.shape(llr)[0]
        # Базисный one-hot для 0 и для alpha_pows:
        oh_zero = tf.one_hot(0, depth=self.q, dtype=tf.float32)                      # (64,)
        oh_alpha = tf.one_hot(self.alpha_pows, depth=self.q, dtype=tf.float32)       # (3, 63, 64)

        # Расширяем под батч: (batch, 3, 63, 64)
        p0_exp = p0[:, None, :, None]
        p1_exp = p1[:, None, :, None]
        dist_bits = p0_exp * oh_zero[None, None, None, :] + p1_exp * oh_alpha[None, :, :, :]

        # Сворачиваем все 63 бита в один синдром за один шаг через FWHT!
        spec = fwht(dist_bits)                         # (batch, 3, 63, 64)
        spec_prod = tf.reduce_prod(spec, axis=2)       # (batch, 3, 64)
        soft_syn = fwht(spec_prod) / float(self.q)     # (batch, 3, 64)
        soft_syn = tf.nn.relu(soft_syn)
        return soft_syn / (tf.reduce_sum(soft_syn, axis=-1, keepdims=True) + 1e-12)


class DifferentiableChienSearch(tf.keras.layers.Layer):
    """
    Точный дифференцируемый поиск Ченя на симплексе Delta^63.
    Принимает предсказанные распределения коэффициентов многочлена локаторов:
        Lambda(x) = 1 + Lambda_1 * x + Lambda_2 * x^2 + Lambda_3 * x^3
    Форма входа:  (batch, 3, 64) — распределения для Lambda_1, Lambda_2, Lambda_3
    Форма выхода: (batch, 63)    — вероятность P(Lambda(beta_i) == 0), т.е. ошибки в бите i!
    """
    def __init__(self, bridge: BCHGaloisBridge, gf_tf: GFAlgebraTF, **kwargs):
        super().__init__(**kwargs)
        self.bridge = bridge
        self.gf_tf = gf_tf
        self.n = bridge.n
        self.q = bridge.q

        # Предвычисляем матрицы умножения на константы beta_i, beta_i^2, beta_i^3:
        # Для фиксированного c in GF(2^6), умножение (p * c) — это просто перестановка элементов симплекса!
        # T_k[i, idx] = mul(idx, beta_i^k), форма (3, 63, 64)
        perm_indices = np.zeros((3, self.n, self.q), dtype=np.int32)
        for i in range(self.n):
            b1 = bridge.chien_betas[i]
            b2 = bridge.gf.mul(b1, b1)
            b3 = bridge.gf.mul(b2, b1)
            betas = [b1, b2, b3]
            for k in range(3):
                for val in range(self.q):
                    # Если исходное значение val, то val * beta_i^k попадает в res_val:
                    # Для gather по обратному индексу: p_out[res] = p_in[val] => res = val * beta => val = res * beta^(-1)
                    inv_beta = bridge.gf.inv(betas[k])
                    perm_indices[k, i, val] = bridge.gf.mul(val, inv_beta)

        self.perm_indices = tf.constant(perm_indices, dtype=tf.int32)
        self.oh_one = tf.constant(tf.one_hot(1, depth=self.q, dtype=tf.float32))  # (64,) константа 1

    def call(self, lambda_probs):
        # lambda_probs: (batch, 3, 64)
        # 1. Масштабируем Lambda_k на beta_i^k для всех 63 позиций через точную перестановку:
        # Вычисляем (batch, 3, 63, 64)
        terms = []
        for k in range(3):
            # lambda_probs[:, k, :] имеет форму (batch, 64)
            # perm_indices[k] имеет форму (63, 64)
            term_k = tf.gather(lambda_probs[:, k, :], self.perm_indices[k], axis=1)  # (batch, 63, 64)
            terms.append(term_k)

        # 2. Суммируем в GF(2^6): 1 ^ term_1 ^ term_2 ^ term_3 через FWHT!
        spec_one = fwht(self.oh_one)  # (64,)
        spec_total = spec_one[None, None, :]
        for term_k in terms:
            spec_total = spec_total * fwht(term_k)

        eval_probs = fwht(spec_total) / float(self.q)  # (batch, 63, 64)
        eval_probs = tf.nn.relu(eval_probs)
        eval_probs = eval_probs / (tf.reduce_sum(eval_probs, axis=-1, keepdims=True) + 1e-12)

        # 3. Корень многочлена локаторов: значение 0 в позиции индекса 0!
        p_error = eval_probs[:, :, 0]  # (batch, 63)
        return p_error


if __name__ == "__main__":
    print("=== ТЕСТ ИНТЕГРАЦИИ BCHGaloisBridge И DifferentiableChienSearch ===")
    bch = ExactBCH("bch_63_45")
    gf_tf = GFAlgebraTF(bch.gf)
    bridge = BCHGaloisBridge(bch)
    chien = DifferentiableChienSearch(bridge, gf_tf)

    print("1. Синдромы всех 45 строк порождающей матрицы G равны 0 — ПРОВЕРЕНО!")

    # 2. Проверка DifferentiableChienSearch на 2-битной ошибке (позиции 5 и 40)
    err_vec = np.zeros((1, 63), dtype=np.int32)
    err_vec[0, 5] = 1
    err_vec[0, 40] = 1

    # Истинные локаторы: X_1 = alpha^(62-5) = alpha^57, X_2 = alpha^(62-40) = alpha^22
    X1 = bch.gf.exp_table[62 - 5]
    X2 = bch.gf.exp_table[62 - 40]
    # Lambda(x) = (1 + X1*x)(1 + X2*x) = 1 + (X1 ^ X2)x + (X1*X2)x^2
    L1 = bch.gf.add(X1, X2)
    L2 = bch.gf.mul(X1, X2)
    L3 = 0

    lam_oh = tf.one_hot([[L1, L2, L3]], depth=64, dtype=tf.float32)  # (1, 3, 64)
    p_err_pred = chien(lam_oh).numpy()[0]
    detected = np.where(p_err_pred > 0.5)[0]
    print(f"2. Истинные позиции ошибок: [5, 40]")
    print(f"   Найдено через DifferentiableChienSearch: {detected.tolist()} "
          f"(вероятности: p[5]={p_err_pred[5]:.4f}, p[40]={p_err_pred[40]:.4f})")
    assert list(detected) == [5, 40]

    # 3. Проверка Soft Syndromes на высоком SNR (должны совпасть с hard syndromes)
    u = np.random.randint(0, 2, size=(1, 45))
    c = (u @ bch.G) % 2
    r = c.copy()
    r[0, 5] ^= 1
    r[0, 40] ^= 1
    # Переводим r в чистые LLR (+10 для 0, -10 для 1)
    llr = tf.constant((1.0 - 2.0 * r) * 10.0, dtype=tf.float32)
    soft_s = bridge.compute_soft_syndromes_tf(llr)
    hard_s = bridge.compute_hard_syndromes(r)[0]
    soft_argmax = tf.argmax(soft_s, axis=-1).numpy()[0]
    print(f"3. Hard syndrome (S1, S3, S5): {hard_s.tolist()}")
    print(f"   Soft syndrome argmax:       {soft_argmax.tolist()}")
    assert np.array_equal(hard_s, soft_argmax)
    print("✓ Все алгебраические компоненты БЧХ(63,45) над GF(2^6) полностью согласованы и дифференцируемы!")