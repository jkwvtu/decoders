import os
import time
import numpy as np
import tensorflow as tf

from core.bch_exact import ExactBCH
from core.channel import CommunicationChannel
from baselines.berlekamp_massey import BerlekampMasseyDecoder
from baselines.classic_bp import ClassicMinSumBP
from baselines.osd import OSDDecoder
from neural.ew_gnn import EW_GNN
from neural.neural_min_sum import NeuralMinSum
from neural.gf_bch_net import GFKeyEquationNet, compute_exact_lambdas, TauAnnealingCallback
from simulation.monte_carlo import run_monte_carlo
from simulation.plot_results import plot_ber_fer_curves


def get_or_train_gf_nn(bch: ExactBCH, weights_path="weights_gf_nn.weights.h5") -> GFKeyEquationNet:
    model = GFKeyEquationNet(bch)
    dummy_s = tf.one_hot([[0, 0, 0]], depth=64, dtype=tf.float32)
    _ = model(dummy_s)

    if os.path.exists(weights_path):
        print(f"-> Найдены сохраненные веса {weights_path}, загружаем...")
        model.load_weights(weights_path)
        model.set_temperature(0.12)
        return model

    print(f"-> Файл {weights_path} не найден. Запускаем обучение GFKeyEquationNet (35 эпох)...")
    n_tr, n_val = 16000, 1500

    def gen_ds(n_samples, probs):
        e = np.zeros((n_samples, 63), dtype=np.float32)
        for i in range(n_samples):
            w = np.random.choice([0, 1, 2, 3], p=probs)
            if w > 0:
                pos = np.random.choice(63, size=w, replace=False)
                e[i, pos] = 1.0
        s_idx = model.bridge.compute_hard_syndromes(e)
        s_oh = tf.one_hot(s_idx, depth=64, dtype=tf.float32).numpy()
        lam_true = compute_exact_lambdas(e, bch)
        return s_oh, lam_true

    X_tr, lam_tr = gen_ds(n_tr, probs=(0.05, 0.15, 0.35, 0.45))
    X_val, lam_val = gen_ds(n_val, probs=(0.10, 0.30, 0.30, 0.30))

    lam_weights = tf.constant([1.0, 1.5, 2.5], dtype=tf.float32)[None, :]

    def galois_simplex_ce(y_true, y_pred):
        y_true_oh = tf.one_hot(tf.cast(y_true, tf.int32), depth=64, dtype=tf.float32)
        ce = -tf.reduce_sum(y_true_oh * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)), axis=-1)
        return tf.reduce_mean(ce * lam_weights)

    EPOCHS = 35
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3e-2, decay_steps=EPOCHS * (n_tr // 256)
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_sched),
        loss=galois_simplex_ce,
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="lam_acc")]
    )
    model.fit(
        X_tr, lam_tr,
        validation_data=(X_val, lam_val),
        epochs=EPOCHS, batch_size=256,
        callbacks=[TauAnnealingCallback(tau_start=1.0, tau_end=0.12, total_epochs=EPOCHS)],
        verbose=1
    )

    model.save_weights(weights_path)
    print(f"✓ Веса успешно сохранены в {weights_path}")
    return model


class GFNNDecoderWrapper:
    """
    Обёртка для GFKeyEquationNet (жёсткий и мягкий Chase-p режимы)
    с быстрым векторизованным вычислением синдромов и проверкой ортогональности H.
    """
    def __init__(self, model: GFKeyEquationNet, H: np.ndarray, chase_p: int = 0):
        self.model = model
        self.H_T = H.T.astype(np.int8)
        self.chase_p = chase_p
        # Предвычисляем степени alpha^((62-i)*j) для мгновенного XOR: (63, 3)
        self.alpha_pows_T = model.bridge.alpha_pows.T  # (63, 3)

    def _fast_syndromes(self, bits: np.ndarray) -> np.ndarray:
        """Быстрое вычисление синдромов (batch, 3) без Python-циклов по битам."""
        batch_sz = bits.shape[0]
        synd = np.zeros((batch_sz, 3), dtype=np.int32)
        for j in range(3):
            # Выбираем ненулевые биты и делаем XOR по строкам
            active = bits[:, :, None] * self.alpha_pows_T[None, :, j:j + 1]  # (batch, 63, 1)
            # Побитовый XOR через reduce
            res = np.bitwise_xor.reduce(active[:, :, 0].astype(np.int32), axis=1)
            synd[:, j] = res
        return synd

    @tf.function
    def _infer_bits(self, s_oh):
        return self.model.decode_bits(s_oh)

    def decode_hard(self, llr_batch: np.ndarray) -> np.ndarray:
        r = (llr_batch < 0).astype(np.int8)
        # Fast-Path: нулевой бинарный синдром сразу пропускаем
        has_err = np.any((r @ self.H_T) % 2 != 0, axis=1)
        decoded = np.copy(r)
        if not np.any(has_err):
            return decoded

        r_err = r[has_err]
        s_idx = self._fast_syndromes(r_err)
        s_oh = tf.one_hot(s_idx, depth=64, dtype=tf.float32)
        e_pred = self._infer_bits(s_oh).numpy().astype(np.int8)

        c_cand = r_err ^ e_pred
        # Принимаем коррекцию только если она обнуляет проверочный синдром
        valid = np.all((c_cand @ self.H_T) % 2 == 0, axis=1)
        res_err = np.where(valid[:, None], c_cand, r_err)
        decoded[has_err] = res_err
        return decoded

    def decode_soft_chase(self, llr_batch: np.ndarray) -> np.ndarray:
        """
        Мягкое декодирование GF-NN (Chase-p): тестирует 2^p переворотов наименее
        надежных бит параллельно в одном батче и выбирает ML-кандидата.
        """
        r = (llr_batch < 0).astype(np.int8)
        has_err = np.any((r @ self.H_T) % 2 != 0, axis=1)
        decoded = np.copy(r)
        if not np.any(has_err):
            return decoded

        llr_err = llr_batch[has_err]
        r_err = r[has_err]
        m_err = r_err.shape[0]
        n_cand = 1 << self.chase_p

        # Находим p наименее надёжных бит для каждого блока
        weak_idx = np.argsort(np.abs(llr_err), axis=1)[:, :self.chase_p]  # (m_err, p)

        # Генерируем 2^p кандидатов r_cand: (m_err, n_cand, 63)
        r_cands = np.repeat(r_err[:, None, :], n_cand, axis=1)
        for c_id in range(n_cand):
            for bit_k in range(self.chase_p):
                if (c_id >> bit_k) & 1:
                    rows = np.arange(m_err)
                    cols = weak_idx[:, bit_k]
                    r_cands[rows, c_id, cols] ^= 1

        flat_r = r_cands.reshape(-1, 63)
        s_idx = self._fast_syndromes(flat_r)
        s_oh = tf.one_hot(s_idx, depth=64, dtype=tf.float32)
        e_pred = self._infer_bits(s_oh).numpy().astype(np.int8)

        flat_c = flat_r ^ e_pred
        valid_mask = np.all((flat_c @ self.H_T) % 2 == 0, axis=1).reshape(m_err, n_cand)
        c_cands = flat_c.reshape(m_err, n_cand, 63)

        # Корреляционная метрика максимального правдоподобия: sum (1 - 2*c) * llr
        scores = np.sum((1.0 - 2.0 * c_cands) * llr_err[:, None, :], axis=-1)
        scores = np.where(valid_mask, scores, -1e9)

        best_id = np.argmax(scores, axis=1)
        has_valid = np.any(valid_mask, axis=1)
        best_c = c_cands[np.arange(m_err), best_id]
        decoded[has_err] = np.where(has_valid[:, None], best_c, r_err)
        return decoded

    def __call__(self, llr_batch: np.ndarray) -> np.ndarray:
        if self.chase_p > 0:
            return self.decode_soft_chase(llr_batch)
        return self.decode_hard(llr_batch)


if __name__ == "__main__":
    os.makedirs("experiments", exist_ok=True)
    bch = ExactBCH("bch_63_45")
    channel = CommunicationChannel(bch.n, bch.k, G=bch.G)

    # 1. Инициализация / обучение GF-NN
    gf_model = get_or_train_gf_nn(bch, weights_path="weights_gf_nn.weights.h5")
    gf_hard_dec = GFNNDecoderWrapper(gf_model, bch.H, chase_p=0)
    gf_soft_dec = GFNNDecoderWrapper(gf_model, bch.H, chase_p=3)  # 8 кандидатов на блок

    # 2. Инициализация классических и прошлых нейросетевых декодеров
    bm_dec = BerlekampMasseyDecoder(bch)
    bp_dec = ClassicMinSumBP(bch.H, num_iter=20)
    osd_dec = OSDDecoder(bch.G, order=1)

    snr_grid = np.arange(2.0, 6.25, 0.75)
    target_fer = 35

    ber_res, fer_res = {}, {}

    print("\n[1/6] Berlekamp-Massey (Hard)...")
    ber_res['Berlekamp-Massey (Hard)'], fer_res['Berlekamp-Massey (Hard)'] = run_monte_carlo(
        bm_dec.decode, channel, snr_grid, target_fer=target_fer
    )

    print("\n[2/6] Classic Min-Sum BP (20 it)...")
    ber_res['Classic Min-Sum (20 it)'], fer_res['Classic Min-Sum (20 it)'] = run_monte_carlo(
        bp_dec.decode, channel, snr_grid, target_fer=target_fer
    )

    # Подгружаем сохраненный Neural Min-Sum (если веса подходят)
    if os.path.exists("weights_nms.weights.h5"):
        try:
            nms_model = NeuralMinSum(bch.H, num_iter=8)
            nms_model.load_weights("weights_nms.weights.h5")
            print("\n[3/6] Neural Min-Sum (8 it)...")
            ber_res['Neural Min-Sum (8 it)'], fer_res['Neural Min-Sum (8 it)'] = run_monte_carlo(
                lambda x: (nms_model(x)[-1].numpy() < 0).astype(int), channel, snr_grid, target_fer=target_fer
            )
        except Exception as e:
            print(f"Пропущен Neural Min-Sum (несовместимость весов): {e}")

    print("\n[4/6] GF-NN (Hard Syndrome, GF(2^6))...")
    ber_res['GF-NN Hard (GF(2^6))'], fer_res['GF-NN Hard (GF(2^6))'] = run_monte_carlo(
        gf_hard_dec, channel, snr_grid, target_fer=target_fer
    )

    print("\n[5/6] Soft GF-NN (Chase-3 + GF(2^6))...")
    ber_res['Soft GF-NN (Chase-3, GF(2^6))'], fer_res['Soft GF-NN (Chase-3, GF(2^6))'] = run_monte_carlo(
        gf_soft_dec, channel, snr_grid, target_fer=target_fer
    )

    print("\n[6/6] OSD-1 (ML Bound)...")
    ber_res['OSD-1 (ML Bound)'], fer_res['OSD-1 (ML Bound)'] = run_monte_carlo(
        osd_dec.decode, channel, snr_grid, target_fer=target_fer
    )

    plot_ber_fer_curves(
        snr_grid=snr_grid,
        ber_dict=ber_res,
        fer_dict=fer_res,
        title_prefix="BCH(63,45) GF-NN Benchmark",
        filename="experiments/exp2_bch_benchmark.png"
    )
    print("\n✓ Итоговый график сохранён в experiments/exp2_bch_benchmark.png!")