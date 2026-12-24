"""AdaBoost + decision stump chỉ dùng NumPy, và bộ phân loại tầng (cascade).

Nhãn vào: 0 (non-face), 1 (face). Bên trong đổi sang -1/+1.
alpha_t = 0.5 * learning_rate * ln((1 - e_t) / e_t)
w_i <- w_i * exp(-alpha_t * y_i * h_t(x_i)), rồi chuẩn hóa tổng bằng 1.
"""
import numpy as np


class AdaBoostNumpy:
    def __init__(self, n_estimators=100, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.where(np.asarray(y) == 1, 1.0, -1.0)
        n, d = X.shape
        # Sắp xếp một lần, dùng lại cho mọi vòng boosting
        order = np.argsort(X, axis=0, kind="stable")
        Xs = np.take_along_axis(X, order, axis=0)
        valid = Xs[1:] > Xs[:-1]          # chỉ cắt giữa hai giá trị khác nhau
        ys = y[order]
        w = np.full(n, 1.0 / n)
        stumps = []
        for _ in range(self.n_estimators):
            ws = w[order]
            pos = np.cumsum(ws * (ys > 0), axis=0)[:-1]
            neg = np.cumsum(ws * (ys < 0), axis=0)[:-1]
            total_neg = w[y < 0].sum()
            # polarity +1: đoán face khi x > ngưỡng
            err = pos + (total_neg - neg)
            err_pos = np.where(valid, err, np.inf)
            err_neg = np.where(valid, 1.0 - err, np.inf)
            i_p, i_n = np.argmin(err_pos), np.argmin(err_neg)
            if err_pos.flat[i_p] <= err_neg.flat[i_n]:
                polarity, flat, e = 1.0, i_p, err_pos.flat[i_p]
            else:
                polarity, flat, e = -1.0, i_n, err_neg.flat[i_n]
            if not e < 0.5:
                break
            row, j = np.unravel_index(flat, err.shape)
            thr = (float(Xs[row, j]) + float(Xs[row + 1, j])) / 2
            e = max(float(e), 1e-10)
            alpha = 0.5 * self.learning_rate * np.log((1 - e) / e)
            h = np.where(X[:, j] > thr, polarity, -polarity)
            w *= np.exp(-alpha * y * h)
            w /= w.sum()
            stumps.append((int(j), thr, polarity, float(alpha)))
        if not stumps:
            raise ValueError("Không tìm được stump nào tốt hơn đoán ngẫu nhiên")
        self.stumps_ = stumps
        return self

    def staged_decision_function(self, X):
        X = np.asarray(X, dtype=np.float32)
        score = np.zeros(len(X))
        for j, thr, polarity, alpha in self.stumps_:
            score += alpha * np.where(X[:, j] > thr, polarity, -polarity)
            yield score.copy()

    def decision_function(self, X):
        for score in self.staged_decision_function(X):
            pass
        return score

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class Cascade:
    """Mỗi tầng loại sớm non-face; tầng sau học từ các non-face còn lọt qua.

    Ngưỡng từng tầng chọn trên tập validation để giữ >= stage_recall khuôn mặt.
    """
    def __init__(self, stage_sizes=(10, 30, 100), stage_recall=0.995):
        self.stage_sizes = stage_sizes
        self.stage_recall = stage_recall

    def fit(self, X_train, y_train, X_val, y_val):
        self.stages_ = []
        keep = np.ones(len(y_train), dtype=bool)
        for size in self.stage_sizes:
            if len(np.unique(y_train[keep])) < 2:
                break
            model = AdaBoostNumpy(size).fit(X_train[keep], y_train[keep])
            face = model.decision_function(X_val[y_val == 1])
            thr = float(np.quantile(face, 1 - self.stage_recall, method="lower"))
            self.stages_.append((model, thr))
            passed = model.decision_function(X_train) >= thr
            keep &= (y_train == 1) | passed
        return self

    def predict(self, X):
        alive = np.arange(len(X))
        for model, thr in self.stages_:
            if len(alive) == 0:
                break
            alive = alive[model.decision_function(X[alive]) >= thr]
        out = np.zeros(len(X), dtype=int)
        out[alive] = 1
        return out
