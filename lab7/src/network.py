"""
Штучна нейронна мережа "в сирому вигляді": усі шари, прямий та зворотний
прохід, функції активації та функція втрат реалізовані власними матричними
операціями NumPy. Жодних бібліотек глибинного навчання не використовується.

Архітектура (повнозв'язна мережа прямого поширення):
    вхід  x  : (N, 63)   - бінарний растр 7 x 9
    шар 1    : z1 = x W1 + b1,  a1 = ReLU(z1),  W1: (63, H)
    шар 2    : z2 = a1 W2 + b2, y_hat = softmax(z2),  W2: (H, K)
"""

import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def softmax(z):
    """Стійкий до переповнення softmax (зсув на максимум по рядку)."""
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


class RawNeuralNetwork:
    """Повнозв'язна нейромережа, синтезована виключно на матричних операціях."""

    def __init__(self, n_inputs, n_hidden, n_outputs,
                 learning_rate=0.1, momentum=0.9, l2=1e-4, seed=42):
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.l2 = l2
        self.seed = seed

        rng = np.random.default_rng(seed)
        # Ініціалізація Хе: W ~ N(0, 2 / n_in) - зберігає дисперсію сигналу
        # для ReLU-активації та запобігає симетричному старту нейронів.
        self.params = {
            "W1": rng.standard_normal((n_inputs, n_hidden)) * np.sqrt(2.0 / n_inputs),
            "b1": np.zeros((1, n_hidden)),
            "W2": rng.standard_normal((n_hidden, n_outputs)) * np.sqrt(2.0 / n_hidden),
            "b2": np.zeros((1, n_outputs)),
        }
        # Швидкості для інерційного оновлення ваг (SGD + momentum)
        self.velocity = {key: np.zeros_like(value) for key, value in self.params.items()}

        self.Z1 = None
        self.A1 = None
        self.A2 = None

    # ---------------------------------------------------------------- forward
    def forward(self, x):
        """Прямий прохід: матричне множення, зсув, ReLU, softmax."""
        W1, b1, W2, b2 = (self.params[k] for k in ("W1", "b1", "W2", "b2"))
        self.Z1 = x @ W1 + b1
        self.A1 = relu(self.Z1)
        self.Z2 = self.A1 @ W2 + b2
        self.A2 = softmax(self.Z2)
        return self.A2

    # ------------------------------------------------------------------ loss
    def compute_loss(self, x, y_onehot):
        """Категорична крос-ентропія + L2-регуляризація."""
        y_hat = self.forward(x)
        eps = 1e-12
        cross_entropy = -np.mean(np.sum(y_onehot * np.log(y_hat + eps), axis=1))
        l2_penalty = 0.5 * self.l2 * (
            np.sum(self.params["W1"] ** 2) + np.sum(self.params["W2"] ** 2)
        )
        return float(cross_entropy + l2_penalty)

    # --------------------------------------------------------------- backward
    def backward(self, x, y_onehot):
        """Зворотне поширення помилки: аналітичні градієнти для усіх ваг."""
        n = x.shape[0]
        W2 = self.params["W2"]

        # для softmax + крос-ентропії градієнт по логітах має простий вигляд
        dZ2 = (self.A2 - y_onehot) / n
        dW2 = self.A1.T @ dZ2 + self.l2 * W2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (self.Z1 > 0.0)            # похідна ReLU
        dW1 = x.T @ dZ1 + self.l2 * self.params["W1"]
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    # ----------------------------------------------------------------- train
    def train(self, x_train, y_train_onehot, epochs, x_val=None, y_val=None, report_every=500):
        """Повнобатчевий градієнтний спуск з інерцією (momentum)."""
        history = {"loss": [], "train_acc": [], "val_acc": []}
        y_labels = np.argmax(y_train_onehot, axis=1)

        for epoch in range(1, epochs + 1):
            loss = self.compute_loss(x_train, y_train_onehot)
            grads = self.backward(x_train, y_train_onehot)

            for key in self.params:
                self.velocity[key] = self.momentum * self.velocity[key] + grads[key]
                self.params[key] -= self.learning_rate * self.velocity[key]

            train_acc = float(np.mean(self.predict(x_train) == y_labels))
            history["loss"].append(loss)
            history["train_acc"].append(train_acc)
            if x_val is not None:
                history["val_acc"].append(float(np.mean(self.predict(x_val) == y_val)))

            if report_every and (epoch == 1 or epoch % report_every == 0 or epoch == epochs):
                print(f"[TRAIN] епоха {epoch:>5}: loss = {loss:.5f}, "
                      f"train acc = {train_acc * 100:.2f}%")
        return history

    # --------------------------------------------------------------- predict
    def predict_proba(self, x):
        return self.forward(x)

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)
