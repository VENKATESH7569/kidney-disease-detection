import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kidney_detection.cnn import Conv2D, Dense, MaxPool2D, SimpleCNN, softmax
from kidney_detection.data import (CLASSES, generate_dataset, generate_image,
                                   train_test_split)
from kidney_detection.metrics import (accuracy, confusion_matrix,
                                      per_class_scores)
from kidney_detection.preprocess import (augment, normalise, prepare_batch,
                                         resize_bilinear)


class TestData(unittest.TestCase):
    def test_image_shape_and_range(self):
        rng = np.random.default_rng(0)
        for label in range(len(CLASSES)):
            img = generate_image(label, rng)
            self.assertEqual(img.shape, (64, 64))
            self.assertGreaterEqual(float(img.min()), 0.0)
            self.assertLessEqual(float(img.max()), 1.0)

    def test_generator_is_deterministic(self):
        X1, y1 = generate_dataset(per_class=5, seed=42)
        X2, y2 = generate_dataset(per_class=5, seed=42)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_dataset_is_balanced(self):
        _, y = generate_dataset(per_class=10, seed=1)
        for label in range(len(CLASSES)):
            self.assertEqual(int((y == label).sum()), 10)

    def test_invalid_label_raises(self):
        with self.assertRaises(ValueError):
            generate_image(9, np.random.default_rng(0))

    def test_split_is_stratified(self):
        X, y = generate_dataset(per_class=50, seed=2)
        _, y_train, _, y_test = train_test_split(X, y, test_fraction=0.2)
        self.assertEqual(len(y_train), 160)
        self.assertEqual(len(y_test), 40)
        for label in range(len(CLASSES)):
            self.assertEqual(int((y_test == label).sum()), 10)


class TestPreprocess(unittest.TestCase):
    def test_resize_shape(self):
        img = np.random.default_rng(0).random((64, 64)).astype(np.float32)
        self.assertEqual(resize_bilinear(img, 32, 32).shape, (32, 32))
        self.assertEqual(resize_bilinear(img, 16, 48).shape, (16, 48))

    def test_resize_constant_image_stays_constant(self):
        img = np.full((64, 64), 0.5, dtype=np.float32)
        out = resize_bilinear(img, 32, 32)
        np.testing.assert_allclose(out, 0.5, atol=1e-6)

    def test_normalise_zero_mean_unit_std(self):
        img = np.random.default_rng(0).random((32, 32)).astype(np.float32)
        out = normalise(img)
        self.assertAlmostEqual(float(out.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(out.std()), 1.0, places=5)

    def test_augment_preserves_shape_and_values(self):
        img = np.arange(16, dtype=np.float32).reshape(4, 4)
        out = augment(img, np.random.default_rng(0))
        self.assertEqual(out.shape, (4, 4))
        np.testing.assert_array_equal(np.sort(out.ravel()),
                                      np.sort(img.ravel()))

    def test_prepare_batch_shape(self):
        X, _ = generate_dataset(per_class=3, seed=3)
        batch = prepare_batch(X, size=32)
        self.assertEqual(batch.shape, (12, 32, 32, 1))


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_conv_output_shape(self):
        conv = Conv2D(8, 3, 1, self.rng)
        out = conv.forward(self.rng.normal(size=(2, 32, 32, 1)))
        self.assertEqual(out.shape, (2, 32, 32, 8))

    def test_maxpool_output_shape(self):
        pool = MaxPool2D()
        out = pool.forward(self.rng.normal(size=(2, 32, 32, 8)))
        self.assertEqual(out.shape, (2, 16, 16, 8))

    def test_dense_output_shape(self):
        dense = Dense(16, 4, self.rng)
        self.assertEqual(dense.forward(np.ones((3, 16))).shape, (3, 4))

    def test_softmax_rows_sum_to_one(self):
        probs = softmax(self.rng.normal(size=(5, 4)))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)

    def test_conv_gradient_check(self):
        rng = np.random.default_rng(5)
        conv = Conv2D(2, 3, 1, rng)
        X = rng.normal(size=(1, 5, 5, 1))
        dout = rng.normal(size=(1, 5, 5, 2))

        def loss():
            return float((conv.forward(X) * dout).sum())

        conv.forward(X)
        conv.backward(dout)
        analytic = conv.dW.copy()
        eps = 1e-6
        numeric = np.zeros_like(conv.W)
        it = np.nditer(conv.W, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = conv.W[idx]
            conv.W[idx] = original + eps
            plus = loss()
            conv.W[idx] = original - eps
            minus = loss()
            conv.W[idx] = original
            numeric[idx] = (plus - minus) / (2 * eps)
            it.iternext()
        np.testing.assert_allclose(analytic, numeric, atol=1e-5)

    def test_model_forward_shape(self):
        model = SimpleCNN()
        logits = model.forward(np.zeros((2, 32, 32, 1)))
        self.assertEqual(logits.shape, (2, 4))


class TestTrainingAndMetrics(unittest.TestCase):
    def test_training_reduces_loss(self):
        X, y = generate_dataset(per_class=40, seed=11)
        X_train, y_train, X_test, y_test = train_test_split(X, y)
        Xtr = prepare_batch(X_train, 32)
        Xte = prepare_batch(X_test, 32)
        model = SimpleCNN()
        history = model.fit(Xtr, y_train, epochs=6, X_val=Xte,
                            y_val=y_test)
        self.assertLess(history[-1]["loss"], history[0]["loss"])

    def test_save_and_load_roundtrip(self):
        model = SimpleCNN()
        X = np.random.default_rng(0).normal(size=(2, 32, 32, 1))
        before = model.predict_proba(X)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.npz")
            model.save(path)
            loaded = SimpleCNN.load(path)
        np.testing.assert_allclose(before, loaded.predict_proba(X))

    def test_accuracy_and_confusion_matrix(self):
        y_true = np.array([0, 1, 2, 3, 3])
        y_pred = np.array([0, 1, 1, 3, 2])
        self.assertAlmostEqual(accuracy(y_true, y_pred), 0.6)
        cm = confusion_matrix(y_true, y_pred, 4)
        self.assertEqual(cm.sum(), 5)
        self.assertEqual(cm[3, 2], 1)
        self.assertEqual(cm[2, 1], 1)

    def test_per_class_scores(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1])
        rows = per_class_scores(y_true, y_pred, ["A", "B"])
        self.assertAlmostEqual(rows[0]["precision"], 1.0)
        self.assertAlmostEqual(rows[0]["recall"], 0.5)
        self.assertAlmostEqual(rows[1]["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
