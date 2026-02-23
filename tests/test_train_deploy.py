"""
Test suite for Capstone: Train and Deploy a Neural Network.

Students: do NOT modify this file. These tests define the specification.
Run with: python -m pytest tests/ -v
"""

import math
import os
import tempfile

import pytest

from train_deploy import (
    CharLM,
    ConvLayer,
    MaxPoolLayer,
    MiniTensor,
    ModelSerializer,
    SimpleCNN,
    TextDataset,
)


# ---------------------------------------------------------------------------
# MiniTensor Tests
# ---------------------------------------------------------------------------

class TestMiniTensor:
    def test_shape(self):
        t = MiniTensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        assert t.shape == (3, 4)

    def test_shape_single_row(self):
        t = MiniTensor([[1, 2, 3]])
        assert t.shape == (1, 3)

    def test_invalid_empty_raises(self):
        with pytest.raises(ValueError):
            MiniTensor([])

    def test_invalid_jagged_raises(self):
        with pytest.raises(ValueError):
            MiniTensor([[1, 2], [3]])

    def test_invalid_empty_rows_raises(self):
        with pytest.raises(ValueError):
            MiniTensor([[], []])

    def test_getitem(self):
        t = MiniTensor([[10, 20], [30, 40]])
        assert t[0][0] == 10
        assert t[1][1] == 40

    def test_add_scalar(self):
        t = MiniTensor([[1, 2], [3, 4]])
        result = t.add(10)
        assert result.flatten() == [11, 12, 13, 14]

    def test_add_tensor(self):
        a = MiniTensor([[1, 2], [3, 4]])
        b = MiniTensor([[10, 20], [30, 40]])
        result = a.add(b)
        assert result.flatten() == [11, 22, 33, 44]

    def test_add_shape_mismatch_raises(self):
        a = MiniTensor([[1, 2]])
        b = MiniTensor([[1], [2]])
        with pytest.raises(ValueError):
            a.add(b)

    def test_multiply_scalar(self):
        t = MiniTensor([[1, 2], [3, 4]])
        result = t.multiply(3)
        assert result.flatten() == [3, 6, 9, 12]

    def test_multiply_tensor(self):
        a = MiniTensor([[2, 3], [4, 5]])
        b = MiniTensor([[10, 10], [10, 10]])
        result = a.multiply(b)
        assert result.flatten() == [20, 30, 40, 50]

    def test_matmul(self):
        a = MiniTensor([[1, 2, 3], [4, 5, 6]])
        b = MiniTensor([[7, 8], [9, 10], [11, 12]])
        result = a.matmul(b)
        assert result.shape == (2, 2)
        assert result[0][0] == 58   # 1*7 + 2*9 + 3*11
        assert result[0][1] == 64   # 1*8 + 2*10 + 3*12
        assert result[1][0] == 139  # 4*7 + 5*9 + 6*11
        assert result[1][1] == 154  # 4*8 + 5*10 + 6*12

    def test_matmul_incompatible_raises(self):
        a = MiniTensor([[1, 2]])
        b = MiniTensor([[1, 2]])
        with pytest.raises(ValueError):
            a.matmul(b)

    def test_transpose(self):
        t = MiniTensor([[1, 2, 3], [4, 5, 6]])
        result = t.transpose()
        assert result.shape == (3, 2)
        assert result[0][0] == 1
        assert result[0][1] == 4
        assert result[2][0] == 3
        assert result[2][1] == 6

    def test_apply(self):
        t = MiniTensor([[1, 4], [9, 16]])
        result = t.apply(math.sqrt)
        assert result.flatten() == [1.0, 2.0, 3.0, 4.0]

    def test_sum_all(self):
        t = MiniTensor([[1, 2], [3, 4]])
        assert t.sum_all() == 10.0

    def test_flatten(self):
        t = MiniTensor([[1, 2, 3], [4, 5, 6]])
        assert t.flatten() == [1, 2, 3, 4, 5, 6]

    def test_zeros(self):
        t = MiniTensor.zeros(3, 4)
        assert t.shape == (3, 4)
        assert all(v == 0 for v in t.flatten())

    def test_random_shape(self):
        t = MiniTensor.random(2, 5, seed=42)
        assert t.shape == (2, 5)

    def test_random_deterministic(self):
        t1 = MiniTensor.random(3, 3, seed=99)
        t2 = MiniTensor.random(3, 3, seed=99)
        assert t1.flatten() == t2.flatten()

    def test_random_values_in_range(self):
        t = MiniTensor.random(10, 10, seed=7)
        for v in t.flatten():
            assert -1 <= v <= 1


# ---------------------------------------------------------------------------
# ConvLayer Tests
# ---------------------------------------------------------------------------

class TestConvLayer:
    def test_convolve_output_size(self):
        layer = ConvLayer(kernel_size=3, num_filters=1, seed=42)
        image = [[1.0] * 5 for _ in range(5)]
        kernel = MiniTensor([[1.0] * 3 for _ in range(3)])
        result = layer.convolve(image, kernel)
        assert len(result) == 3
        assert len(result[0]) == 3

    def test_convolve_known_values(self):
        """All-ones kernel sums the 3x3 patch."""
        layer = ConvLayer(kernel_size=3, num_filters=1, seed=0)
        image = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ]
        kernel = MiniTensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        result = layer.convolve(image, kernel)
        # Top-left 3x3 patch: 1+2+3+5+6+7+9+10+11 = 54
        assert result[0][0] == 54
        # Bottom-right 3x3 patch: 6+7+8+10+11+12+14+15+16 = 99
        assert result[1][1] == 99

    def test_forward_num_feature_maps(self):
        layer = ConvLayer(kernel_size=3, num_filters=2, seed=42)
        image = [[1.0] * 6 for _ in range(6)]
        maps = layer.forward(image)
        assert len(maps) == 2

    def test_forward_relu_applied(self):
        """After ReLU, no values should be negative."""
        layer = ConvLayer(kernel_size=3, num_filters=4, seed=42)
        image = [[float(i + j) for j in range(7)] for i in range(7)]
        maps = layer.forward(image)
        for fm in maps:
            for row in fm:
                for val in row:
                    assert val >= 0


# ---------------------------------------------------------------------------
# MaxPoolLayer Tests
# ---------------------------------------------------------------------------

class TestMaxPoolLayer:
    def test_pool_output_size(self):
        pool = MaxPoolLayer(pool_size=2)
        fm = [[float(i * 4 + j) for j in range(4)] for i in range(4)]
        result = pool.forward(fm)
        assert len(result) == 2
        assert len(result[0]) == 2

    def test_pool_known_values(self):
        pool = MaxPoolLayer(pool_size=2)
        fm = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ]
        result = pool.forward(fm)
        assert result[0][0] == 6    # max of [[1,2],[5,6]]
        assert result[0][1] == 8    # max of [[3,4],[7,8]]
        assert result[1][0] == 14   # max of [[9,10],[13,14]]
        assert result[1][1] == 16   # max of [[11,12],[15,16]]

    def test_pool_single_window(self):
        pool = MaxPoolLayer(pool_size=3)
        fm = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        result = pool.forward(fm)
        assert result == [[9]]


# ---------------------------------------------------------------------------
# SimpleCNN Tests
# ---------------------------------------------------------------------------

class TestSimpleCNN:
    def test_forward_output_size(self):
        cnn = SimpleCNN(input_size=8, num_classes=3, num_filters=2, seed=42)
        image = [[0.5] * 8 for _ in range(8)]
        probs = cnn.forward(image)
        assert len(probs) == 3

    def test_probabilities_sum_to_one(self):
        cnn = SimpleCNN(input_size=8, num_classes=4, num_filters=2, seed=42)
        image = [[float(i + j) / 20 for j in range(8)] for i in range(8)]
        probs = cnn.forward(image)
        assert abs(sum(probs) - 1.0) < 1e-6

    def test_predict_returns_int(self):
        cnn = SimpleCNN(input_size=8, num_classes=3, seed=42)
        image = [[0.1] * 8 for _ in range(8)]
        pred = cnn.predict(image)
        assert isinstance(pred, int)
        assert 0 <= pred < 3

    def test_train_step_returns_loss(self):
        cnn = SimpleCNN(input_size=8, num_classes=3, seed=42)
        image = [[0.5] * 8 for _ in range(8)]
        loss = cnn.train_step(image, true_class=1, learning_rate=0.01)
        assert isinstance(loss, float)
        assert loss > 0

    def test_forward_deterministic(self):
        cnn = SimpleCNN(input_size=8, num_classes=3, seed=42)
        image = [[0.5] * 8 for _ in range(8)]
        p1 = cnn.forward(image)
        p2 = cnn.forward(image)
        assert p1 == p2


# ---------------------------------------------------------------------------
# TextDataset Tests
# ---------------------------------------------------------------------------

class TestTextDataset:
    def test_vocab_from_text(self):
        ds = TextDataset("hello world", context_length=3)
        # Unique chars: ' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w' = 8
        assert ds.vocab_size == 8

    def test_encode_decode_roundtrip(self):
        ds = TextDataset("the quick brown fox", context_length=2)
        original = "the fox"
        encoded = ds.encode(original)
        decoded = ds.decode(encoded)
        assert decoded == original

    def test_context_target_pairs(self):
        text = "abcdef"
        ds = TextDataset(text, context_length=3)
        batches = list(ds.get_batches(100))  # one big batch
        # Total pairs = len(text) - context_length = 6 - 3 = 3
        # "abc"->d, "bcd"->e, "cde"->f
        contexts = batches[0][0]
        targets = batches[0][1]
        assert len(contexts) == 3
        assert all(len(ctx) == 3 for ctx in contexts)

    def test_get_batches_sizes(self):
        ds = TextDataset("abcdefghijklmnopqrstuvwxyz", context_length=2)
        batches = list(ds.get_batches(5))
        # 24 pairs total, batches of 5 → 5 batches (5,5,5,5,4)
        assert len(batches[0][0]) == 5
        assert len(batches[-1][0]) <= 5

    def test_encode_produces_ints(self):
        ds = TextDataset("hello", context_length=1)
        encoded = ds.encode("helo")
        assert all(isinstance(idx, int) for idx in encoded)


# ---------------------------------------------------------------------------
# CharLM Tests
# ---------------------------------------------------------------------------

class TestCharLM:
    def test_forward_output_size(self):
        lm = CharLM(vocab_size=10, context_length=3, hidden_size=8, seed=42)
        probs = lm.forward([0, 1, 2])
        assert len(probs) == 10

    def test_forward_sums_to_one(self):
        lm = CharLM(vocab_size=8, context_length=2, hidden_size=16, seed=42)
        probs = lm.forward([3, 5])
        assert abs(sum(probs) - 1.0) < 1e-6

    def test_forward_all_positive(self):
        lm = CharLM(vocab_size=8, context_length=2, hidden_size=16, seed=42)
        probs = lm.forward([0, 1])
        assert all(p > 0 for p in probs)

    def test_loss_positive(self):
        lm = CharLM(vocab_size=8, context_length=2, hidden_size=8, seed=42)
        loss_val = lm.loss([0, 1], 2)
        assert loss_val > 0

    def test_generate_length(self):
        ds = TextDataset("abcdefghij", context_length=3)
        lm = CharLM(vocab_size=ds.vocab_size, context_length=3,
                     hidden_size=8, seed=42)
        result = lm.generate("abc", length=10, dataset=ds, seed=99)
        assert len(result) == 10

    def test_generate_starts_with_input(self):
        ds = TextDataset("abcdefghij", context_length=3)
        lm = CharLM(vocab_size=ds.vocab_size, context_length=3,
                     hidden_size=8, seed=42)
        result = lm.generate("abc", length=8, dataset=ds, seed=99)
        assert result[:3] == "abc"

    def test_generate_deterministic(self):
        ds = TextDataset("abcdefghij", context_length=3)
        lm = CharLM(vocab_size=ds.vocab_size, context_length=3,
                     hidden_size=8, seed=42)
        r1 = lm.generate("abc", length=12, dataset=ds, seed=55)
        r2 = lm.generate("abc", length=12, dataset=ds, seed=55)
        assert r1 == r2

    def test_temperature_affects_output(self):
        """Different temperatures should generally produce different outputs."""
        ds = TextDataset("abcdefghijklmnop", context_length=3)
        lm = CharLM(vocab_size=ds.vocab_size, context_length=3,
                     hidden_size=8, seed=42)
        r_cold = lm.generate("abc", length=15, dataset=ds, temperature=0.1, seed=10)
        r_hot = lm.generate("abc", length=15, dataset=ds, temperature=2.0, seed=10)
        # With very different temperatures and enough length, outputs usually differ
        assert r_cold != r_hot

    def test_train_step_returns_loss(self):
        lm = CharLM(vocab_size=8, context_length=2, hidden_size=8, seed=42)
        avg_loss = lm.train_step([[0, 1], [2, 3]], [4, 5], learning_rate=0.01)
        assert isinstance(avg_loss, float)
        assert avg_loss > 0


# ---------------------------------------------------------------------------
# ModelSerializer Tests
# ---------------------------------------------------------------------------

class TestModelSerializer:
    def test_save_creates_file(self):
        cnn = SimpleCNN(input_size=8, num_classes=3, seed=42)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            ModelSerializer.save(cnn, path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_save_load_cnn_roundtrip(self):
        cnn = SimpleCNN(input_size=8, num_classes=3, num_filters=2, seed=42)
        image = [[0.5] * 8 for _ in range(8)]
        original_probs = cnn.forward(image)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            ModelSerializer.save(cnn, path)
            loaded = ModelSerializer.load(path, SimpleCNN,
                                          input_size=8, num_classes=3,
                                          num_filters=2, seed=0)
            loaded_probs = loaded.forward(image)
            for a, b in zip(original_probs, loaded_probs):
                assert abs(a - b) < 1e-10
        finally:
            os.unlink(path)

    def test_save_load_charlm_roundtrip(self):
        lm = CharLM(vocab_size=8, context_length=2, hidden_size=8, seed=42)
        context = [0, 1]
        original_probs = lm.forward(context)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            ModelSerializer.save(lm, path)
            loaded = ModelSerializer.load(path, CharLM,
                                          vocab_size=8, context_length=2,
                                          hidden_size=8, seed=0)
            loaded_probs = loaded.forward(context)
            for a, b in zip(original_probs, loaded_probs):
                assert abs(a - b) < 1e-10
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_cnn_training_reduces_loss(self):
        """Training for several steps should reduce the loss."""
        cnn = SimpleCNN(input_size=8, num_classes=3, num_filters=2, seed=42)
        image = [[float((i + j) % 5) / 5 for j in range(8)] for i in range(8)]

        first_loss = cnn.train_step(image, true_class=1, learning_rate=0.05)
        for _ in range(4):
            last_loss = cnn.train_step(image, true_class=1, learning_rate=0.05)
        assert last_loss < first_loss

    def test_charlm_training_reduces_loss(self):
        """Training the language model should reduce loss."""
        text = "the cat sat on the mat the cat sat on the mat "
        ds = TextDataset(text, context_length=3)
        lm = CharLM(vocab_size=ds.vocab_size, context_length=3,
                     hidden_size=16, seed=42)

        batches = list(ds.get_batches(8))
        first_loss = lm.train_step(batches[0][0], batches[0][1],
                                   learning_rate=0.05)
        for _ in range(4):
            for ctx, tgt in batches[:2]:
                last_loss = lm.train_step(ctx, tgt, learning_rate=0.05)
        assert last_loss < first_loss
