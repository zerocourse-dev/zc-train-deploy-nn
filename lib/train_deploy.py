"""
Capstone: Train and Deploy a Neural Network

A mini deep learning framework built from scratch in plain Python.
Implement the classes below in this order:
  1. MiniTensor — 2D matrix operations
  2. ConvLayer — Convolution operation
  3. MaxPoolLayer — Max pooling
  4. SimpleCNN — Convolutional neural network pipeline
  5. TextDataset — Character-level text data preparation
  6. CharLM — Character-level language model
  7. ModelSerializer — Save/load models as JSON

Run `python -m pytest tests/ -v` to check your solutions.
"""

import json
import math
import random


class MiniTensor:
    """A simple 2D matrix wrapper with basic operations. Stored as list of lists.

    Examples:
        >>> t = MiniTensor([[1, 2], [3, 4]])
        >>> t.shape
        (2, 2)
        >>> t.add(10).flatten()
        [11, 12, 13, 14]
    """

    def __init__(self, data):
        """Store 2D list of numbers.

        Validate that data is non-empty and all rows have the same length.

        @param data: list[list[float]] — 2D list of numbers
        @raises ValueError: if data is empty or rows have different lengths (jagged)
        """
        raise NotImplementedError("Implement MiniTensor.__init__")

    @property
    def shape(self):
        """Return (rows, cols) tuple.

        Examples:
            >>> MiniTensor([[1, 2, 3], [4, 5, 6]]).shape
            (2, 3)

        @return tuple[int, int]: (number of rows, number of columns)
        """
        raise NotImplementedError("Implement MiniTensor.shape")

    def __getitem__(self, idx):
        """Allow tensor[i][j] access by returning row at index.

        @param idx: int — row index
        @return list[float]: the row at the given index
        """
        raise NotImplementedError("Implement MiniTensor.__getitem__")

    def __repr__(self):
        return f"MiniTensor(shape={self.shape})"

    def add(self, other):
        """Element-wise addition.

        Other can be a MiniTensor (must have same shape) or a scalar (int/float).

        Examples:
            >>> MiniTensor([[1, 2], [3, 4]]).add(10).flatten()
            [11, 12, 13, 14]
            >>> MiniTensor([[1, 2]]).add(MiniTensor([[10, 20]])).flatten()
            [11, 22]

        @param other: MiniTensor or int/float — value to add
        @return MiniTensor: new tensor with result
        @raises ValueError: if other is MiniTensor with different shape
        """
        raise NotImplementedError("Implement MiniTensor.add")

    def multiply(self, other):
        """Element-wise multiplication.

        Other can be a MiniTensor (must have same shape) or a scalar (int/float).

        Examples:
            >>> MiniTensor([[1, 2], [3, 4]]).multiply(3).flatten()
            [3, 6, 9, 12]

        @param other: MiniTensor or int/float — value to multiply by
        @return MiniTensor: new tensor with result
        @raises ValueError: if other is MiniTensor with different shape
        """
        raise NotImplementedError("Implement MiniTensor.multiply")

    def matmul(self, other):
        """Matrix multiplication (self @ other).

        Self is (M x N), other must be (N x P). Result is (M x P).

        Examples:
            >>> a = MiniTensor([[1, 2], [3, 4]])
            >>> b = MiniTensor([[5, 6], [7, 8]])
            >>> a.matmul(b).flatten()
            [19, 22, 43, 50]

        @param other: MiniTensor — right-hand matrix
        @return MiniTensor: new (M x P) tensor
        @raises ValueError: if inner dimensions don't match
        """
        raise NotImplementedError("Implement MiniTensor.matmul")

    def transpose(self):
        """Return transposed MiniTensor (rows become columns).

        Examples:
            >>> MiniTensor([[1, 2, 3], [4, 5, 6]]).transpose().shape
            (3, 2)

        @return MiniTensor: transposed matrix
        """
        raise NotImplementedError("Implement MiniTensor.transpose")

    def apply(self, func):
        """Apply a function element-wise. Returns new MiniTensor.

        Examples:
            >>> MiniTensor([[1, 4], [9, 16]]).apply(math.sqrt).flatten()
            [1.0, 2.0, 3.0, 4.0]

        @param func: callable — function to apply to each element
        @return MiniTensor: new tensor with func applied
        """
        raise NotImplementedError("Implement MiniTensor.apply")

    def sum_all(self):
        """Return sum of all elements as a float.

        Examples:
            >>> MiniTensor([[1, 2], [3, 4]]).sum_all()
            10.0

        @return float: sum of every element
        """
        raise NotImplementedError("Implement MiniTensor.sum_all")

    def flatten(self):
        """Return 1D list of all elements in row-major order.

        Examples:
            >>> MiniTensor([[1, 2], [3, 4]]).flatten()
            [1, 2, 3, 4]

        @return list[float]: flattened elements
        """
        raise NotImplementedError("Implement MiniTensor.flatten")

    @classmethod
    def zeros(cls, rows, cols):
        """Create a MiniTensor filled with zeros.

        Examples:
            >>> MiniTensor.zeros(2, 3).shape
            (2, 3)

        @param rows: int — number of rows
        @param cols: int — number of columns
        @return MiniTensor: tensor of zeros
        """
        raise NotImplementedError("Implement MiniTensor.zeros")

    @classmethod
    def random(cls, rows, cols, seed=None):
        """Create a MiniTensor with uniform random values in (-1, 1).

        Uses the provided seed for reproducibility.

        @param rows: int — number of rows
        @param cols: int — number of columns
        @param seed: int or None — random seed for reproducibility
        @return MiniTensor: tensor with random values
        """
        raise NotImplementedError("Implement MiniTensor.random")


class ConvLayer:
    """Applies convolution with learnable filters on a 2D grid (single channel).

    Examples:
        >>> layer = ConvLayer(kernel_size=3, num_filters=2, seed=42)
        >>> image = [[1]*5 for _ in range(5)]
        >>> maps = layer.forward(image)
        >>> len(maps)  # 2 feature maps
        2
    """

    def __init__(self, kernel_size=3, num_filters=1, seed=None):
        """Initialize filters and biases.

        Creates num_filters random kernels of size (kernel_size x kernel_size)
        and one bias per filter (initialized to 0.0).

        @param kernel_size: int — height and width of each filter
        @param num_filters: int — number of convolutional filters
        @param seed: int or None — random seed for reproducibility
        """
        raise NotImplementedError("Implement ConvLayer.__init__")

    def convolve(self, image, kernel):
        """Apply a single kernel to a 2D image using valid convolution (no padding).

        Output size: (H - K + 1) x (W - K + 1) where H, W = image size, K = kernel size.

        Examples:
            >>> layer = ConvLayer(kernel_size=3)
            >>> image = [[1]*5 for _ in range(5)]
            >>> kernel = MiniTensor([[1]*3]*3)
            >>> result = layer.convolve(image, kernel)
            >>> len(result)  # 5 - 3 + 1 = 3
            3

        @param image: list[list[float]] — 2D input image
        @param kernel: MiniTensor — 2D convolution kernel
        @return list[list[float]]: 2D convolved output
        """
        raise NotImplementedError("Implement ConvLayer.convolve")

    def forward(self, image):
        """Apply all filters to the image and return feature maps.

        Each feature map = ReLU(convolve(image, filter_i) + bias_i).

        @param image: list[list[float]] — 2D input image
        @return list[list[list[float]]]: list of 2D feature maps
        """
        raise NotImplementedError("Implement ConvLayer.forward")


class MaxPoolLayer:
    """Downsamples feature maps by taking the max over non-overlapping windows.

    Examples:
        >>> pool = MaxPoolLayer(pool_size=2)
        >>> fm = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
        >>> result = pool.forward(fm)
        >>> result[0][0]  # max of [[1,2],[5,6]] = 6
        6
    """

    def __init__(self, pool_size=2):
        """Store pool size.

        @param pool_size: int — height and width of each pooling window
        """
        raise NotImplementedError("Implement MaxPoolLayer.__init__")

    def forward(self, feature_map):
        """Apply max pooling to a 2D feature map.

        Uses non-overlapping windows. Output size: (H // pool_size) x (W // pool_size).

        Examples:
            >>> MaxPoolLayer(2).forward([[1, 3], [4, 2]])
            [[4]]

        @param feature_map: list[list[float]] — 2D input
        @return list[list[float]]: downsampled 2D output
        """
        raise NotImplementedError("Implement MaxPoolLayer.forward")


class SimpleCNN:
    """A tiny CNN pipeline: conv -> pool -> flatten -> linear -> softmax.

    Ties together ConvLayer, MaxPoolLayer, and a linear classifier.

    Examples:
        >>> cnn = SimpleCNN(input_size=8, num_classes=3, num_filters=2, seed=42)
        >>> probs = cnn.forward([[0.5]*8 for _ in range(8)])
        >>> len(probs)
        3
    """

    def __init__(self, input_size, num_classes, num_filters=2, kernel_size=3,
                 pool_size=2, seed=None):
        """Initialize conv layer, pool layer, and linear classifier weights.

        Compute the flattened feature size after conv + pool to set up
        the linear layer weights (flattened_size x num_classes) and biases.

        @param input_size: int — height and width of square input image
        @param num_classes: int — number of output classes
        @param num_filters: int — number of convolutional filters
        @param kernel_size: int — size of convolution kernels
        @param pool_size: int — size of pooling windows
        @param seed: int or None — random seed for reproducibility
        """
        raise NotImplementedError("Implement SimpleCNN.__init__")

    def forward(self, image):
        """Full forward pass: conv -> pool -> flatten -> linear -> softmax.

        @param image: list[list[float]] — square 2D input image
        @return list[float]: class probabilities (sum to 1)
        """
        raise NotImplementedError("Implement SimpleCNN.forward")

    def predict(self, image):
        """Return the predicted class index (argmax of forward).

        @param image: list[list[float]] — square 2D input image
        @return int: index of the most probable class
        """
        raise NotImplementedError("Implement SimpleCNN.predict")

    def train_step(self, image, true_class, learning_rate=0.01):
        """One training step using numerical gradients (finite differences).

        Perturb each linear weight by epsilon, compute cross-entropy loss change,
        and update weights via gradient descent.

        @param image: list[list[float]] — training image
        @param true_class: int — correct class index
        @param learning_rate: float — step size for weight updates
        @return float: loss value before update
        """
        raise NotImplementedError("Implement SimpleCNN.train_step")


class TextDataset:
    """Prepares text data for character-level language modeling.

    Builds vocabulary, encodes/decodes text, and generates training batches.

    Examples:
        >>> ds = TextDataset("hello world", context_length=3)
        >>> ds.vocab_size > 0
        True
        >>> ds.decode(ds.encode("hello")) == "hello"
        True
    """

    def __init__(self, text, context_length=3):
        """Build character vocabulary and generate (context, target) pairs.

        Creates char-to-index and index-to-char mappings from unique characters
        in the text (sorted for determinism). Generates sliding-window pairs
        where each context is context_length characters and target is the next.

        @param text: str — training text
        @param context_length: int — number of context characters per example
        """
        raise NotImplementedError("Implement TextDataset.__init__")

    @property
    def vocab_size(self):
        """Number of unique characters in the vocabulary.

        @return int: vocabulary size
        """
        raise NotImplementedError("Implement TextDataset.vocab_size")

    def encode(self, text):
        """Convert a text string to a list of token indices.

        Examples:
            >>> ds = TextDataset("abc", context_length=1)
            >>> ds.encode("abc")
            [0, 1, 2]

        @param text: str — text to encode
        @return list[int]: list of integer indices
        """
        raise NotImplementedError("Implement TextDataset.encode")

    def decode(self, indices):
        """Convert a list of token indices back to a string.

        Examples:
            >>> ds = TextDataset("abc", context_length=1)
            >>> ds.decode([0, 1, 2])
            'abc'

        @param indices: list[int] — token indices
        @return str: decoded text
        """
        raise NotImplementedError("Implement TextDataset.decode")

    def get_batches(self, batch_size):
        """Yield batches of (contexts, targets) from the dataset.

        Each context is a list of indices of length context_length.
        Each target is a single integer index.

        @param batch_size: int — number of examples per batch
        @yield tuple[list, list]: (list of context lists, list of target ints)
        """
        raise NotImplementedError("Implement TextDataset.get_batches")


class CharLM:
    """Character-level language model.

    Architecture: embed context chars -> concat embeddings -> linear -> tanh -> linear -> softmax.

    Examples:
        >>> lm = CharLM(vocab_size=10, context_length=3, hidden_size=8, seed=42)
        >>> probs = lm.forward([0, 1, 2])
        >>> len(probs)
        10
    """

    def __init__(self, vocab_size, context_length=3, hidden_size=16, seed=None):
        """Initialize embedding table, hidden weights, and output weights.

        Layers:
          - Embedding table: (vocab_size x hidden_size)
          - Hidden weights: (context_length * hidden_size x hidden_size) + biases
          - Output weights: (hidden_size x vocab_size) + biases

        @param vocab_size: int — number of unique tokens
        @param context_length: int — number of context tokens
        @param hidden_size: int — hidden layer dimension
        @param seed: int or None — random seed for reproducibility
        """
        raise NotImplementedError("Implement CharLM.__init__")

    def forward(self, context):
        """Forward pass from context indices to probability distribution.

        Steps: look up embeddings -> concatenate -> linear -> tanh -> linear -> softmax.

        @param context: list[int] — list of context_length token indices
        @return list[float]: probability distribution over vocabulary
        """
        raise NotImplementedError("Implement CharLM.forward")

    def loss(self, context, target):
        """Compute cross-entropy loss for one example.

        loss = -log(prob[target])

        @param context: list[int] — context token indices
        @param target: int — correct next token index
        @return float: cross-entropy loss (positive)
        """
        raise NotImplementedError("Implement CharLM.loss")

    def train_step(self, contexts, targets, learning_rate=0.01):
        """Train on a batch using numerical gradients on output weights only.

        For each weight in the output layer, compute gradient via finite differences
        and update. Returns average loss over the batch.

        @param contexts: list[list[int]] — batch of context sequences
        @param targets: list[int] — batch of target indices
        @param learning_rate: float — step size
        @return float: average loss before update
        """
        raise NotImplementedError("Implement CharLM.train_step")

    def generate(self, start_text, length, dataset, temperature=1.0, seed=None):
        """Generate text character by character.

        Uses temperature scaling on logits before softmax for diversity control.
        Lower temperature = more deterministic, higher = more random.

        Examples:
            >>> lm = CharLM(vocab_size=5, context_length=2, seed=42)
            >>> ds = TextDataset("abcde", context_length=2)
            >>> len(lm.generate("ab", 10, ds))
            10

        @param start_text: str — initial text (must be >= context_length chars)
        @param length: int — total length of output (including start_text)
        @param dataset: TextDataset — for encode/decode
        @param temperature: float — temperature for sampling (default 1.0)
        @param seed: int or None — random seed for reproducibility
        @return str: generated text of the given length
        """
        raise NotImplementedError("Implement CharLM.generate")


class ModelSerializer:
    """Save and load model parameters as JSON for deployment.

    Supports SimpleCNN and CharLM models.

    Examples:
        >>> cnn = SimpleCNN(input_size=8, num_classes=3, seed=42)
        >>> ModelSerializer.save(cnn, "/tmp/model.json")
        >>> loaded = ModelSerializer.load("/tmp/model.json", SimpleCNN,
        ...     input_size=8, num_classes=3, seed=0)
        >>> cnn.predict([[0.5]*8]*8) == loaded.predict([[0.5]*8]*8)
        True
    """

    @staticmethod
    def save(model, filepath):
        """Save model parameters to a JSON file.

        For SimpleCNN: saves conv filters, biases, linear weights, linear biases.
        For CharLM: saves embeddings, hidden weights/biases, output weights/biases.
        Also stores model_type string for identification.

        @param model: SimpleCNN or CharLM — model to save
        @param filepath: str — path to output JSON file
        """
        raise NotImplementedError("Implement ModelSerializer.save")

    @staticmethod
    def load(filepath, model_class, **kwargs):
        """Load model from a JSON file.

        Creates a new model instance with the given kwargs, then overwrites
        its parameters from the saved file.

        @param filepath: str — path to JSON file
        @param model_class: type — SimpleCNN or CharLM
        @param kwargs: dict — arguments for model_class constructor
        @return: model instance with loaded parameters
        """
        raise NotImplementedError("Implement ModelSerializer.load")
