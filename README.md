# Capstone: Train and Deploy a Neural Network

A ZeroCourse capstone project for Q15: Deep Learning.

## What You'll Build

A mini deep learning framework in plain Python (no NumPy, no PyTorch) that brings together
everything from Q15 --- neural network fundamentals, image classification, and sequence
modeling. You will implement seven classes that form a complete pipeline: build tensors,
run convolutions, classify images, model language character-by-character, and save/load
models for deployment.

### MiniTensor

A simple 2D matrix wrapper with basic operations.

| Method | Description |
|--------|-------------|
| `__init__(data)` | Store a 2D list; validate non-empty and non-jagged |
| `shape` | Return `(rows, cols)` tuple |
| `__getitem__(idx)` | Allow `tensor[i][j]` access |
| `add(other)` | Element-wise addition (tensor or scalar) |
| `multiply(other)` | Element-wise multiplication (tensor or scalar) |
| `matmul(other)` | Matrix multiplication; raise on shape mismatch |
| `transpose()` | Return transposed tensor |
| `apply(func)` | Apply function element-wise |
| `sum_all()` | Sum of all elements as float |
| `flatten()` | 1D list in row-major order |
| `zeros(rows, cols)` | Class method: tensor of zeros |
| `random(rows, cols, seed)` | Class method: uniform(-1, 1) random values |

### ConvLayer

Applies convolution filters on a 2D grid.

| Method | Description |
|--------|-------------|
| `__init__(kernel_size, num_filters, seed)` | Initialize random filters and zero biases |
| `convolve(image, kernel)` | Valid convolution of one kernel on a 2D image |
| `forward(image)` | Apply all filters with bias and ReLU activation |

### MaxPoolLayer

Downsamples via max over non-overlapping windows.

| Method | Description |
|--------|-------------|
| `__init__(pool_size)` | Store pool size |
| `forward(feature_map)` | Max-pool a 2D feature map |

### SimpleCNN

A tiny CNN pipeline: conv -> pool -> flatten -> linear -> softmax.

| Method | Description |
|--------|-------------|
| `__init__(input_size, num_classes, ...)` | Set up conv, pool, and linear layers |
| `forward(image)` | Full forward pass; returns class probabilities |
| `predict(image)` | Return predicted class index |
| `train_step(image, true_class, lr)` | One step of numerical-gradient training |

### TextDataset

Prepares text for character-level language modeling.

| Method | Description |
|--------|-------------|
| `__init__(text, context_length)` | Build vocab maps and sliding-window pairs |
| `vocab_size` | Number of unique characters |
| `encode(text)` | String to list of token indices |
| `decode(indices)` | List of token indices to string |
| `get_batches(batch_size)` | Yield `(contexts, targets)` batches |

### CharLM

Character-level language model (embed -> linear -> tanh -> linear -> softmax).

| Method | Description |
|--------|-------------|
| `__init__(vocab_size, context_length, hidden_size, seed)` | Initialize embeddings and weight matrices |
| `forward(context)` | Context indices to probability distribution |
| `loss(context, target)` | Cross-entropy loss for one example |
| `train_step(contexts, targets, lr)` | Batch training with numerical gradients |
| `generate(start_text, length, dataset, temperature, seed)` | Generate text character by character |

### ModelSerializer

Save and load models as JSON for deployment.

| Method | Description |
|--------|-------------|
| `save(model, filepath)` | Save model parameters to JSON |
| `load(filepath, model_class, **kwargs)` | Load parameters into a new model instance |

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the tests (they will all fail initially):
   ```bash
   python -m pytest tests/ -v
   ```

3. Open `lib/train_deploy.py` and implement each class.

4. Run the tests again to check your progress.

## Suggested Implementation Order

1. **MiniTensor** -- everything else depends on it. Start with `__init__`, `shape`, `__getitem__`, then `zeros`, `flatten`, and build up from there.
2. **ConvLayer** -- uses MiniTensor for kernels. Implement `convolve` first, then `forward`.
3. **MaxPoolLayer** -- straightforward; just max over windows.
4. **SimpleCNN** -- combines the above. Get `forward` working, then `predict`, then `train_step` (numerical gradients).
5. **TextDataset** -- independent of the CNN classes. Build vocab, encode/decode, then batches.
6. **CharLM** -- uses MiniTensor for weights. Get `forward` working, then `loss`, `train_step`, `generate`.
7. **ModelSerializer** -- save/load is last since you need working models to test it.

## Tips

- **MiniTensor**: Store `self.data` as a list of lists. Most operations are nested list comprehensions.
- **matmul**: Remember the formula: `C[i][j] = sum(A[i][k] * B[k][j] for k in range(N))`.
- **ConvLayer.convolve**: Slide the kernel over the image. For each position, compute the element-wise product of the patch and kernel, then sum.
- **Softmax**: To avoid overflow, subtract the max value before exponentiating: `exp(x_i - max(x)) / sum(exp(x_j - max(x)))`.
- **Cross-entropy loss**: Just `-log(probability_of_correct_class)`. Clip the probability to avoid `log(0)`.
- **Numerical gradients**: For each weight `w`, compute `(loss(w + eps) - loss(w - eps)) / (2 * eps)`. Use `eps = 1e-4`.
- **Temperature**: Divide logits by temperature before softmax. Low temperature sharpens the distribution (more deterministic), high temperature flattens it (more random).
- **ModelSerializer**: Use `json.dump`/`json.load`. MiniTensor data is already a list of lists, which JSON handles natively.

## Running Tests

```bash
python -m pytest tests/ -v                           # Run all tests
python -m pytest tests/ -v -k "TestMiniTensor"       # Run one test class
python -m pytest tests/ -v -k "test_matmul"          # Run a specific test
```
