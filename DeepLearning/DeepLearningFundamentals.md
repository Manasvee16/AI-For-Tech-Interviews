# Deep Learning Fundamentals

## What is Deep Learning?

Deep Learning is a subset of machine learning that uses artificial neural networks with multiple layers (hence "deep") to model and understand complex patterns in data.

## Neural Networks Basics

### Artificial Neuron (Perceptron)
- **Inputs**: x₁, x₂, ..., xₙ
- **Weights**: w₁, w₂, ..., wₙ
- **Bias**: b
- **Output**: y = f(Σwᵢxᵢ + b)

### Multi-Layer Perceptron (MLP)
- **Input Layer**: Receives data
- **Hidden Layers**: Process information
- **Output Layer**: Produces final result

## Activation Functions

### Common Activation Functions

#### 1. Sigmoid
- **Formula**: σ(x) = 1/(1 + e⁻ˣ)
- **Range**: (0, 1)
- **Use**: Binary classification output layer
- **Issues**: Vanishing gradient problem

#### 2. Tanh
- **Formula**: tanh(x) = (eˣ - e⁻ˣ)/(eˣ + e⁻ˣ)
- **Range**: (-1, 1)
- **Better**: Zero-centered outputs
- **Issues**: Still suffers from vanishing gradients

#### 3. ReLU (Rectified Linear Unit)
- **Formula**: f(x) = max(0, x)
- **Advantages**: 
  - Computationally efficient
  - Helps with vanishing gradient
  - Sparse activation
- **Issues**: Dead ReLU problem

#### 4. Leaky ReLU
- **Formula**: f(x) = max(αx, x) where α is small (e.g., 0.01)
- **Advantage**: Fixes dead ReLU problem

#### 5. ELU (Exponential Linear Unit)
- **Formula**: f(x) = x if x > 0, α(eˣ - 1) if x ≤ 0
- **Advantages**: Smooth, zero-centered

#### 6. Swish
- **Formula**: f(x) = x · σ(x)
- **Properties**: Self-gated, smooth, non-monotonic

## Backpropagation Algorithm

### Forward Pass
1. Input data flows through network
2. Each layer computes outputs
3. Final prediction is generated

### Backward Pass
1. Calculate loss function
2. Compute gradients using chain rule
3. Propagate gradients backward
4. Update weights and biases

### Mathematical Foundation
- **Chain Rule**: ∂L/∂w = ∂L/∂y · ∂y/∂w
- **Gradient Descent**: w = w - α · ∂L/∂w

## Loss Functions

### Regression
- **Mean Squared Error (MSE)**: L = (1/n)Σ(y - ŷ)²
- **Mean Absolute Error (MAE)**: L = (1/n)Σ|y - ŷ|
- **Huber Loss**: Robust to outliers

### Classification
- **Binary Cross-Entropy**: L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
- **Categorical Cross-Entropy**: L = -Σy·log(ŷ)
- **Sparse Categorical Cross-Entropy**: For integer labels

## Key Concepts

### Universal Approximation Theorem
- Neural networks with sufficient neurons can approximate any continuous function
- Theoretical foundation for deep learning's power

### Depth vs Width
- **Deeper networks**: Better feature hierarchies, more expressiveness
- **Wider networks**: More parameters, potentially more capacity
- **Trade-offs**: Computational cost, training difficulty

### Feature Hierarchies
- **Lower layers**: Learn simple features (edges, textures)
- **Middle layers**: Learn complex patterns (shapes, objects)
- **Higher layers**: Learn abstract concepts (categories, semantics)

## Training Deep Networks

### Challenges
1. **Vanishing Gradients**: Gradients become very small in early layers
2. **Exploding Gradients**: Gradients become very large
3. **Overfitting**: Model memorizes training data
4. **Computational Cost**: Large networks require significant resources

### Solutions
1. **Better Activation Functions**: ReLU and variants
2. **Initialization Strategies**: Xavier, He initialization
3. **Normalization**: Batch normalization, layer normalization
4. **Regularization**: Dropout, weight decay
5. **Residual Connections**: Skip connections in ResNet
6. **Gradient Clipping**: Prevent exploding gradients

## Deep Learning vs Traditional ML

### Advantages of Deep Learning
- Automatic feature extraction
- Better performance on large datasets
- Handles complex, high-dimensional data
- End-to-end learning

### Disadvantages
- Requires large amounts of data
- Computationally expensive
- Black box (less interpretable)
- Many hyperparameters to tune

## Applications

### Computer Vision
- Image classification
- Object detection
- Semantic segmentation
- Face recognition

### Natural Language Processing
- Language translation
- Sentiment analysis
- Text generation
- Question answering

### Other Domains
- Speech recognition
- Recommendation systems
- Game playing (AlphaGo)
- Drug discovery

## Interview Questions

### Basic Questions
1. What is deep learning and how does it differ from traditional ML?
2. Explain the concept of backpropagation.
3. What are activation functions and why are they important?
4. What is the vanishing gradient problem?

### Intermediate Questions
1. Compare different activation functions (ReLU, sigmoid, tanh).
2. How do you prevent overfitting in deep networks?
3. Explain the universal approximation theorem.
4. What are the trade-offs between deep and wide networks?

### Advanced Questions
1. How does batch normalization help in training deep networks?
2. Explain different weight initialization strategies.
3. What are residual connections and why are they useful?
4. How do you handle the exploding gradient problem?

## Code Examples

### Simple Neural Network (Conceptual)
```python
import numpy as np

class NeuralNetwork:
    def __init__(self, layers):
        self.weights = []
        self.biases = []
        
    def forward(self, x):
        # Forward pass through network
        pass
        
    def backward(self, x, y):
        # Backpropagation
        pass
        
    def train(self, X, y, epochs, learning_rate):
        # Training loop
        pass
```

---
[← Back to Deep Learning](./README.md)
