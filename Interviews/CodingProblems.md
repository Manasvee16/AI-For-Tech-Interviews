# Coding Problems for AI/ML Interviews

## Algorithm Implementation

### Problem 1: Linear Regression from Scratch

**Difficulty**: Easy  
**Time**: 20-30 minutes  
**Topics**: Linear algebra, gradient descent, optimization

#### Problem Statement
Implement linear regression using gradient descent without using any ML libraries.

#### Requirements
- Initialize weights randomly
- Implement forward pass (prediction)
- Calculate mean squared error loss
- Implement backward pass (gradient computation)
- Update weights using gradient descent
- Train for specified number of epochs

#### Starter Code
```python
import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        """
        Train the linear regression model
        X: Input features (n_samples, n_features)
        y: Target values (n_samples,)
        """
        # TODO: Implement training logic
        pass
    
    def predict(self, X):
        """
        Make predictions on new data
        X: Input features (n_samples, n_features)
        Returns: Predictions (n_samples,)
        """
        # TODO: Implement prediction logic
        pass
    
    def _compute_cost(self, y_true, y_pred):
        """
        Compute mean squared error
        """
        # TODO: Implement cost function
        pass

# Test your implementation
if __name__ == "__main__":
    # Generate sample data
    np.random.seed(42)
    X = np.random.randn(100, 1)
    y = 2 * X.flatten() + 1 + np.random.randn(100) * 0.1
    
    # Train model
    model = LinearRegression(learning_rate=0.01, epochs=1000)
    model.fit(X, y)
    
    # Make predictions
    predictions = model.predict(X)
    
    # Visualize results
    plt.scatter(X, y, alpha=0.5)
    plt.plot(X, predictions, 'r-', linewidth=2)
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Linear Regression Results')
    plt.show()
```

#### Expected Solution
```python
class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        # Initialize parameters
        n_samples, n_features = X.shape
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0
        
        # Training loop
        for i in range(self.epochs):
            # Forward pass
            y_pred = self.predict(X)
            
            # Compute cost
            cost = self._compute_cost(y, y_pred)
            self.cost_history.append(cost)
            
            # Compute gradients
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
    def _compute_cost(self, y_true, y_pred):
        return np.mean((y_pred - y_true) ** 2)
```

#### Follow-up Questions
1. How would you add regularization?
2. What if the features have different scales?
3. How do you choose the learning rate?
4. What are the assumptions of linear regression?

---

### Problem 2: K-Means Clustering

**Difficulty**: Medium  
**Time**: 30-40 minutes  
**Topics**: Unsupervised learning, distance metrics, convergence

#### Problem Statement
Implement K-means clustering algorithm from scratch.

#### Requirements
- Initialize centroids randomly or with K-means++
- Assign points to nearest centroid
- Update centroids as mean of assigned points
- Iterate until convergence
- Handle edge cases (empty clusters)

#### Expected Solution Framework
```python
import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

class KMeans:
    def __init__(self, k=3, max_iters=100, tol=1e-4, init_method='random'):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.init_method = init_method
        
    def fit(self, X):
        """
        Fit K-means to data
        X: Data points (n_samples, n_features)
        """
        n_samples, n_features = X.shape
        
        # Initialize centroids
        self.centroids = self._init_centroids(X)
        
        for i in range(self.max_iters):
            # Assign points to clusters
            labels = self._assign_clusters(X)
            
            # Update centroids
            new_centroids = self._update_centroids(X, labels)
            
            # Check for convergence
            if np.allclose(self.centroids, new_centroids, rtol=self.tol):
                break
                
            self.centroids = new_centroids
            
        self.labels_ = labels
        return self
        
    def _init_centroids(self, X):
        """Initialize centroids using specified method"""
        # TODO: Implement random or K-means++ initialization
        pass
        
    def _assign_clusters(self, X):
        """Assign each point to nearest centroid"""
        # TODO: Implement cluster assignment
        pass
        
    def _update_centroids(self, X, labels):
        """Update centroids as mean of assigned points"""
        # TODO: Implement centroid update
        pass
        
    def predict(self, X):
        """Predict cluster labels for new data"""
        return self._assign_clusters(X)
```

---

### Problem 3: Decision Tree from Scratch

**Difficulty**: Hard  
**Time**: 45-60 minutes  
**Topics**: Tree algorithms, information theory, recursion

#### Problem Statement
Implement a decision tree classifier with Gini impurity or entropy as splitting criteria.

#### Key Components
1. **Node Class**: Store split criteria and children
2. **Splitting Logic**: Find best feature and threshold
3. **Impurity Measures**: Gini or entropy calculation
4. **Tree Building**: Recursive tree construction
5. **Prediction**: Traverse tree for new samples

#### Starter Framework
```python
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature      # Feature index to split on
        self.threshold = threshold  # Threshold value for split
        self.left = left           # Left subtree
        self.right = right         # Right subtree  
        self.value = value         # Prediction value (for leaf nodes)

class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, criterion='gini'):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        
    def fit(self, X, y):
        """Build the decision tree"""
        self.root = self._build_tree(X, y, depth=0)
        
    def _build_tree(self, X, y, depth):
        """Recursively build tree"""
        # TODO: Implement tree building logic
        pass
        
    def _best_split(self, X, y):
        """Find the best feature and threshold to split on"""
        # TODO: Implement best split finding
        pass
        
    def _gini_impurity(self, y):
        """Calculate Gini impurity"""
        # TODO: Implement Gini calculation
        pass
        
    def _entropy(self, y):
        """Calculate entropy"""
        # TODO: Implement entropy calculation
        pass
        
    def predict(self, X):
        """Make predictions"""
        return [self._predict_sample(sample) for sample in X]
        
    def _predict_sample(self, sample):
        """Predict single sample"""
        # TODO: Implement single prediction
        pass
```

---

## Data Structure and Algorithm Problems

### Problem 4: LRU Cache for Model Results

**Difficulty**: Medium  
**Time**: 25-35 minutes  
**Topics**: Hash maps, doubly linked list, caching

#### Problem Statement
Implement an LRU (Least Recently Used) cache that could be used to cache model prediction results.

```python
class LRUCache:
    def __init__(self, capacity):
        """
        Initialize LRU cache with given capacity
        """
        pass
        
    def get(self, key):
        """
        Get value for key, return -1 if not found
        Move key to front (most recently used)
        """
        pass
        
    def put(self, key, value):
        """
        Set key-value pair
        If cache is full, remove least recently used item
        """
        pass

# Usage for ML model caching
cache = LRUCache(100)
# Cache model predictions
cache.put("input_hash_123", model_prediction)
result = cache.get("input_hash_123")
```

---

### Problem 5: Feature Selection using Correlation

**Difficulty**: Medium  
**Time**: 30-40 minutes  
**Topics**: Statistics, feature engineering

#### Problem Statement
Implement a function that removes highly correlated features from a dataset.

```python
def remove_correlated_features(df, threshold=0.95):
    """
    Remove features that are highly correlated with other features
    
    Parameters:
    df: pandas DataFrame with features
    threshold: correlation threshold above which features are removed
    
    Returns:
    DataFrame with correlated features removed
    List of removed feature names
    """
    # TODO: Implement correlation-based feature removal
    pass

# Test with sample data
import pandas as pd
import numpy as np

# Create sample data with correlated features
np.random.seed(42)
data = {
    'feature1': np.random.randn(1000),
    'feature2': np.random.randn(1000),
}
data['feature3'] = data['feature1'] + np.random.randn(1000) * 0.1  # Highly correlated
data['feature4'] = data['feature2'] * 0.5 + np.random.randn(1000) * 0.3

df = pd.DataFrame(data)
cleaned_df, removed_features = remove_correlated_features(df, threshold=0.8)
```

---

## Neural Network Implementation

### Problem 6: Multi-Layer Perceptron

**Difficulty**: Hard  
**Time**: 60+ minutes  
**Topics**: Neural networks, backpropagation, matrix operations

#### Problem Statement
Implement a multi-layer perceptron with configurable hidden layers and backpropagation.

#### Requirements
- Forward propagation through multiple layers
- Backward propagation with chain rule
- Support for different activation functions
- Mini-batch training
- Learning rate scheduling

#### Framework
```python
class MLP:
    def __init__(self, layer_sizes, activation='relu', learning_rate=0.001):
        """
        layer_sizes: List of layer sizes [input_size, hidden1, hidden2, ..., output_size]
        activation: Activation function ('relu', 'sigmoid', 'tanh')
        learning_rate: Learning rate for optimization
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        self._initialize_parameters()
        
    def _initialize_parameters(self):
        """Initialize weights and biases"""
        # TODO: Implement Xavier/He initialization
        pass
        
    def _forward(self, X):
        """Forward propagation"""
        # TODO: Implement forward pass
        pass
        
    def _backward(self, X, y, y_pred):
        """Backward propagation"""
        # TODO: Implement backpropagation
        pass
        
    def fit(self, X, y, epochs=100, batch_size=32):
        """Train the neural network"""
        # TODO: Implement training loop with mini-batches
        pass
        
    def predict(self, X):
        """Make predictions"""
        # TODO: Implement prediction
        pass
```

---

## Time Complexity Analysis

### Expected Complexities

| Algorithm | Training Time | Prediction Time | Space Complexity |
|-----------|---------------|-----------------|------------------|
| Linear Regression | O(n×m×k) | O(m) | O(m) |
| K-Means | O(n×k×i×m) | O(k×m) | O(k×m) |
| Decision Tree | O(n×m×log n) | O(log n) | O(n) |
| Neural Network | O(epochs×batches×layers×units²) | O(layers×units) | O(layers×units²) |

Where:
- n = number of samples
- m = number of features  
- k = number of clusters/classes
- i = number of iterations

## Testing and Validation

### Unit Tests Example
```python
import unittest
import numpy as np

class TestLinearRegression(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1], [2], [3], [4], [5]])
        self.y = np.array([2, 4, 6, 8, 10])
        self.model = LinearRegression(learning_rate=0.01, epochs=1000)
        
    def test_perfect_fit(self):
        self.model.fit(self.X, self.y)
        predictions = self.model.predict(self.X)
        mse = np.mean((predictions - self.y) ** 2)
        self.assertLess(mse, 0.1)
        
    def test_weights_initialization(self):
        self.model.fit(self.X, self.y)
        self.assertIsNotNone(self.model.weights)
        self.assertIsNotNone(self.model.bias)
        
    def test_prediction_shape(self):
        self.model.fit(self.X, self.y)
        predictions = self.model.predict(self.X)
        self.assertEqual(predictions.shape, self.y.shape)

if __name__ == '__main__':
    unittest.main()
```

## Common Pitfalls and Edge Cases

### Implementation Mistakes
1. **Matrix Dimension Errors**: Always check shape compatibility
2. **Gradient Explosion**: Implement gradient clipping
3. **Division by Zero**: Handle empty clusters in K-means
4. **Overfitting**: Add regularization and early stopping
5. **Poor Initialization**: Use proper weight initialization schemes

### Edge Cases to Handle
1. **Empty Datasets**: Check for minimum data requirements
2. **Single Class**: Handle cases with only one class
3. **Perfect Separation**: Handle linearly separable data
4. **Numerical Stability**: Use log-space calculations when needed
5. **Memory Constraints**: Implement batch processing for large datasets

---

## Interview Tips

### Before Coding
1. **Clarify Requirements**: Ask about constraints, data size, performance expectations
2. **Discuss Approach**: Explain your high-level solution strategy
3. **Consider Trade-offs**: Discuss time/space complexity implications

### During Implementation
1. **Write Clean Code**: Use meaningful variable names and comments
2. **Handle Edge Cases**: Consider boundary conditions
3. **Test Incrementally**: Verify each component works
4. **Think Aloud**: Explain your reasoning as you code

### After Implementation
1. **Test Your Solution**: Run through examples
2. **Analyze Complexity**: Discuss time and space requirements  
3. **Suggest Improvements**: How would you optimize or extend?
4. **Real-world Considerations**: Production deployment challenges

---
[← Back to Interviews](./README.md)
