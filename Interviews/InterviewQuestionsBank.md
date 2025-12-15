# Interview Questions Bank

## Machine Learning Fundamentals

### Basic Questions (Junior/Entry Level)

#### Q1: What is machine learning?
**Expected Answer**: Machine learning is a subset of AI that enables computers to learn and make decisions from data without being explicitly programmed for every scenario.

**Follow-up**: How does it differ from traditional programming?

#### Q2: What are the main types of machine learning?
**Expected Answer**: 
- **Supervised**: Learning with labeled data (classification, regression)
- **Unsupervised**: Finding patterns in unlabeled data (clustering, dimensionality reduction)  
- **Reinforcement**: Learning through trial and error with rewards/penalties

**Follow-up**: Give examples of each type.

#### Q3: What is overfitting and how do you prevent it?
**Expected Answer**:
- **Overfitting**: Model learns training data too well, poor generalization
- **Prevention**: Cross-validation, regularization, more data, simpler models, early stopping

**Follow-up**: How do you detect overfitting?

#### Q4: Explain bias-variance tradeoff.
**Expected Answer**:
- **Bias**: Error from oversimplified assumptions
- **Variance**: Error from sensitivity to training set variations
- **Tradeoff**: Need to balance both for optimal performance

**Follow-up**: Which algorithms are high bias vs high variance?

#### Q5: What is cross-validation?
**Expected Answer**: Technique to assess model performance by splitting data into folds, training on k-1 folds and testing on remaining fold, then averaging results.

**Follow-up**: When would you use stratified vs regular k-fold?

### Intermediate Questions (Mid-Level)

#### Q1: How do you handle missing data?
**Expected Answer**:
- **Removal**: Delete rows/columns (if small amount)
- **Imputation**: Mean/median/mode, forward fill, interpolation
- **Advanced**: KNN imputation, multiple imputation, model-based

**Follow-up**: What are the pros/cons of each approach?

#### Q2: Compare Random Forest and Gradient Boosting.
**Expected Answer**:
- **Random Forest**: Bagging, parallel training, reduces variance
- **Gradient Boosting**: Sequential, reduces bias, more prone to overfitting
- **Trade-offs**: RF more robust, GBM potentially better performance

**Follow-up**: When would you choose one over the other?

#### Q3: How do you evaluate a classification model?
**Expected Answer**:
- **Accuracy**: Good for balanced datasets
- **Precision/Recall**: Important for imbalanced data
- **F1-Score**: Harmonic mean of precision/recall
- **AUC-ROC**: Good overall metric
- **Confusion Matrix**: Detailed breakdown

**Follow-up**: Which metric for a cancer detection system?

#### Q4: What is regularization and why is it important?
**Expected Answer**:
- **Purpose**: Prevent overfitting by adding penalty to loss function
- **L1 (Lasso)**: Feature selection, sparse models
- **L2 (Ridge)**: Shrinks coefficients, handles multicollinearity
- **Elastic Net**: Combines L1 and L2

**Follow-up**: How do you choose regularization parameter?

#### Q5: Explain different sampling techniques for imbalanced datasets.
**Expected Answer**:
- **Oversampling**: SMOTE, ADASYN
- **Undersampling**: Random, Tomek links, edited nearest neighbors  
- **Combined**: SMOTEENN, SMOTETomek
- **Algorithmic**: Cost-sensitive learning, ensemble methods

**Follow-up**: What are potential issues with SMOTE?

### Advanced Questions (Senior Level)

#### Q1: Derive the gradient descent update rule for linear regression.
**Expected Answer**:
```
Cost function: J(θ) = (1/2m) * Σ(hθ(xi) - yi)²
Gradient: ∇J(θ) = (1/m) * X^T * (Xθ - y)
Update: θ = θ - α * ∇J(θ)
```

**Follow-up**: What happens if learning rate is too high/low?

#### Q2: How does Random Forest calculate feature importance?
**Expected Answer**:
- **Gini Importance**: Weighted average of Gini impurity decrease
- **Permutation Importance**: Performance drop when feature values shuffled
- **Out-of-bag**: Use OOB samples for unbiased estimates

**Follow-up**: Which method is more reliable and why?

#### Q3: Explain the mathematical foundation of SVM.
**Expected Answer**:
- **Objective**: Maximize margin between classes
- **Optimization**: min(1/2)||w||² subject to yi(w·xi + b) ≥ 1
- **Dual Problem**: Use Lagrange multipliers, leads to support vectors
- **Kernel Trick**: Map to higher dimensions without explicit computation

**Follow-up**: How do you handle non-separable data?

## Deep Learning

### Basic Questions

#### Q1: What is backpropagation?
**Expected Answer**:
- **Forward Pass**: Input flows through network to generate output
- **Loss Calculation**: Compare output with target
- **Backward Pass**: Calculate gradients using chain rule
- **Update**: Adjust weights using gradients

**Follow-up**: Why is the chain rule important?

#### Q2: Compare different activation functions.
**Expected Answer**:
- **Sigmoid**: (0,1) range, vanishing gradient problem
- **Tanh**: (-1,1) range, zero-centered, still vanishing gradients
- **ReLU**: Fast, addresses vanishing gradients, dead neuron problem
- **Leaky ReLU**: Fixes dead neurons
- **Swish**: Self-gated, smooth, performs well empirically

**Follow-up**: When would you use each?

#### Q3: What is the vanishing gradient problem?
**Expected Answer**:
- **Problem**: Gradients become exponentially small in early layers
- **Causes**: Deep networks, saturating activation functions
- **Solutions**: ReLU, skip connections, batch normalization, better initialization

**Follow-up**: How do skip connections help?

### Intermediate Questions

#### Q1: Explain batch normalization.
**Expected Answer**:
- **Purpose**: Normalize inputs to each layer
- **Benefits**: Faster training, higher learning rates, less sensitive to initialization
- **Process**: Normalize, then scale and shift with learnable parameters
- **Issues**: Different behavior in training vs inference

**Follow-up**: How does it work during inference?

#### Q2: What are the differences between CNN and RNN?
**Expected Answer**:
- **CNN**: Local connectivity, parameter sharing, translation invariance, parallel processing
- **RNN**: Sequential processing, memory, variable input length, gradient problems
- **Use Cases**: CNN for spatial data (images), RNN for sequential data (text, time series)

**Follow-up**: What are the limitations of each?

### Advanced Questions

#### Q1: Derive the gradient for a specific layer in a neural network.
**Expected Answer**: Detailed mathematical derivation using chain rule, showing how gradients flow backward through the network.

#### Q2: How does attention mechanism solve RNN limitations?
**Expected Answer**: Parallel processing, direct connections to all positions, no information bottleneck, better handling of long sequences.

## System Design

### Basic Questions

#### Q1: How would you deploy a machine learning model?
**Expected Answer**:
- **Containerization**: Docker for consistency
- **API**: REST/gRPC endpoints
- **Load Balancing**: Handle multiple requests
- **Monitoring**: Performance and health checks
- **Versioning**: Model and code version control

**Follow-up**: How do you handle model updates?

#### Q2: What is model drift and how do you detect it?
**Expected Answer**:
- **Data Drift**: Input distribution changes
- **Concept Drift**: Relationship between input and target changes
- **Detection**: Statistical tests, performance monitoring, reference datasets
- **Mitigation**: Retraining, adaptive models

**Follow-up**: How often should you retrain models?

### Advanced Questions

#### Q1: Design a real-time recommendation system.
**Expected Components**:
- User profiling and item cataloging
- Feature extraction and embedding
- Real-time inference pipeline  
- A/B testing framework
- Cold start problem solutions
- Scalability considerations

#### Q2: How would you build a fraud detection system?
**Expected Components**:
- Real-time processing requirements
- Feature engineering for transactions
- Handling class imbalance
- Model interpretability needs
- False positive/negative costs
- Feedback loop integration

## Coding Implementation

### Basic Problems

#### Q1: Implement linear regression from scratch
```python
def linear_regression(X, y, learning_rate=0.01, epochs=1000):
    """
    Expected implementation:
    - Initialize weights and bias
    - Forward pass: y_pred = X @ weights + bias  
    - Compute loss: MSE
    - Backward pass: compute gradients
    - Update parameters
    - Return trained weights
    """
    pass
```

#### Q2: Implement k-means clustering
```python
def kmeans(X, k, max_iters=100):
    """
    Expected implementation:
    - Initialize centroids randomly
    - Assign points to nearest centroid
    - Update centroids
    - Repeat until convergence
    - Return centroids and assignments
    """
    pass
```

#### Q3: Calculate precision, recall, and F1-score
```python
def calculate_metrics(y_true, y_pred):
    """
    Expected implementation:
    - Calculate TP, FP, TN, FN
    - Precision = TP / (TP + FP)
    - Recall = TP / (TP + FN)  
    - F1 = 2 * (precision * recall) / (precision + recall)
    """
    pass
```

### Advanced Problems

#### Q1: Implement a simple neural network with backpropagation
```python
class NeuralNetwork:
    def __init__(self, layers):
        # Initialize weights and biases
        pass
        
    def forward(self, X):
        # Forward propagation
        pass
        
    def backward(self, X, y):
        # Backpropagation  
        pass
        
    def train(self, X, y, epochs, learning_rate):
        # Training loop
        pass
```

#### Q2: Implement attention mechanism
```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Expected implementation:
    - Compute attention scores: Q @ K.T
    - Scale by sqrt(d_k)
    - Apply mask if provided
    - Softmax normalization
    - Apply to values: attention @ V
    """
    pass
```

## Answer Framework

### Technical Questions
1. **Define**: Clear, concise definition
2. **Explain**: Intuition and motivation  
3. **Detail**: Mathematical formulation if relevant
4. **Examples**: Use cases and applications
5. **Trade-offs**: Advantages and limitations
6. **Alternatives**: Compare with other approaches

### Problem-Solving Questions
1. **Clarify**: Ask questions about requirements
2. **Approach**: Outline high-level solution
3. **Implement**: Write clean, working code
4. **Test**: Consider edge cases and validation
5. **Optimize**: Discuss time/space complexity
6. **Scale**: How to handle larger datasets

## Common Mistakes to Avoid

1. **Jumping to Implementation**: Understand the problem first
2. **Ignoring Edge Cases**: Consider boundary conditions
3. **Not Asking Questions**: Clarify ambiguous requirements  
4. **Over-engineering**: Start simple, then optimize
5. **Poor Communication**: Explain your thought process
6. **Memorized Answers**: Understand the underlying concepts

## Transformers and LLMs - Advanced Questions

### Determinism and Behavior

#### Q1: Should transformers always give the same output for the same input?
**Expected Answer**: 
- **No** - Transformers are probabilistic models that output token probability distributions
- **Sources of randomness**: Temperature scaling, nucleus sampling, dropout, random seeds
- **Deterministic possible**: Use temperature=0 (greedy), fixed seeds, disable sampling
- **Trade-offs**: Reproducibility vs creativity, consistency vs diversity

**Follow-up**: How would you make a transformer completely deterministic?

#### Q2: Why are LLMs and transformers non-deterministic?
**Expected Answer**:
- **Sampling process**: Models generate probability distributions, not fixed outputs
- **Temperature scaling**: Controls randomness in token selection  
- **Nucleus/Top-k sampling**: Introduces randomness in token filtering
- **Dropout**: Random neuron deactivation during inference
- **Hardware variations**: Floating-point precision differences

**Follow-up**: What are the benefits and drawbacks of non-deterministic behavior?

#### Q3: What is the temperature setting in LLMs and how does it work?
**Expected Answer**:
- **Definition**: Hyperparameter controlling randomness in token generation
- **Formula**: `softmax(logits / temperature)`
- **Low temp (0.1)**: More focused, deterministic, high-confidence choices
- **High temp (1.0+)**: More random, creative, diverse outputs
- **Temperature 0**: Greedy decoding (always highest probability)

**Follow-up**: How do you choose the right temperature for different tasks?

#### Q4: When and why would you set a high temperature?
**Expected Answer**:
- **Creative tasks**: Poetry, storytelling, brainstorming
- **Diversity**: Generate multiple different solutions
- **Exploration**: Avoid getting stuck in repetitive patterns
- **Breaking biases**: Overcome model's preferred responses
- **Data augmentation**: Create diverse training examples

**Follow-up**: What are the risks of using very high temperature?

### Code Generation and Grammar Constraining

#### Q5: How would you convert a general transformer into a Python coding agent?
**Expected Answer**:
- **Grammar constraining**: Limit tokens to valid Python syntax only
- **Context recognition**: Detect programming requests from prompts
- **Prompt engineering**: Add coding context and instructions
- **Multi-stage generation**: Structure → Implementation → Refinement
- **Syntax validation**: Check generated code for correctness

**Follow-up**: Explain the grammar constraining approach in detail.

#### Q6: A raw model doesn't know programming - how do you make it generate valid Python?
**Expected Answer**:
- **Token-level constraints**: Use parser to determine valid next tokens
- **Grammar rules**: Implement Python syntax rules
- **Tree-sitter integration**: Use syntax trees to guide generation
- **Constrained decoding**: Filter model outputs to valid tokens only
- **Parser state tracking**: Maintain syntax context throughout generation

**Follow-up**: How would you implement this efficiently at scale?

#### Q7: How does the model recognize it should output Python code from "create a mobile app"?
**Expected Answer**:
- **Context detection**: Identify programming-related keywords
- **Prompt enhancement**: Add programming context to generic requests
- **Intent classification**: Determine if code generation is needed
- **Language specification**: Default to specific language or ask for clarification
- **Template-based prompting**: Use structured prompts for code generation

**Follow-up**: What if the user wants a different programming language?

### Advanced Implementation Questions

#### Q8: Implement grammar constraining for Python code generation.
```python
class GrammarConstrainedDecoder:
    def __init__(self, model, grammar_rules):
        self.model = model
        self.grammar = grammar_rules
        
    def constrained_generate(self, prompt):
        # Expected implementation:
        # 1. Parse current code state
        # 2. Get valid next tokens from grammar
        # 3. Mask invalid tokens in model output
        # 4. Sample from valid tokens only
        # 5. Update parser state
        pass
        
    def get_valid_tokens(self, parser_state):
        # Return valid tokens based on current syntax state
        pass
```

#### Q9: How would you handle temperature dynamically during generation?
```python
def adaptive_temperature(context, task_type, generation_step):
    """
    Expected approach:
    - Start with higher temp for creativity
    - Lower temp for syntax-critical parts
    - Adjust based on confidence scores
    - Consider task-specific requirements
    """
    pass
```

#### Q10: Design a multi-stage code generation system.
**Expected Components**:
- Stage 1: Generate code structure (higher temperature)
- Stage 2: Fill implementation details (lower temperature)  
- Stage 3: Add documentation and error handling (very low temperature)
- Validation: Syntax checking and testing between stages

**Follow-up**: How do you handle errors between stages?

---
[← Back to Interviews](./README.md)
