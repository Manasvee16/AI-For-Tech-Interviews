# Machine Learning Fundamentals

## What is Machine Learning?

Machine Learning (ML) is a subset of AI that enables computers to learn and improve from experience without being explicitly programmed for every task.

## Types of Machine Learning

### 1. Supervised Learning
- **Definition**: Learning with labeled training data
- **Goal**: Predict outcomes for new, unseen data
- **Types**:
  - **Classification**: Predicting categories (spam/not spam)
  - **Regression**: Predicting continuous values (house prices)

#### Popular Algorithms:
- Linear Regression
- Logistic Regression
- Decision Trees
- Random Forest
- Support Vector Machines (SVM)
- Neural Networks

### 2. Unsupervised Learning
- **Definition**: Finding patterns in data without labels
- **Goal**: Discover hidden structures
- **Types**:
  - **Clustering**: Grouping similar data points
  - **Association**: Finding relationships between variables
  - **Dimensionality Reduction**: Reducing feature space

#### Popular Algorithms:
- K-Means Clustering
- Hierarchical Clustering
- DBSCAN
- Principal Component Analysis (PCA)
- t-SNE
- Apriori Algorithm

### 3. Reinforcement Learning
- **Definition**: Learning through interaction with environment
- **Goal**: Maximize cumulative reward
- **Components**:
  - Agent, Environment, Actions, States, Rewards

#### Key Concepts:
- Markov Decision Process (MDP)
- Q-Learning
- Policy Gradient Methods

### 4. Semi-Supervised Learning
- **Definition**: Combination of labeled and unlabeled data
- **Use Case**: When labeling data is expensive

## Machine Learning Workflow

### 1. Problem Definition
- Identify the type of ML problem
- Define success metrics
- Understand business constraints

### 2. Data Collection and Preparation
- Gather relevant data
- Clean and preprocess data
- Handle missing values
- Feature engineering

### 3. Model Selection
- Choose appropriate algorithms
- Consider problem type and data characteristics
- Start with simple baselines

### 4. Training and Validation
- Split data (train/validation/test)
- Train multiple models
- Tune hyperparameters
- Use cross-validation

### 5. Evaluation
- Assess model performance
- Check for overfitting/underfitting
- Validate on test set

### 6. Deployment and Monitoring
- Deploy model to production
- Monitor performance
- Retrain as needed

## Key Concepts

### Bias-Variance Tradeoff
- **Bias**: Error due to overly simplistic assumptions
- **Variance**: Error due to sensitivity to small fluctuations
- **Goal**: Find optimal balance

### Overfitting vs Underfitting
- **Overfitting**: Model learns training data too well, poor generalization
- **Underfitting**: Model too simple, poor performance on training and test data
- **Solutions**: Regularization, cross-validation, more data

### No Free Lunch Theorem
- No single algorithm works best for all problems
- Need to try multiple approaches
- Domain knowledge is crucial

## Common Evaluation Metrics

### Classification
- **Accuracy**: Correct predictions / Total predictions
- **Precision**: True Positives / (True Positives + False Positives)
- **Recall**: True Positives / (True Positives + False Negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve

### Regression
- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **R² Score**: Coefficient of determination

## Data Preprocessing

### Data Cleaning
- Handle missing values (imputation, removal)
- Remove duplicates
- Fix inconsistencies
- Outlier detection and treatment

### Feature Scaling
- **Standardization**: Zero mean, unit variance
- **Normalization**: Scale to [0,1] range
- **Robust Scaling**: Use median and IQR

### Feature Engineering
- Create new features from existing ones
- Polynomial features
- Interaction terms
- Domain-specific features

## Interview Questions

### Basic Questions
1. What is machine learning and how does it differ from traditional programming?
2. Explain the difference between supervised and unsupervised learning.
3. What is overfitting and how can you prevent it?
4. Describe the bias-variance tradeoff.

### Intermediate Questions
1. How do you handle missing data in a dataset?
2. Explain cross-validation and why it's important.
3. What's the difference between bagging and boosting?
4. How do you choose between different ML algorithms?
5. What are some techniques for feature selection?

### Advanced Questions
1. Explain the curse of dimensionality and how to address it.
2. How would you detect if your model is biased?
3. Describe different techniques for handling imbalanced datasets.
4. What are some approaches for online learning?

---
[← Back to Machine Learning](./README.md)
