# ML System Design Interview Guide

## System Design Framework

### 1. Clarify Requirements (5-10 minutes)
- **Functional Requirements**: What should the system do?
- **Non-Functional Requirements**: Scale, performance, availability
- **Constraints**: Budget, timeline, existing infrastructure
- **Success Metrics**: How do we measure success?

### 2. High-Level Design (10-15 minutes)
- **Data Flow**: Input → Processing → Model → Output
- **Key Components**: Data ingestion, training, inference, monitoring
- **Architecture Patterns**: Batch vs real-time, microservices vs monolith

### 3. Deep Dive (20-25 minutes)
- **Data Pipeline**: Collection, cleaning, feature engineering
- **Model Development**: Training, validation, selection
- **Serving Infrastructure**: API, caching, load balancing
- **Monitoring**: Performance, drift detection, alerting

### 4. Scale and Optimize (10-15 minutes)
- **Bottlenecks**: Identify performance limitations
- **Scaling Strategies**: Horizontal/vertical scaling, caching
- **Cost Optimization**: Resource utilization, model efficiency

---

## Common ML System Design Questions

### 1. News Feed Ranking System (Facebook/LinkedIn)

#### Problem Statement
Design a system to rank posts in a user's news feed.

#### Functional Requirements
- Rank posts for billions of users
- Real-time personalization
- Handle different content types (text, images, videos)
- Support engagement metrics (likes, comments, shares)

#### Non-Functional Requirements
- **Scale**: 3B users, 100M posts/day
- **Latency**: <200ms for feed generation
- **Availability**: 99.9% uptime
- **Consistency**: Eventually consistent

#### System Design

**High-Level Architecture**:
```
User Request → Load Balancer → Ranking Service → Feature Service → ML Model → Ranked Feed
                ↓
           Content Store ← Feature Store ← Training Pipeline ← Data Pipeline
```

**Key Components**:

1. **Data Collection**:
   - User interactions (clicks, likes, shares, time spent)
   - Content metadata (post type, timestamp, author)
   - User profile data (demographics, preferences, connections)
   - Context features (time of day, device type, location)

2. **Feature Engineering**:
   - **User Features**: Age, interests, activity patterns, social graph
   - **Content Features**: Post type, recency, popularity, author credibility
   - **Interaction Features**: User-content affinity, historical engagement
   - **Context Features**: Time-based patterns, device preferences

3. **Model Architecture**:
   - **Two-Stage Approach**: 
     - **Candidate Generation**: Retrieve top 1000 posts from billions
     - **Ranking**: Rank top candidates using complex model
   - **Model Types**: Deep neural networks, gradient boosting, collaborative filtering

4. **Serving Infrastructure**:
   - **Feature Store**: Pre-computed and real-time features
   - **Model Serving**: A/B testing framework, model versioning
   - **Caching**: Redis for user features and recent predictions
   - **Load Balancing**: Geographic distribution, request routing

5. **Training Pipeline**:
   - **Data Processing**: Spark/Hadoop for large-scale feature computation
   - **Model Training**: Distributed training with TensorFlow/PyTorch
   - **Evaluation**: Online/offline metrics, A/B testing
   - **Deployment**: Gradual rollout, shadow mode testing

#### Detailed Design Considerations

**Feature Store Design**:
```python
# Feature categories
user_features = {
    'static': ['age', 'location', 'interests'],
    'dynamic': ['recent_activity', 'current_session'],
    'derived': ['engagement_score', 'content_affinity']
}

content_features = {
    'metadata': ['post_type', 'timestamp', 'author_id'],
    'computed': ['popularity_score', 'quality_score'],
    'contextual': ['trending_topic', 'viral_coefficient']
}
```

**Model Training**:
- **Objective**: Maximize user engagement (CTR, time spent, positive feedback)
- **Loss Function**: Weighted combination of multiple objectives
- **Training Data**: Several months of interaction history
- **Negative Sampling**: Handle class imbalance

**A/B Testing Framework**:
- **Traffic Splitting**: User-level randomization
- **Metrics**: Engagement rate, session duration, user retention
- **Statistical Significance**: Proper hypothesis testing

#### Scaling Considerations

**Candidate Generation Optimization**:
- **Approximate Nearest Neighbors**: For content similarity
- **Collaborative Filtering**: Matrix factorization for user-item interactions
- **Graph-based Methods**: Random walks on social graph

**Real-time Serving**:
- **Feature Caching**: Redis cluster for hot features
- **Model Caching**: In-memory model serving
- **Batch Prediction**: Pre-compute scores for active users

**Data Pipeline Scaling**:
- **Stream Processing**: Kafka + Spark Streaming for real-time features
- **Batch Processing**: Hadoop/Spark for historical feature computation
- **Data Partitioning**: Shard by user_id or timestamp

#### Monitoring and Evaluation

**Offline Metrics**:
- **Precision@K**: Accuracy of top-K recommendations
- **NDCG**: Ranking quality measurement
- **AUC**: Overall model discrimination

**Online Metrics**:
- **Engagement Rate**: Click-through rate, like rate, share rate
- **Session Metrics**: Time spent, posts viewed
- **User Satisfaction**: Survey feedback, retention rate

**System Monitoring**:
- **Latency**: P50, P95, P99 response times
- **Throughput**: Requests per second, model predictions per second
- **Resource Usage**: CPU, memory, GPU utilization

#### Follow-up Questions

1. **How do you handle new users with no history?** (Cold start problem)
2. **How do you ensure content diversity?** (Avoid filter bubbles)
3. **How do you handle trending topics?** (Real-time content discovery)
4. **How do you prevent spam and low-quality content?** (Content quality filtering)

---

### 2. Search Ranking System (Google/Bing)

#### Problem Statement
Design a web search ranking system that returns relevant results for user queries.

#### System Design Overview

**Components**:
1. **Query Processing**: Parse, normalize, expand user queries
2. **Retrieval**: Find candidate documents from index
3. **Ranking**: Score and rank documents by relevance
4. **Personalization**: Adjust results based on user context

**ML Components**:
- **Query Understanding**: Intent classification, entity recognition
- **Document Scoring**: Relevance, quality, freshness scores
- **Learning to Rank**: Combine multiple signals
- **Click Prediction**: Estimate probability of user engagement

#### Detailed Architecture

**Query Processing Pipeline**:
```
User Query → Query Parser → Intent Classifier → Query Expander → Candidate Retrieval
```

**Features for Ranking**:
- **Query Features**: Length, type, ambiguity, popularity
- **Document Features**: PageRank, content quality, freshness, authority
- **Query-Document Features**: TF-IDF, BM25, semantic similarity
- **User Features**: Location, search history, preferences
- **Context Features**: Time, device, search session

**Learning to Rank Model**:
```python
# Features combination
def combine_features(query_features, doc_features, interaction_features, user_features):
    return {
        'relevance_score': semantic_similarity(query, document),
        'quality_score': page_authority * content_quality,
        'freshness_score': time_decay_factor(publish_date),
        'personalization_score': user_preference_match(user, document),
        'engagement_score': predicted_ctr * dwell_time_factor
    }
```

#### Scaling Considerations

**Index Serving**:
- **Distributed Index**: Shard documents across multiple servers
- **Caching**: Cache popular queries and results
- **Load Balancing**: Route queries based on complexity

**Model Serving**:
- **Feature Computation**: Pre-compute static features, compute dynamic features on-demand
- **Model Inference**: Use lightweight models for real-time scoring
- **Ensemble Methods**: Combine multiple specialized models

---

### 3. Recommendation System (Netflix/Amazon)

#### Problem Statement
Design a recommendation system to suggest movies/products to users.

#### Types of Recommendations
1. **Collaborative Filtering**: User-user or item-item similarity
2. **Content-Based**: Recommend based on item features
3. **Hybrid Approaches**: Combine multiple methods
4. **Deep Learning**: Neural collaborative filtering, autoencoders

#### System Architecture

**Data Sources**:
- **Explicit Feedback**: Ratings, reviews, wishlist additions
- **Implicit Feedback**: Views, clicks, purchase history, time spent
- **Content Metadata**: Genre, actors, directors, price, category
- **User Profile**: Demographics, preferences, subscription type

**Recommendation Pipeline**:
```
User → Candidate Generation → Ranking → Filtering → Diversification → Final Recommendations
```

**Model Architecture**:

1. **Two-Tower Model**: Separate encoders for users and items
2. **Deep & Wide**: Combine memorization and generalization
3. **Sequential Models**: RNNs for session-based recommendations
4. **Multi-task Learning**: Optimize for multiple objectives (CTR, conversion, engagement)

#### Implementation Details

**Feature Engineering**:
```python
user_features = {
    'demographics': ['age_group', 'gender', 'location'],
    'behavioral': ['avg_rating', 'genres_preferred', 'viewing_hours'],
    'temporal': ['recent_watches', 'seasonal_preferences'],
    'social': ['friends_activity', 'trending_content']
}

item_features = {
    'content': ['genre', 'duration', 'release_year', 'cast'],
    'popularity': ['view_count', 'rating', 'trending_score'],
    'contextual': ['seasonal_relevance', 'device_compatibility']
}
```

**Cold Start Solutions**:
- **New Users**: Onboarding questionnaire, demographic-based recommendations
- **New Items**: Content-based features, similar item recommendations
- **Popularity Baseline**: Trending content for insufficient data

**Evaluation Metrics**:
- **Offline**: Precision@K, Recall@K, NDCG, diversity metrics
- **Online**: CTR, conversion rate, session duration, user retention

#### Scaling Strategies

**Candidate Generation**:
- **Matrix Factorization**: Scalable collaborative filtering
- **LSH (Locality Sensitive Hashing)**: Fast similarity computation
- **Graph-based**: Random walks on user-item bipartite graph

**Real-time Serving**:
- **Pre-computation**: Generate recommendations offline for active users
- **Feature Store**: Real-time user state and item metadata
- **Model Serving**: Lightweight models for online scoring

---

### 4. Fraud Detection System (PayPal/Stripe)

#### Problem Statement
Design a real-time fraud detection system for financial transactions.

#### Key Challenges
- **Real-time Processing**: Decisions within milliseconds
- **Class Imbalance**: Very few fraudulent transactions (<1%)
- **Adversarial Environment**: Fraudsters adapt to detection methods
- **False Positives**: Legitimate transactions shouldn't be blocked
- **Regulatory Compliance**: Audit trail and explainability

#### System Architecture

**Real-time Pipeline**:
```
Transaction → Feature Extraction → Risk Scoring → Decision Engine → Action (Approve/Decline/Review)
```

**Batch Pipeline**:
```
Historical Data → Feature Engineering → Model Training → Model Validation → Model Deployment
```

**Feature Categories**:

1. **Transaction Features**:
   - Amount, merchant, location, time
   - Payment method, currency
   - Transaction frequency, velocity

2. **User Features**:
   - Account age, verification status
   - Historical spending patterns
   - Geographic distribution of transactions

3. **Merchant Features**:
   - Business type, risk category
   - Historical fraud rate
   - Transaction volume patterns

4. **Network Features**:
   - Device fingerprinting
   - IP geolocation
   - Social network connections

**ML Models**:

1. **Real-time Scoring**:
   - **Gradient Boosting**: XGBoost/LightGBM for tabular data
   - **Neural Networks**: Deep learning for complex patterns
   - **Anomaly Detection**: Isolation forest, autoencoders

2. **Batch Processing**:
   - **Graph Neural Networks**: Fraud ring detection
   - **Sequence Models**: Transaction pattern analysis
   - **Ensemble Methods**: Combine multiple model predictions

#### Implementation Details

**Feature Store Architecture**:
```python
# Real-time features
realtime_features = {
    'transaction': compute_transaction_features(transaction),
    'user_velocity': get_user_transaction_velocity(user_id, time_window),
    'merchant_risk': get_merchant_risk_score(merchant_id),
    'device_fingerprint': extract_device_features(request_headers)
}

# Batch features (pre-computed)
batch_features = {
    'user_profile': get_user_historical_patterns(user_id),
    'merchant_profile': get_merchant_statistics(merchant_id),
    'network_features': get_graph_based_features(user_id)
}
```

**Decision Engine**:
```python
def make_fraud_decision(risk_score, transaction_amount, user_tier):
    if risk_score > HIGH_RISK_THRESHOLD:
        return "DECLINE"
    elif risk_score > MEDIUM_RISK_THRESHOLD:
        if transaction_amount > LARGE_AMOUNT_THRESHOLD:
            return "MANUAL_REVIEW"
        else:
            return "APPROVE_WITH_MONITORING"
    else:
        return "APPROVE"
```

**Model Training Strategy**:
- **Imbalanced Learning**: SMOTE, cost-sensitive learning, focal loss
- **Online Learning**: Update models with new fraud patterns
- **Adversarial Training**: Robust models against fraud evolution

#### Monitoring and Feedback

**Performance Metrics**:
- **Precision**: Percentage of flagged transactions that are actually fraudulent
- **Recall**: Percentage of fraudulent transactions that are detected  
- **False Positive Rate**: Legitimate transactions incorrectly flagged
- **Processing Latency**: Time to make decision

**Feedback Loop**:
- **Labeling**: Manual review team provides ground truth
- **Model Retraining**: Incorporate new fraud patterns
- **A/B Testing**: Compare model versions safely

#### Scaling Considerations

**Real-time Requirements**:
- **Low Latency**: <100ms decision time
- **High Throughput**: Handle peak transaction volumes
- **Fault Tolerance**: Fail-safe defaults when models unavailable

**Data Pipeline Scaling**:
- **Stream Processing**: Kafka + Storm/Flink for real-time features
- **Feature Store**: Redis/Cassandra for fast feature retrieval
- **Model Serving**: Containerized models with auto-scaling

---

### 5. Building a Code Generation System (GitHub Copilot/CodePilot)

#### Problem Statement
Design a system that converts a general pre-trained transformer model into a Python coding agent.

#### Key Challenges
- **Non-deterministic Output**: LLMs are probabilistic by nature
- **Language Specificity**: Model needs to recognize programming context
- **Code Quality**: Generated code must be syntactically correct
- **Grammar Constraints**: Ensure output follows programming language syntax

#### System Architecture

**High-Level Pipeline**:
```
User Prompt → Context Analysis → Grammar Constraining → Model Inference → Code Validation → Response
```

**Key Components**:

1. **Context Recognition**:
   - **Intent Classification**: Determine if request is code-related
   - **Language Detection**: Identify target programming language
   - **Task Classification**: Code generation, debugging, explanation

2. **Grammar Constraining System**:
   - **Syntax Trees**: Use AST to guide token generation
   - **Grammar Rules**: Enforce programming language syntax
   - **Constrained Decoding**: Limit token choices to valid syntax

3. **Model Adaptation**:
   - **Prompt Engineering**: Add programming context to prompts
   - **Fine-tuning**: Train on code-specific datasets
   - **Multi-task Learning**: Code generation, completion, debugging

#### Deep Dive: Grammar Constraining

**Problem**: Raw transformer generates probabilistic tokens without understanding syntax

**Solution Framework**:
```python
class GrammarConstrainedDecoder:
    def __init__(self, grammar_rules, base_model):
        self.grammar = grammar_rules
        self.model = base_model
        self.parser = PythonParser()
        
    def generate_code(self, prompt, max_tokens=500):
        """Generate code with grammar constraints"""
        context = self.add_programming_context(prompt)
        
        tokens = []
        current_state = self.parser.get_initial_state()
        
        for _ in range(max_tokens):
            # Get model predictions
            logits = self.model.predict_next_token(context + tokens)
            
            # Apply grammar constraints
            valid_tokens = self.get_valid_tokens(current_state)
            constrained_logits = self.apply_constraints(logits, valid_tokens)
            
            # Sample next token
            next_token = self.sample_token(constrained_logits)
            tokens.append(next_token)
            
            # Update parser state
            current_state = self.parser.update_state(current_state, next_token)
            
            if self.is_complete(current_state):
                break
                
        return self.detokenize(tokens)
```

**Grammar Rules Implementation**:
```python
# Python grammar constraints
python_grammar = {
    'statement_start': ['def', 'class', 'if', 'for', 'while', 'try', 'import'],
    'after_def': ['<identifier>'],
    'after_identifier': ['(', ':'],
    'after_colon': ['\n', '<indent>'],
    'expression_tokens': ['<identifier>', '<number>', '<string>', '(', '[', '{']
}
```

#### Model Conditioning Strategies

**1. Prompt Engineering**:
```python
def create_coding_prompt(user_request):
    return f"""
You are a Python programming assistant. Generate clean, well-documented Python code.

Task: {user_request}

Requirements:
- Use proper Python syntax
- Include docstrings for functions
- Handle edge cases
- Follow PEP 8 style guidelines

```python
"""
```

**2. Temperature Control**:
```python
class TemperatureController:
    def __init__(self):
        self.base_temp = 0.1  # Low for code generation
        
    def adjust_temperature(self, context):
        """Adjust temperature based on generation context"""
        if self.is_creative_task(context):
            return 0.8  # Higher for creative solutions
        elif self.is_syntax_critical(context):
            return 0.05  # Very low for syntax
        else:
            return self.base_temp
            
    def is_creative_task(self, context):
        """Detect if task requires creativity"""
        creative_keywords = ['design', 'architecture', 'creative', 'innovative']
        return any(word in context.lower() for word in creative_keywords)
```

**3. Constrained Sampling**:
```python
def constrained_sampling(logits, valid_token_ids, temperature=0.1):
    """Sample from valid tokens only"""
    # Mask invalid tokens
    masked_logits = logits.copy()
    masked_logits[~valid_token_ids] = -float('inf')
    
    # Apply temperature
    scaled_logits = masked_logits / temperature
    
    # Sample
    probabilities = softmax(scaled_logits)
    return np.random.choice(len(probabilities), p=probabilities)
```

#### Addressing Non-Determinism

**Why Transformers are Non-Deterministic**:
1. **Probabilistic Sampling**: Model outputs probability distributions
2. **Temperature Scaling**: Controls randomness in generation
3. **Nucleus/Top-p Sampling**: Filters low-probability tokens
4. **Dropout**: Random neurons disabled during inference

**Controlling Determinism**:
```python
class DeterministicConfig:
    def __init__(self):
        self.temperature = 0.0  # Greedy decoding
        self.top_p = None      # Disable nucleus sampling
        self.seed = 42         # Fixed random seed
        self.dropout = 0.0     # Disable dropout
        
def make_deterministic(model, config):
    """Configure model for deterministic output"""
    model.eval()  # Disable dropout
    torch.manual_seed(config.seed)
    return model
```

#### Advanced Techniques

**1. Tree-Sitter Integration**:
```python
class TreeSitterConstrainer:
    def __init__(self, language='python'):
        self.parser = tree_sitter.Parser()
        self.parser.set_language(tree_sitter.Language(f'tree-sitter-{language}'))
        
    def get_valid_completions(self, partial_code, cursor_position):
        """Get valid token completions at cursor position"""
        tree = self.parser.parse(bytes(partial_code, 'utf8'))
        node = tree.root_node.descendant_for_point(cursor_position)
        
        return self.get_expected_tokens(node)
```

**2. Multi-Pass Generation**:
```python
def multi_pass_code_generation(prompt, model, passes=3):
    """Generate code with multiple refinement passes"""
    
    # Pass 1: Generate initial structure
    structure = model.generate(prompt, temperature=0.3, 
                              constraint_type='structure')
    
    # Pass 2: Fill in implementation details  
    implementation = model.generate(structure, temperature=0.1,
                                   constraint_type='implementation')
    
    # Pass 3: Add error handling and documentation
    final_code = model.generate(implementation, temperature=0.05,
                               constraint_type='refinement')
    
    return final_code
```

#### Temperature Settings Deep Dive

**Temperature Effects**:
- **T = 0.0**: Deterministic (always pick highest probability token)
- **T = 0.1**: Very focused, good for code generation
- **T = 0.7**: Balanced creativity and coherence
- **T = 1.0**: Default sampling from model distribution
- **T > 1.0**: More random, creative but less coherent

**When to Use High Temperature**:
1. **Creative Problem Solving**: Generate novel approaches
2. **Brainstorming**: Multiple solution alternatives
3. **Breaking Patterns**: Avoid repetitive solutions
4. **Exploration**: Discover unexpected solutions

```python
def adaptive_temperature_strategy(task_type, context):
    """Dynamically adjust temperature based on task"""
    
    temperature_map = {
        'syntax_completion': 0.05,     # Very low for exact syntax
        'bug_fixing': 0.1,             # Low for precise corrections
        'code_generation': 0.2,        # Moderate for structured code
        'algorithm_design': 0.6,       # Higher for creative algorithms
        'architecture_design': 0.8,    # High for system design
        'brainstorming': 1.0          # Highest for idea generation
    }
    
    base_temp = temperature_map.get(task_type, 0.3)
    
    # Adjust based on context
    if 'multiple solutions' in context:
        base_temp *= 1.5
    if 'precise' in context or 'exact' in context:
        base_temp *= 0.5
        
    return min(base_temp, 1.0)
```

#### Follow-up Questions

1. **How do you handle syntax errors in generated code?**
   - Real-time validation, error correction models, incremental parsing

2. **How do you ensure the model follows specific coding styles?**
   - Style-aware training data, linting integration, style prompts

3. **How would you handle different programming languages?**
   - Multi-language training, language-specific decoders, transfer learning

4. **How do you prevent the model from generating harmful code?**
   - Safety filters, code analysis, sandbox execution, content policies

5. **How would you implement code completion vs full generation?**
   - Context-aware models, different temperature settings, prefix conditioning

---

## LLM and Transformer Specific Questions

### Transformer Architecture Questions

#### Q1: Should transformers always give the same output?
**Expected Answer**: 
- **No**, transformers are probabilistic models that output token probability distributions
- **Deterministic behavior** possible with temperature=0 (greedy decoding) and fixed random seeds
- **Non-determinism sources**: Temperature scaling, nucleus sampling, dropout, attention randomness
- **Trade-offs**: Determinism vs creativity, reproducibility vs diversity

**Follow-up**: When would you want deterministic vs non-deterministic behavior?

#### Q2: Why are LLMs and transformers non-deterministic?
**Expected Answer**:
1. **Sampling Process**: Models generate probability distributions, not fixed outputs
2. **Temperature Scaling**: Controls randomness in token selection
3. **Top-p/Top-k Sampling**: Filters tokens, introduces randomness
4. **Dropout**: Random neuron deactivation during training/inference
5. **Attention Mechanisms**: Soft attention can have slight variations
6. **Hardware Differences**: Floating-point precision variations

**Follow-up**: How would you make a transformer completely deterministic?

#### Q3: What is temperature setting in LLMs?
**Expected Answer**:
- **Definition**: Hyperparameter that controls randomness in token generation
- **Formula**: `softmax(logits / temperature)`
- **Low temperature (0.1)**: More focused, deterministic output
- **High temperature (1.0+)**: More random, creative output
- **Temperature 0**: Greedy decoding (always pick highest probability)

**Follow-up**: How does temperature affect the probability distribution?

#### Q4: Why would we set high temperature?
**Expected Answer**:
- **Creativity**: Generate novel, unexpected solutions
- **Diversity**: Avoid repetitive or predictable outputs
- **Exploration**: Discover alternative approaches
- **Brainstorming**: Generate multiple ideas
- **Breaking Patterns**: Overcome model biases

**Follow-up**: What are the risks of using very high temperature?

#### Q5: How to convert a general model into a Python coding agent?
**Expected Answer**:
1. **Grammar Constraining**: Limit token generation to valid Python syntax
2. **Prompt Engineering**: Add programming context and instructions
3. **Fine-tuning**: Train on code-specific datasets
4. **Constrained Decoding**: Use syntax parsers to guide generation
5. **Multi-stage Generation**: Structure → Implementation → Refinement
6. **Validation**: Syntax checking and code execution testing

**Follow-up**: How do you implement grammar constraining in practice?
