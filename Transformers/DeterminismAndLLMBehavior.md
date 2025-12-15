# Transformer Determinism and LLM Behavior

## Core Questions About Transformer Behavior

### 1. Should Transformers Always Give the Same Output?

#### Answer: No - Here's Why

Transformers are **probabilistic models** that naturally produce different outputs for the same input due to several factors:

#### Sources of Non-Determinism

1. **Sampling Process**:
   ```python
   # Model outputs probability distribution, not fixed tokens
   logits = model.forward(input_tokens)
   probabilities = softmax(logits / temperature)
   next_token = sample(probabilities)  # This introduces randomness
   ```

2. **Temperature Scaling**:
   ```python
   def sample_with_temperature(logits, temperature=1.0):
       scaled_logits = logits / temperature
       probabilities = softmax(scaled_logits)
       return torch.multinomial(probabilities, 1)
   ```

3. **Nucleus (Top-p) Sampling**:
   ```python
   def nucleus_sampling(logits, p=0.9):
       sorted_logits, sorted_indices = torch.sort(logits, descending=True)
       cumulative_probs = torch.cumsum(softmax(sorted_logits), dim=-1)
       
       # Remove tokens with cumulative probability above threshold
       sorted_indices_to_remove = cumulative_probs > p
       logits[sorted_indices[sorted_indices_to_remove]] = -float('inf')
       
       return sample(softmax(logits))
   ```

#### Making Transformers Deterministic

To achieve consistent outputs:

```python
import torch
import random
import numpy as np

def make_deterministic(seed=42):
    """Make transformer outputs deterministic"""
    # Set all random seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # Disable dropout
    model.eval()
    
    # Use greedy decoding (temperature = 0)
    generation_config = {
        'temperature': 0.0,      # Greedy decoding
        'do_sample': False,      # No sampling
        'top_p': None,          # Disable nucleus sampling
        'top_k': None,          # Disable top-k sampling
    }
    
    return generation_config
```

#### Trade-offs

| Aspect | Deterministic | Non-Deterministic |
|--------|---------------|-------------------|
| **Reproducibility** | ✅ Consistent results | ❌ Different outputs |
| **Creativity** | ❌ Repetitive | ✅ Diverse and novel |
| **Quality Control** | ✅ Predictable | ❌ Variable quality |
| **Use Cases** | Code generation, factual QA | Creative writing, brainstorming |

---

### 2. Temperature Settings in Detail

#### What is Temperature?

Temperature controls the **randomness** in token generation by scaling the logits before applying softmax:

```python
def temperature_scaling(logits, temperature):
    """
    temperature < 1.0: More focused (sharper distribution)
    temperature = 1.0: Original distribution
    temperature > 1.0: More random (flatter distribution)
    """
    return logits / temperature
```

#### Temperature Effects Visualization

```python
import torch
import matplotlib.pyplot as plt

# Example logits
logits = torch.tensor([2.0, 1.0, 0.5, 0.1, -0.5])
temperatures = [0.1, 0.5, 1.0, 2.0]

for temp in temperatures:
    scaled_logits = logits / temp
    probs = torch.softmax(scaled_logits, dim=0)
    
    plt.plot(probs.numpy(), label=f'T={temp}')
    
plt.legend()
plt.title('Probability Distribution at Different Temperatures')
plt.xlabel('Token Index')
plt.ylabel('Probability')
plt.show()
```

#### When to Use Different Temperatures

**Low Temperature (0.1 - 0.3)**:
- **Use Cases**: Code generation, factual answers, translations
- **Behavior**: Focused, deterministic, high-confidence choices
- **Example**: "The capital of France is Paris" (always consistent)

**Medium Temperature (0.5 - 0.8)**:
- **Use Cases**: Balanced conversation, explanations
- **Behavior**: Some variety while maintaining coherence
- **Example**: Multiple ways to explain a concept

**High Temperature (0.9 - 1.5)**:
- **Use Cases**: Creative writing, brainstorming, idea generation
- **Behavior**: More random, diverse, creative outputs
- **Example**: Poetry, creative stories, novel solutions

```python
class AdaptiveTemperatureController:
    def __init__(self):
        self.task_temperatures = {
            'code_generation': 0.1,
            'factual_qa': 0.2,
            'explanation': 0.5,
            'conversation': 0.7,
            'creative_writing': 1.0,
            'brainstorming': 1.2
        }
    
    def get_temperature(self, task_type, creativity_level=1.0):
        base_temp = self.task_temperatures.get(task_type, 0.7)
        return base_temp * creativity_level
```

---

### 3. Why Use High Temperature?

#### Benefits of High Temperature

1. **Creativity and Innovation**:
   ```python
   # Low temperature: Always picks "obvious" solution
   prompt = "How to sort a list?"
   # T=0.1: "Use the sorted() function"
   
   # High temperature: Explores alternatives  
   # T=1.0: "Use quicksort", "Try merge sort", "Consider radix sort"
   ```

2. **Avoiding Local Optima**:
   ```python
   def explore_solutions(prompt, model, num_attempts=5):
       solutions = []
       for i in range(num_attempts):
           # High temperature for exploration
           solution = model.generate(prompt, temperature=1.2)
           solutions.append(solution)
       
       # Evaluate and pick best
       return select_best_solution(solutions)
   ```

3. **Breaking Repetitive Patterns**:
   ```python
   # Low temp might get stuck in loops
   "The answer is X. The answer is X. The answer is X..."
   
   # High temp provides variation
   "The solution could be X. Alternatively, Y might work. Another approach is Z."
   ```

4. **Diverse Data Generation**:
   ```python
   def generate_training_data(base_examples, model, temperature=1.1):
       """Generate diverse training examples"""
       augmented_data = []
       
       for example in base_examples:
           # Generate multiple variations
           for _ in range(3):
               variation = model.paraphrase(example, temperature=temperature)
               augmented_data.append(variation)
       
       return augmented_data
   ```

#### Risks of Very High Temperature

1. **Incoherence**: Logic breaks down, nonsensical outputs
2. **Factual Errors**: Model "hallucinates" incorrect information  
3. **Quality Degradation**: Grammar and structure suffer
4. **Unpredictability**: Hard to control output quality

#### Optimal Temperature Strategies

```python
class DynamicTemperature:
    def __init__(self):
        self.history = []
        
    def adjust_temperature(self, current_temp, output_quality, diversity_needed):
        """Dynamically adjust temperature based on feedback"""
        
        if output_quality < 0.7:  # Quality too low
            return max(0.1, current_temp * 0.8)  # Reduce temperature
        
        elif diversity_needed and len(set(self.history[-5:])) < 3:
            return min(1.5, current_temp * 1.2)  # Increase for diversity
        
        else:
            return current_temp  # Maintain current setting
```

---

### 4. Converting General Model to Python Coding Agent

#### The Challenge

A general pre-trained transformer:
- **Doesn't understand code context** by default
- **Generates probabilistic tokens** without syntax awareness
- **Lacks programming-specific knowledge** in its base form

#### Solution: Grammar Constraining

**Core Concept**: Limit the model's token choices to only those that result in valid Python syntax.

#### Implementation Approach

```python
class GrammarConstrainedDecoder:
    def __init__(self, model, python_grammar):
        self.model = model
        self.grammar = python_grammar
        self.parser = PythonParser()
        
    def constrained_generate(self, prompt, max_tokens=200):
        """Generate Python code with grammar constraints"""
        
        # Add programming context
        coding_prompt = self._add_coding_context(prompt)
        
        generated_tokens = []
        parser_state = self.parser.initialize()
        
        for step in range(max_tokens):
            # Get model predictions
            logits = self.model.get_next_token_logits(
                coding_prompt + generated_tokens
            )
            
            # Apply grammar constraints
            valid_tokens = self.grammar.get_valid_next_tokens(parser_state)
            constrained_logits = self._apply_constraints(logits, valid_tokens)
            
            # Sample next token (with low temperature for code)
            next_token = self._sample(constrained_logits, temperature=0.1)
            generated_tokens.append(next_token)
            
            # Update parser state
            parser_state = self.parser.update_state(parser_state, next_token)
            
            # Check if we have complete valid syntax
            if self.parser.is_complete_statement(parser_state):
                break
                
        return self._detokenize(generated_tokens)
```

#### Grammar Rules Implementation

```python
class PythonGrammar:
    def __init__(self):
        self.syntax_rules = {
            'statement_start': ['def', 'class', 'if', 'for', 'while', 'return', 'import'],
            'after_def': ['IDENTIFIER'],
            'after_identifier': ['(', ':', '=', '.'],
            'after_colon': ['NEWLINE', 'INDENT'],
            'expression_tokens': ['IDENTIFIER', 'NUMBER', 'STRING', '(', '[', '{'],
            'operators': ['+', '-', '*', '/', '==', '!=', '<', '>', 'and', 'or'],
        }
    
    def get_valid_next_tokens(self, current_state):
        """Return valid tokens based on current parser state"""
        
        if current_state.expects_statement:
            return self.syntax_rules['statement_start']
        
        elif current_state.last_token == 'def':
            return self.syntax_rules['after_def']
            
        elif current_state.in_expression:
            return self.syntax_rules['expression_tokens'] + self.syntax_rules['operators']
            
        # ... more grammar rules
        
        return self._get_all_tokens()  # Fallback
```

#### Tree-Sitter Integration (Advanced)

```python
import tree_sitter
from tree_sitter import Language, Parser

class TreeSitterConstrainer:
    def __init__(self):
        # Load Python grammar
        Python = Language('tree-sitter-python.so', 'python')
        self.parser = Parser()
        self.parser.set_language(Python)
    
    def get_valid_completions(self, partial_code, cursor_pos):
        """Get valid token completions using Tree-sitter"""
        
        tree = self.parser.parse(bytes(partial_code, 'utf8'))
        
        # Find node at cursor position
        node = tree.root_node.descendant_for_point(cursor_pos)
        
        # Determine expected syntax based on node type
        if node.type == 'function_definition':
            if cursor_pos.column < len('def'):
                return ['def']
            else:
                return ['IDENTIFIER']  # Function name expected
        
        elif node.type == 'if_statement':
            return ['IDENTIFIER', '(', 'NUMBER', 'STRING']
        
        # ... handle more node types
        
        return self._get_context_appropriate_tokens(node)
```

#### Multi-Stage Code Generation

```python
class MultiStageCodeGenerator:
    def __init__(self, model):
        self.model = model
        self.stages = ['structure', 'implementation', 'refinement']
    
    def generate_code(self, user_request):
        """Generate code in multiple passes"""
        
        # Stage 1: Generate code structure
        structure_prompt = f"""
        Create the basic structure for: {user_request}
        Only include function definitions, class definitions, and main logic flow.
        Leave implementation details as comments.
        """
        
        structure = self.model.generate(
            structure_prompt, 
            temperature=0.3,
            constraints='structure_only'
        )
        
        # Stage 2: Fill in implementation
        implementation_prompt = f"""
        Complete this code structure with full implementation:
        {structure}
        
        Add all necessary logic, error handling, and edge cases.
        """
        
        implementation = self.model.generate(
            implementation_prompt,
            temperature=0.1,  # Lower temp for precise implementation
            constraints='full_syntax'
        )
        
        # Stage 3: Add documentation and optimize
        final_prompt = f"""
        Refine this code with documentation and optimizations:
        {implementation}
        
        Add docstrings, type hints, and improve efficiency.
        """
        
        final_code = self.model.generate(
            final_prompt,
            temperature=0.05,  # Very low for final polish
            constraints='full_syntax'
        )
        
        return final_code
```

#### Handling Context Recognition

The key insight for "create a mobile app" → Python code:

```python
class ContextRecognizer:
    def __init__(self):
        self.language_indicators = {
            'python': ['function', 'def', 'class', 'import', 'python'],
            'javascript': ['function', 'const', 'let', 'var', 'node'],
            'java': ['public', 'class', 'static', 'void', 'java'],
        }
    
    def detect_programming_context(self, prompt):
        """Determine if prompt requires code generation"""
        
        code_keywords = [
            'create', 'build', 'implement', 'write code', 
            'function', 'program', 'script', 'app'
        ]
        
        if any(keyword in prompt.lower() for keyword in code_keywords):
            return True, self._detect_language(prompt)
        
        return False, None
    
    def enhance_prompt_for_coding(self, original_prompt, target_language='python'):
        """Add coding context to generic prompts"""
        
        coding_context = f"""
        You are a Python programming assistant. 
        Generate clean, well-documented Python code for the following request:
        
        {original_prompt}
        
        Requirements:
        - Use proper Python syntax and conventions
        - Include docstrings and type hints
        - Handle edge cases and errors
        - Follow PEP 8 style guidelines
        
        ```python
        """
        
        return coding_context
```

#### Interview Follow-up Questions

1. **Q: How do you handle syntax errors in generated code?**
   ```python
   def validate_and_fix(generated_code):
       try:
           ast.parse(generated_code)  # Check syntax
           return generated_code
       except SyntaxError as e:
           return self.fix_syntax_error(generated_code, e)
   ```

2. **Q: How do you ensure the generated code actually works?**
   ```python
   def test_generated_code(code, test_cases):
       exec_globals = {}
       exec(code, exec_globals)
       
       for test_input, expected_output in test_cases:
           actual_output = exec_globals['main_function'](test_input)
           assert actual_output == expected_output
   ```

3. **Q: How would you handle different programming languages?**
   - Multi-language training data
   - Language-specific grammar rules
   - Shared architectural patterns with language-specific decoders

---

## Implementation Tips

### Practical Grammar Constraining

1. **Start Simple**: Begin with basic syntax rules
2. **Incremental Complexity**: Add more sophisticated constraints gradually  
3. **Error Recovery**: Handle invalid states gracefully
4. **Performance**: Cache grammar rules for efficiency
5. **Testing**: Validate generated code automatically

### Production Considerations

1. **Latency**: Grammar checking adds computational overhead
2. **Scalability**: Pre-compute grammar states when possible
3. **Robustness**: Handle edge cases and malformed inputs
4. **Monitoring**: Track generation quality and syntax correctness

---
[← Back to Transformers](./README.md)
