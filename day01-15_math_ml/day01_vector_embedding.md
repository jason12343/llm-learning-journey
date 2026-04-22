# Day 1-3 | 线性代数与 Embedding

## 核心概念

### 1. 向量：空间的点

向量是 AI 里最基础的概念。Embedding 就是把文字/图像/声音映射到向量空间。

```python
import numpy as np

# 两个词向量（假设 8 维）
king = np.array([0.2, 0.8, 0.3, 0.5, 0.1, 0.9, 0.4, 0.7])
queen = np.array([0.1, 0.7, 0.2, 0.6, 0.2, 0.8, 0.3, 0.6])

# king - man + woman ≈ queen
# 这就是 Word2Vec 的核心思想：词的语义可以由向量运算捕获
```

### 2. 矩阵：线性变换

矩阵乘法 = 旋转 + 缩放 + 投影
在 Transformer 里：W_Q、W_K、W_V 都是可学习的矩阵

### 3. Q/K/V 注意力机制

```python
# Q (Query): 我在找什么
# K (Key): 我包含什么信息
# V (Value): 如果匹配上，我提供什么内容

# Attention = softmax(Q · K^T / √d_k) · V
```

---

## 今日代码任务

**文件:** `day01-15_math_ml/day01_vector_embedding.py`

```python
import numpy as np

# ========== 任务 1: 计算余弦相似度 ==========
def cosine_similarity(a, b):
    """
    计算两个向量的余弦相似度
    公式: cos(θ) = (A · B) / (||A|| × ||B||)
    返回值范围: -1 到 1，越接近 1 表示越相似
    """
    # TODO: 实现这个函数
    pass

# 测试
word_a = np.array([0.2, 0.8, 0.3, 0.5, 0.1, 0.9, 0.4, 0.7])
word_b = np.array([0.1, 0.7, 0.2, 0.6, 0.2, 0.8, 0.3, 0.6])

print(f"余弦相似度: {cosine_similarity(word_a, word_b):.4f}")
# 预期: 接近 0.99（两个向量很接近）


# ========== 任务 2: 实现 Q/K/V 变换 ==========
def qkv_transform(x, W_Q, W_K, W_V):
    """
    x: 输入向量 (d_model,)
    W_Q, W_K, W_V: 变换矩阵 (d_model, d_k)
    返回: Q, K, V 向量
    """
    # TODO: 实现矩阵乘法
    Q = None  # x @ W_Q
    K = None  # x @ W_K
    V = None  # x @ W_V
    return Q, K, V


# 测试
d_model = 8
d_k = 4
x = np.random.randn(d_model)
W_Q = np.random.randn(d_model, d_k)
W_K = np.random.randn(d_model, d_k)
W_V = np.random.randn(d_model, d_k)

Q, K, V = qkv_transform(x, W_Q, W_K, W_V)
print(f"Q shape: {Q.shape}, K shape: {K.shape}, V shape: {V.shape}")


# ========== 任务 3: 实现缩放点积注意力 ==========
def scaled_dot_product_attention(Q, K, V, d_k):
    """
    实现: Attention = softmax(Q · K^T / √d_k) · V
    """
    # 1. 计算 Q · K^T
    scores = None  # TODO: 实现
    
    # 2. 缩放（除以 √d_k）
    scaled_scores = None  # TODO: 实现
    
    # 3. Softmax
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    attention_weights = softmax(scaled_scores)
    
    # 4. 加权求和
    context = None  # TODO: attention_weights @ V
    
    return context, attention_weights


# 测试
Q = np.random.randn(3, 4)  # 3 个 token，4 维
K = np.random.randn(3, 4)
V = np.random.randn(3, 4)
context, weights = scaled_dot_product_attention(Q, K, V, d_k=4)
print(f"上下文向量 shape: {context.shape}")
print(f"注意力权重 shape: {weights.shape}")
print(f"注意力权重（第一行，应该和为1）: {weights[0].sum():.4f}")
```

---

## 完成标准

1. `cosine_similarity` 正确计算余弦相似度
2. `qkv_transform` 正确实现矩阵乘法
3. `scaled_dot_product_attention` 输出形状正确，注意力权重每行和为 1

---

## 延伸思考（完成后想想）

1. 为什么注意力分数要除以 √d_k？
2. 如果 Q 和 K 完全相同，注意力权重会变成什么样？
3. 余弦相似度和点积有什么关系？
