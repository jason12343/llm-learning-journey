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


# ========== 任务 2: 实现 Q/K/V 变换 ==========
def qkv_transform(x, W_Q, W_K, W_V):
    """
    x: 输入向量 (d_model,)
    W_Q, W_K, W_V: 变换矩阵 (d_model, d_k)
    返回: Q, K, V 向量
    """
    # TODO: 实现
    Q = None
    K = None
    V = None
    return Q, K, V


# ========== 任务 3: 实现缩放点积注意力 ==========
def scaled_dot_product_attention(Q, K, V, d_k):
    """
    实现: Attention = softmax(Q · K^T / √d_k) · V
    """
    # TODO: 实现这个函数
    # 1. 计算 Q · K^T
    # 2. 缩放（除以 √d_k）
    # 3. Softmax
    # 4. 加权求和
    pass
    return context, attention_weights


if __name__ == "__main__":
    # ===== 任务 1 测试 =====
    word_a = np.array([0.2, 0.8, 0.3, 0.5, 0.1, 0.9, 0.4, 0.7])
    word_b = np.array([0.1, 0.7, 0.2, 0.6, 0.2, 0.8, 0.3, 0.6])
    print(f"余弦相似度: {cosine_similarity(word_a, word_b):.4f}")

    # ===== 任务 2 测试 =====
    d_model = 8
    d_k = 4
    x = np.random.randn(d_model)
    W_Q = np.random.randn(d_model, d_k)
    W_K = np.random.randn(d_model, d_k)
    W_V = np.random.randn(d_model, d_k)
    Q, K, V = qkv_transform(x, W_Q, W_K, W_V)
    print(f"Q shape: {Q.shape}, K shape: {K.shape}, V shape: {V.shape}")

    # ===== 任务 3 测试 =====
    Q = np.random.randn(3, 4)
    K = np.random.randn(3, 4)
    V = np.random.randn(3, 4)
    context, weights = scaled_dot_product_attention(Q, K, V, d_k=4)
    print(f"上下文向量 shape: {context.shape}")
    print(f"注意力权重 shape: {weights.shape}")
    print(f"注意力权重（第一行，应该和为1）: {weights[0].sum():.4f}")
