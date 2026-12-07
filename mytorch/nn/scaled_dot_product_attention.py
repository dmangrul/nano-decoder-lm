import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    """
    Scaled Dot Product Attention
    """ 
    def __init__(self):
        '''
        Initialize the ScaledDotProductAttention class.
        '''
        # Softmax over the key/source axis (last dimension of the score matrix)
        self.eps = 1e10 # DO NOT MODIFY
        self.softmax = Softmax(dim=-1)
        
    
    def forward(self, Q, K, V, mask=None):
        """
        :param Q: Query matrix of shape (N, ..., H, L, E) where L is target sequence length
        :param K: Key matrix of shape (N, ..., H, S, E) where S is source sequence length
        :param V: Value matrix of shape (N, ..., H, S, Ev) where Ev is value dimension
        :param mask: Boolean mask matrix of shape (N, ..., H, L, S) or broadcastable shape where 1/True indicates a position to ignore
        :return: Output matrix of shape (N, ..., H, L, Ev)
        """
        self.Q = Q
        self.K = K
        self.V = V

        d_k = Q.shape[-1]
        
        # Calculate attention scores
        scaled_dot_product = np.matmul(Q, np.swapaxes(K, -1, -2)) / np.sqrt(d_k)
        
        # Apply mask before softmax if provided. A fully masked query row must
        # have zero attention probabilities and zero output, without NaNs.
        # Keep the stored softmax values consistent for backward as well.
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            scaled_dot_product = np.where(mask, -self.eps, scaled_dot_product)

        # Softmax over the source positions
        attention = self.softmax.forward(scaled_dot_product)

        if mask is not None:
            # Masked entries are exactly zero; a row that was masked everywhere
            # (which softmax turns into a uniform row) becomes all zeros.
            attention = np.where(mask, 0.0, attention).astype(attention.dtype, copy=False)
            # backward must see the zeroed probabilities, not the uniform ones
            self.softmax.A = attention
        self.attention_scores = attention

        # Calculate final output
        return np.matmul(self.attention_scores, V)
    
    def backward(self, d_output):
        """
        :param d_output: Gradient of loss wrt output of shape (N, ..., H, L, Ev)
        :return: Gradient of loss wrt input Q, K, V
        """
        d_k = self.Q.shape[-1]

        # Calculate gradients for V
        d_V = np.matmul(np.swapaxes(self.attention_scores, -1, -2), d_output)
        
        # Calculate gradients for attention scores
        d_attention_scores = np.matmul(d_output, np.swapaxes(self.V, -1, -2))
        d_scaled_dot_product = self.softmax.backward(d_attention_scores)
        
        # Scale gradients by sqrt(d_k)
        d_scaled_dot_product = d_scaled_dot_product / np.sqrt(d_k)
        
        # Calculate gradients for Q and K
        d_Q = np.matmul(d_scaled_dot_product, self.K)
        d_K = np.matmul(np.swapaxes(d_scaled_dot_product, -1, -2), self.Q)
        
        # Return gradients for Q, K, V
        return d_Q, d_K, d_V
