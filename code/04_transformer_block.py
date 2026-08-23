import torch
import torch.nn as nn

torch.manual_seed(42)

class SelfAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.W_q = nn.Linear(d, d)
        self.W_k = nn.Linear(d, d)
        self.W_v = nn.Linear(d, d)

    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scores = Q @ K.transpose(-2, -1)
        weights = torch.softmax(scores, dim=-1)
        return weights @ V

class TransformerBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = SelfAttention(d)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.ReLU(),
            nn.Linear(d * 4, d)
        )
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        x = x + self.attn(x)      # residual connection 1
        x = self.norm1(x)
        x = x + self.ff(x)        # residual connection 2
        x = self.norm2(x)
        return x

# 테스트
x = torch.rand(3, 4)  # 단어 3개, 4차원
block = TransformerBlock(d=4)
output = block(x)

print("입력:\n", x)
print("\n출력:\n", output)
print("\n입력/출력 shape:", x.shape, output.shape)

block2 = TransformerBlock(d=4)
output2 = block2(output)
print("\n2번째 블록 통과 후:\n", output2)
print("shape:", output2.shape)

