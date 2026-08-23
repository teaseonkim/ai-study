import torch
import torch.nn.functional as F

torch.manual_seed(42)

# 1. 가짜 데이터: 문장에 단어 3개, 각 단어는 4차원 벡터로 표현되어 있다고 가정
#    (실제로는 이 벡터가 임베딩이라는 걸로 만들어지는데, 지금은 랜덤으로 대체)
x = torch.rand(3, 4)  # (단어 개수=3, 차원=4)
print("입력:\n", x)

# 2. Q, K, V를 만드는 가중치 행렬 (학습 대상)
d = 4  # 차원
W_q = torch.rand(d, d, requires_grad=True)
W_k = torch.rand(d, d, requires_grad=True)
W_v = torch.rand(d, d, requires_grad=True)

# 3. Q, K, V 계산 (행렬곱!)
Q = x @ W_q
K = x @ W_k
V = x @ W_v

# 4. Attention score 계산: Q와 K의 관련성
scores = Q @ K.T   # (3,3) - 단어들 사이 관련성 점수
print("\nAttention score (정규화 전):\n", scores)

# 5. 점수를 0~1 비율로 정규화 (softmax)
weights = F.softmax(scores, dim=-1)
print("\nAttention weight (정규화 후, 각 행 합=1):\n", weights)

# 6. 그 비율로 V를 가중합 -> 최종 출력
output = weights @ V
print("\n최종 Attention 출력:\n", output)

output.sum().backward()
print("\nW_q의 기울기:\n", W_q.grad)
