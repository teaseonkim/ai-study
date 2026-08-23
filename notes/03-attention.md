# 03. Self-Attention 직접 구현

## 오늘 목표
- Attention이 왜 필요한지 개념 이해
- Q, K, V 구조를 행렬곱으로 직접 구현
- requires_grad와 계산 그래프(computational graph) 이해

## 배운 것
- Attention = 각 단어가 문장 속 모든 단어와 자신의 관련성을 계산해서, 그 비율만큼 정보를 섞어 재구성하는 메커니즘
- Q(Query), K(Key), V(Value) 세 벡터를 만들어서: Q@K.T로 관련성 점수 계산 → softmax로 비율 정규화 → 그 비율로 V를 가중합
- 행렬곱 (m,n)@(n,p) = (m,p) — 가운데 n은 내적 계산에 쓰이고 사라짐. 3개 단어면 3x3 score가 나오는 이유
- softmax 통과하면 각 행의 합이 1이 됨 (비율로 정규화됐다는 증거)
- 계산 그래프 = 값들이 어떤 연산으로 서로 연결됐는지 나타낸 구조 (그래프=차트 아님)
- requires_grad=True가 있어야 이 그래프를 기록하고, 그래야 backward()로 거꾸로 미분 계산 가능
- requires_grad 없이 backward() 호출하면 "does not require grad and does not have a grad_fn" 에러 발생

## 막힌 부분 / 의문점
- 지금은 W_q, W_k, W_v가 랜덤이라 attention이 의미없이 대각선(자기자신)에 쏠림 → 학습을 시켜야 의미있는 관련성이
