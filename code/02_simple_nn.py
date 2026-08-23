import torch
import torch.nn as nn

# 1. 데이터 준비
X = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
Y = torch.tensor([[0.],[1.],[1.],[0.]])

# 2. 신경망 정의 (입력 2 -> 은닉층 4 -> 출력 1)
model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
)

# 3. 손실함수 & 옵티마이저
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# 4. 학습 루프
for epoch in range(1000):
    pred = model(X)
    loss = loss_fn(pred, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"epoch {epoch}, loss {loss.item():.4f}")

# 5. 결과 확인
print("\n최종 예측:")
print(model(X))
