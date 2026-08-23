import torch

# 1. 텐서 생성 
x = torch.tensor([[1,2],[3,4]])
print(x)

# 2. shape 확인
print(x.shape)

# 3. 연산(행렬곱)
y = torch.tensor([[5,6], [7,8]])
print(x @ y)

# 4. 랜덤 텐서 + GPU 여부 확인
z = torch.rand(3, 3)
print(z)
print(torch.cuda.is_available())

# 5. autograd 맛보기
a = torch.tensor(2.0, requires_grad=True)
c = a ** 3
c.backward()
print(a.grad)
