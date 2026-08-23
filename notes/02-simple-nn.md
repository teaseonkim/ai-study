# 02. Simple Neural Network (XOR)

## 오늘 목표
- 간단한 신경망으로 XOR 문제 학습시켜보기
- loss, backward, optimizer의 역할 이해하기

## 배운 것
- 신경망 학습 = "랜덤 시작 → 틀린 정도 측정(loss) → 어느 방향이 덜 틀리는지 계산(backward) → 그 방향으로 이동(optimizer.step) → 반복"
- nn.Linear = 행렬곱+bias를 자동으로 해주는 레이어
- loss.backward() = 모델 안 모든 가중치에 대해 자동으로 미분(기울기) 계산
- optimizer.step() = 계산된 기울기 방향으로 가중치를 실제로 업데이트
- 가중치 초기값이 랜덤이라 같은 코드도 실행마다 결과가 다를 수 있음 (local minimum 문제)
- 재현성 필요하면 torch.manual_seed()로 시드 고정

## 막힌 부분 / 의문점
- 코드가 왜 이 결과를 내는지 인과관계 파악이 아직 어려움 → 위 "배운 것" 흐름으로 정리하며 연결해봄
- 다음에 더 파볼 것: nn.Linear, backward() 내부가 실제로 어떻게 구현되어 있는지
