# 04. Transformer Block

## 오늘 목표
- Self-Attention에 residual connection, LayerNorm, FeedForward를 더해 완전한 Transformer 블록 만들기
- 블록을 여러 개 쌓을 수 있는 이유 이해

## 배운 것
- Transformer Block 구조: Attention → +residual → LayerNorm → FeedForward → +residual → LayerNorm
- Residual connection(x + f(x))은 덧셈이라 입력과 출력의 shape이 반드시 같아야 함 → 이게 여러 블록을 이어붙일 수 있는 핵심 조건
- LayerNorm은 값의 범위를 평균0/분산1 근처로 재조정해서 층이 깊어져도 학습이 안정적이게 해줌
- 블록 하나의 shape 유지 설계 덕분에, 같은 블록을 N번 반복해서 쌓기만 하면 됨 (실제 GPT의 "레이어 수"가 바로 이 반복 횟수)
- 직접 블록 2개 통과시켜 shape이 계속 (3,4)로 유지되는 것 확인함

## 막힌 부분 / 의문점
- 없음, 다음 단계에서 이 블록으로 실제 텍스트 학습시켜볼 것
