
# 모델명 (Model Name)

## 1. Overview (개요)

- 모델명: LeNet
- 제안 연도: 1998
- 모델 유형: CNN
- 주요 활용 분야: 이미지 분류
- 핵심 특징: 합성곱 신경망의 초기 형태


## 2. Background (등장 배경)

### 해결하고자 하는 문제

- 이미지를 1차원으로 펼치는 기존의 Fully Connected Network를 이용하면 공간적 구조를 활용하기 어렵다.
    - 인접한 픽셀끼리의 상관관계를 무시하기 때문
- 모든 뉴런이 연결되므로 파라미터수가 많아진다.

## 3. Key Concepts (핵심 개념)

### 3.1 Local Receptive Field

![local receptive field](img/local-receptive-field.png)
hidden unit의 receptive field(수용영역)를 local로 제한하여 local feature을 추출한다.<br>
하나의 layer는 이전 layer에서 제한된 구역 내의 집합을 입력으로 받는다. <br>
이를 이용하면 conner, edge, end-point와 같은 특징 추출에 용이하다.<br>
추출된 layer는 같은 방식으로 다음 layer의 구성에 사용된다.

### 3.2 Weight Sharing
kernel은 동일한 가중치를 공유한다.<br>
kernel의 개수에 따라 feature map의 수와 학습 파라미터의 수가 증가하게 된다. <br>
결국 계산량이 감소하게 되고 파라미터수가 감소하기에 과적합을 방지할 수 있다.<br>
또한 input이 바뀌면 그에 따라 feature map도 변화하기 때문에 입력의 왜곡과 변환에 안정적이다.

### 3.3 sub-sampling
현대의 pooling과 유사한 의미이다.<br>
특징이 감지되면 그것의 정확한 위치보다는 상대적인 위치가 중요해진다. <br>
특징들의 정확한 위치는 패턴 식별에 불필요하고 다른 입력에서는 다른 위치에 있을 수 있기에 잠재적으로는 해롭다.<br>
따라서 이런 위치 정밀도를 줄이기 위해서 feature map의 해상도를 감소시킨다.<br>
위치정보를 소실시키면서 생기는 손실은 더 많은 filter를 사용하면서 보완한다.

## 4. Mathematical Formulation (수학적 원리)

### 4.1 Convolution
feature map($X$), kernel($K$), 편향($b$)일 때 출력 feature map $Y$의 $(i,~j)$값은 다음과 같이 계산한다.

$$
Y(i,~j) = \sum_{m=0}^{K_h-1}\sum_{n=0}^{K_w-1}X(i\cdot S_h+m,~j\cdot S_w+n)\cdot K(m,~n)+b
$$

- $K_h, ~K_w$: 커널의 높이와 너비
- $S_h, ~S_w$: 스트라이드의 크기

### 4.2 출력 크기 계산
$$
O=\left\lfloor\frac{N+2P-K}{S}\right\rfloor+1
$$
- $N$: 입력 크기
- $P$: Padding
- $K$: 커널 크기
- $S$: 스트라이드

### 4.3 파라미터 수 계산
$$
Params = (K_h\times K_w\times C_{in}+1)\times C_{out}
$$
- $K_h, ~K_w$: 커널의 높이와 너비
- $C_{in}, ~C_{out}$: 입력채널, 출력채널 수

## 5. Architecture (모델 구조)

### 5.1 전체 구조

![Model Architecture](img/model-architecture.png)

### 5.2 세부 구조

#### Input
- $(32,~32,~1)$이미지

#### C1
- $5\times5$ 크기의 커널 $6$개, stride=1인 convolutional layer<br>
- 입력: $(32,~32,~1)$<br>
- 출력: $(28,~28,~6)$<br>
- 학습 파라미터 수: $(5 \times 5 \times 1 + 1) \times 6 = 156$개

#### S2
- $2\times2$ 크기의 커널 $6$개, stride=2인 subsampling layer <br>
- 입력: $(28,~28,~6)$<br> 
- 출력: $(14,~14,~6)$<br>
- 학습 파라미터 수: $2 \times 6 = 12$개<br><br>

왜 파라미터수가 12개인가?

![subsampling layer](img/subsampling-layer.png)

각 subsampling layer에서 $2 \times 2$영역의 값을 모두 더하고 학습 가능한 가중치, 편향과 계산한 뒤 활성화 함수를 적용하여 출력하기 때문이다.<br>
-> 현대의 Pooling layer과는 약간 다름<br>
따라서 각 layer마다 $w$, $b$가 학습 파라미터이기에 2개의 파라미터가 존재하고, 커널이 $6$개이므로 $12$개의 파라미터가 있게 된다.

#### C3
- $5\times5$ 크기의 커널 16개, stride=1인 convolutional layer<br>
- 입력: $(14,~14,~6)$<br>
- 출력: $(10,~10,~16)$<br>
- 학습 파라미터 수: $1,516$개

왜 파라미터수가 $1,516$개인가?<br>
원래라면 $(5\times5\times6+1)\times16=2,416$개여야 한다. <br>
그러나 LeNet-5에서는 부분연결을 사용하기 때문에 파라미터 수가 줄어든다.<br>

![S2 C3 부분연결](img/s2-c3-connection.png)

부분연결을 한 이유로는 <br>
1. 모든 feature을 연결하는것이 아니기 때문에 연결 수가 줄어든다.<br>
    -> 파라미터 수가 줄어들어 연산량이 줄어든다.
2. 각 feature map이 서로 다른 입력을 갖게 된다.<br> 
    -> 다양한 입력 조합으로부터 다양한 특징을 학습할 수 있다.

feature map 0~5는 3개씩 연결 -> 커널 수: $3\times6 =18$개<br>
feature map 6~14는 4개씩 연결 -> 커널 수: $4\times9 =36$개<br>
feature map 15는 6개 연결 -> 커널 수: $6$개<br>
=> 총 커널 수: $60$개<br>
=> 학습 파라미터 수: $5\times5\times60+16=1,516$개

#### S4
- $2\times2$ 크기의 커널 16개, stride=2인 subsampling layer<br>
- 입력: $(10,~10,~16)$<br>
- 출력: $(5,~5,~16)$<br>
- 학습 파라미터 수: $2\times16=32$개

#### C5
- $5\times5$ 크기의 커널 120개, stride=1인 convolutional layer<br>
- 입력: $(5,~5,~16)$<br>
- 출력: $(120,)$<br>
- 학습 파라미터 수: $(5\times5\times16+1)\times120=48,120$개

#### F6
- fully-connected layer<br>
- 입력: $(120,)$<br>
- 출력: $(84,)$ -> ASCII set을 해석하기 적합하게 출력되길 원했고, 각 문자가 $7\times12$크기의 bitmap이기 때문<br>
    ![ASCII set](img/ASCII-set.png)
- 학습 파라미터 수: $(120+1)\times84=10,164$개

#### F7
- output layer
- 입력: $(84,)$
- 출력: $(10,)$ -> mnist데이터셋을 사용하기 때문
- 활성화함수: RBF(Euclidean Radial Basis Function unit)
    - 입력 벡터와 정답 벡터 사이의 유클리드 거리 제곱 
    - F6의 출력을 입력으로, ASCII set에 대응하는 $7\times12$ 비트맵으로 표현한 벡터를 정답으로 사용하여 계산

### 5.3 모델 구조 정리
| Layer | Input Shape | Output Shape | Params |
|---|---|---|---:|
| C1 | (32, 32, 1) | (28, 28, 6) | 156 |
| S2 | (28, 28, 6) | (14, 14, 6) | 12 |
| C3 | (14, 14, 6) | (10, 10, 16) | 1,516 |
| S4 | (10, 10, 16) | (5, 5, 16) | 32 |
| C5 | (5, 5, 16) | (1, 1, 120) | 48,120 |
| Flatten | (1, 1, 120) | (120,) | 0 |
| F6 | (120,) | (84,) | 10,164 |
| F7 | (84,) | (10,) | 0 |
|  |  | Total | 60,000 |

## 6. Implementation (구현)

### 6.1 개발 환경

- Language: Python
- Framework: TensorFlow / Keras
- Dataset: mnist

### 6.2 주요 함수

| 함수명 | 역할 |
|---|---|
| `function()` | 함수 설명 |

### 6.3 핵심 코드

```python
# 모델의 핵심 구조 구현
```

### 6.4 구현 시 주의사항

- 
- 

## 7. Experiments (실험)


## 8. Advantages & Limitations (장점 및 한계)

### Advantages

- 
- 

### Limitations

- 
- 

## 9. Takeaways (학습 정리)

### 새롭게 알게 된 개념

- 

### 구현 과정에서 발생한 문제 및 해결 방법

- 

### 추가로 공부할 내용

- 

## 10. References (참고 자료)

- 교재:
- 공식 문서:
- 기타 참고 자료: https://deep-learning-study.tistory.com/368
