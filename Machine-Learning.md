# Machine Learning (ML)

## 1. Overview

Machine Learning(ML)은 **데이터로부터 패턴을 학습하여 예측 또는 의사결정을 수행하는 알고리즘적 방법론**이다.

전통적인 프로그래밍이 사람이 규칙을 명시적으로 작성하는 방식이라면  
ML은 **데이터를 통해 규칙을 자동으로 학습한다는 점**이 핵심 차이이다.

### 기본 수식

$$
f(X) \rightarrow y
$$

- $X$: 입력 데이터 (Feature)
- $y$: 출력 값 (Label)
- $f$: 학습된 함수 (Model)

---

## 2. Learning Paradigms (학습 방법)

ML은 **데이터(Feature)와 정답(Label)의 존재 여부에 따라 구분**된다.

---

### 2.1 Supervised Learning (지도 학습)

입력 데이터 $X$와 정답 $y$가 함께 주어진 상태에서 학습하는 방식이다.  
입력과 출력 사이의 관계를 학습하여 새로운 데이터에 대해 예측한다.

---

#### 2.1.1 Classification (분류)

입력 데이터에 대해 **이산적인 범주(Label)** 를 예측하는 문제이다.

##### 수식

$$
y \in \{c_1, c_2, \dots, c_k\}
$$

- $y$: 모델이 예측해야 하는 출력 값
- $\{c_1, c_2, \dots, c_k\}$: 예측 가능한 클래스 집합
- $k$: 전체 클래스 개수

---

##### 2.1.1.1 Binary Classification (이진 분류)

$$
y \in \{0,1\}
$$

예시
- 스팸 ($1$) / 정상 ($0$)
- 질병 있음 ($1$) / 없음 ($0$)

---

##### 2.1.1.2 Multi-class Classification (다중 분류)

$$
y \in \{cat, dog, bird\}
$$

예시
- 고양이
- 개
- 새

---

#### 2.1.2 Regression (회귀)

입력 데이터에 대해 **연속적인 실수 값(Continuous Value)** 을 예측하는 문제이다.  
출력 값의 크기와 차이가 의미를 가진다.

##### 수식

$$
y \in \mathbb{R}
$$

- $y$: 모델이 예측해야 하는 연속적인 출력 값
- $\mathbb{R}$: 실수 집합 (Real Number Set)

---

##### 특징

- 출력은 연속적인 수치 값
- 오차(Error)를 최소화하는 방향으로 학습
- 값의 차이가 의미를 가짐

---

##### 대표 예시

- 주택 가격 예측
- 주가 예측
- 온도 예측
- 매출 예측

---

##### Classification vs Regression 비교

|   구분   |       Classification       |     Regression      |
|:------:|:--------------------------:|:-------------------:|
| 출력 형태  |     범주형 (Categorical)      |  연속형 (Continuous)   |
|   수식   | $y \in \{c_1, ..., c_k\}$  | $y \in \mathbb{R}$  |
|   예시   |           스팸/정상            |        가격 예측        |

---

#### 2.1.3 Algorithms Used in Supervised Learning

Supervised Learning에서는   
**문제 유형(Classification / Regression)에 따라서 다양한 알고리즘**이 사용된다.

---

##### 2.1.3.1 K-Nearest Neighbors (KNN)
![KNN Illustration](https://mlarchive.com/wp-content/uploads/2022/09/img2-3-1024x585.png)
가장 직관적인 거리 기반 알고리즘이다.  
**주변 데이터와의 거리를 계산하여 예측**을 수행한다.

- Classification과 Regression 모두 가능
- **거리 척도(Euclidean 등)에 의존**
- 비모수(Non-parametric) 모델
- **훈련 데이터를 메모리에 저장해두고 예측 시 직접 참조 (Instance-based Learning)**
---
###### 기본 수식
$$
d(x, x_i) = \sqrt{\sum_{j=1}^{n} (x_j - x_{ij})^2}
$$
* $x$: 예측하려는 데이터
* $x_i$: 훈련 데이터
* $n$: feature(특성) 개수
* $d(x, x_i)$: 두 데이터 사이의 거리

###### 회귀 수식 (KNN Regression)
회귀의 경우에는 **가장 가까운 $k$개의 이웃을 평균으로 예측**합니다
$$
\hat{y} = \frac{1}{k} \sum_{i \in N_k(x)} y_i
$$

* $\hat{y}$: 예측값
* $N_k(x)$: $x$와 가장 가까운 $k$개의 이웃 집합
* $y_i$: 각 이웃의 실제 값

---

##### 2.1.3.2 Linear Models

입력과 출력 사이의 선형 관계를 가정하는 모델이다.

---

###### Linear Regression

- 기본 선형 회귀 모델
- 최소제곱법 기반

###### 모델 수식

$$
\hat{y} = Xw + b
$$

###### 가중치$(Weight)$와 절편$(Bias)$

- $w$: 각 $feature$가 출력에 미치는 영향력 (기울기 역할)
- $b$: 입력이 0일 때의 기본 출력값 (위치 조정 역할)

가중치는 모델의 기울기를 결정하고  
절편은 모델의 위치를 결정한다.

**손실 함수 $(Mean\ Squared\ Error)$**

$$
J(w, b) = \sum_{i=1}^{m} (y_i - (X_i w + b))^2
$$

---

###### Ridge ($L2$ 규제)

- 가중치($w$) 제곱의 합을 규제
- 분산 감소

**손실 함수**

$$
J(w, b) = \sum_{i=1}^{m} (y_i - (X_i w + b))^2 + \lambda \sum_{j=1}^{n} w_j^2
$$

---

###### Lasso ($L1$ 규제)

- 가중치($w$) 절댓값의 합을 규제
- 변수 선택 효과

**손실 함수**

$$
J(w, b) = \sum_{i=1}^{m} (y_i - (X_i w + b))^2 + \lambda \sum_{j=1}^{n} |w_j| 
$$

---

###### 특징

- 해석이 용이
- 계산 비용이 낮음
- 선형 가정 존재


---
##### 2.1.3.3 Logistic Regression

선형 모델 기반의 **이진 분류(Binary Classification)** 알고리즘이다.  
선형 결합 결과를 확률로 변환하여 분류를 수행한다.

---

###### 모델 수식

선형 결합

$$
z = Xw + b
$$

- $X$: 입력 데이터 $vector$ $(feature\ vector)$ 
- $w$: 가중치 $vector$ $(각 feature의\ 영향력)$
- $b$: 절편 $(Bias)$
- $z$: 선형 결합 값 $(Linear\ Combination)$

**입력 데이터를 하나의 점수(Score)로 변환하는 과정**
  $$
  z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b
  $$
각 $feature$의 가중치를 곱한 뒤에 그 값을 모두 더한 뒤에 절편을 더한 값이 선형 결합이다.
선형 결합 값 $z$를 Sigmoid 함수에 통과시켜 0과 1 사이의 확률 값으로 변환한다.

###### 확률 변환 (Sigmoid)

$$
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

- $z$ : 선형 결합 값 $(Xw + b)$
- $\sigma(z)$ : Sigmoid 함수
- $\hat{y}$ : 클래스가 1일 확률

선형 결합 값 $z$를 Sigmoid 함수에 통과시켜  
출력을 0과 1 사이의 확률 값으로 변환한다.

$Sigmoid$ 함수는 S자 형태의 곡선을 가지며,  
입력이 클수록 1에 가까워지고  
입력이 작을수록 0에 가까워진다.

---

###### 결정 기준 (Decision Rule)

$$
\hat{y} = \begin{cases} 1 & \text{if } \sigma(z) \ge 0.5 \\ 0 & \text{otherwise} \end{cases}
$$

예측 확률이 0.5 이상이면 클래스 1,  
그 미만이면 클래스 0으로 분류한다.

---

###### 손실 함수 (Log Loss / Binary Cross Entropy)

$$
J(w,b) = -\sum_{i=1}^{m} \left[ y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i) \right]
$$

- $y_i$ : 실제 값 (0 또는 1)
- $\hat{y}_i$ : 예측 확률
- 로그 기반 확률 손실 함수

확률 예측이 실제 값과 크게 다를수록  
손실 값이 크게 증가한다.  

Logistic Regression에서는  
MSE 대신 확률 모델에 적합한 로그 손실을 사용한다.

---

###### 특징

- 선형 Decision Boundary
- 확률 해석 가능
- Convex Optimization 문제
- Gradient Descent 기반 학습