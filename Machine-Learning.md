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