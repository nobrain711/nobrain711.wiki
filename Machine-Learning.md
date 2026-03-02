# Machine Learning
ML(Machine Learning)은 **데이터를 기반으로 패턴을 학습하여 예측 또는 의사결정을 수행**하는 알고리즘이다.   
명시적인 규칙을 **사람이 직접 작성하는 대신에 데이터로부터 일반화 된 규칙을 학습하는 것**이 핵심이다.

---

## 1. Learning Paradigms
ML은 **학습 방식에 따라 여러 유형으로 구분**된다.
 
### 1.1 Supervised Learning
**입력 데이터(X)와 정답(Label, y)이 함께 주어진 상태에서 학습하는 방식**이다.   
목표는 **입력과 출력 사이의 관계를 학습하여 새로운 데이터에 대해 예측하는 것**이다.

### Unsupervised Learning
> 클러스터링 진행 후 작성 예정

## 2. Supervised Learning

### 2.1 Classification

**입력 데이터 $\(X\)$에 대해 이산적인 범주(Label)를 예측하는 문제**를 의미한다.    
모델은 **특정 클래스 집합 $\( \{c_1, c_2, ..., c_k\} \)$ 중 하나를 선택하도록 학습**된다.  

수학적으로는 다음과 같이 표현할 수 있다.

$$f(X) → y,  where  y ∈ {c₁, c₂, ..., cₖ}$$

---

#### 분류 문제의 특징

- 출력은 **범주형 값(Categorical Value)** 이다.
- 클래스 개수에 따라 **이진 분류(Binary Classification)와 다중 분류(Multi-class Classification)로 나뉜다.**
- 확률값을 예측한 후에 **특정 기준(threshold)에 따라 최종 클래스를 결정**한다.

***

#### 유형

1. Binary Classification
   - 출력 클래스가 2개
   - 예: 스팸 / 정상 메일
   - 예: 질병 있음 / 없음

2. Multi-class Classification
   - 출력 클래스가 3개 이상
   - 예: 이미지 분류 (고양이, 개, 새 등)
   - 예: 문서 주제 분류

***

#### 평가 지표
Classification 문제는 다음과 같은 지표로 평가된다.
- Accuracy
- Precision / Recall
- F1-score
- ROC-AUC


> (자세한 내용은 Model Evaluation 부분에서 다룬다.)

---

### 2.2 Regression
Regression은 입력 데이터 $\(X\)$에 대해 **연속적인 실수 값(Continuous Value)을 예측하는 문제**를 의미한다.   
모델은 **입력과 출력 사이의 함수 관계를 학습**한다.   

수학적으로는 다음과 같이 표현할 수 있다.

$$f(X) → y,  where  y ∈ ℝ$$

---

#### 회귀 문제의 특징

- 출력은 **연속적인 실수 값**
- 값의 크기와 차이가 의미를 가짐
- 오차(Error)의 크기를 최소화하는 방향으로 학습

---

#### 유형
- Simple Regression
- Multiple Regression
- Polynomial Regression
- Non-linear Regression
- Regularized Regression

#### Regularization (Overfitting Control)

Regularization은 모델의 복잡도를 제어하여 과적합(Overfitting)을 방지하기 위한 기법이다.  
기존 손실 함수(Loss Function)에 규제항(Regularization Term)을 추가하여
가중치의 크기를 제한한다.

기본 손실 함수:

J(w) = Σ (yᵢ - ŷᵢ)²

Regularized 손실 함수:

J(w) = Σ (yᵢ - ŷᵢ)² + λΩ(w)

- λ (lambda): 규제 강도를 조절하는 하이퍼파라미터
- λ가 클수록 모델은 단순해진다.

##### Ridge Regression (L2 Regularization)

Ω(w) = Σ wⱼ²

- 가중치를 작게 만든다.
- 모든 변수를 유지하는 경향이 있다.
- 분산(Variance)을 줄이는 효과가 있다.

##### Lasso Regression (L1 Regularization)

Ω(w) = Σ |wⱼ|

- 일부 가중치를 0으로 만든다.
- 변수 선택(Feature Selection) 효과가 있다.

---

#### Weighted Learning (Handling Imbalanced Data)

데이터가 불균형한 경우,
소수 클래스에 더 큰 가중치를 부여하여 학습할 수 있다.

기본 손실:

J = Σ L(yᵢ, ŷᵢ)

가중치 적용:

J = Σ wᵢ L(yᵢ, ŷᵢ)

- wᵢ는 클래스 가중치
- 소수 클래스의 손실을 더 크게 반영
- Recall 개선에 도움
- Fraud Detection, 의료 진단 등에서 중요

---

#### Regularization vs Class Weight

| 구분 | 목적 |
|------|------|
| L1 / L2 Regularization | 과적합 방지 |
| Class Weight | 불균형 데이터 보정 |

Machine Learning은 결국 손실 함수를 최소화하는 최적화 문제로 이해할 수 있다.
