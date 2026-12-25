**Volume 12. Self Supervised and Semi Supervised Learning**

# 02. Contrastive Learning

## 02.00 Contrastive Framework

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

대조 학습(Contrastive Learning)은 자기 지도 학습(Self-Supervised Learning)의 핵심 프레임워크(Framework)로, 데이터 샘플(Data Sample) 간의 관계를 비교하여 신경망(Neural Network)이 의미 있는 표현(Representation)을 획득할 수 있도록 한다. 수동으로 주석이 지정된 레이블(Label)에 의존하는 대신, 데이터에 내재된 유사성(Similarity)과 차이점(Difference)으로부터 학습 신호(Learning Signal)를 구성한다. 주요 목적은 관련된 관측값(Observation)은 서로 가까워지고 관련성이 낮은 관측값은 구별될 수 있도록 표현 공간(Representation Space)을 구성하는 것이다.

대조 학습(Contrastive Learning)의 핵심 원리는 개별적인 예측(Isolated Prediction)이 아닌 관계적 이해(Relational Understanding)를 통해 유용한 표현(Representation)이 형성된다는 것이다. 신경망(Neural Network)은 개별 샘플(Sample)을 정의하는 특성뿐만 아니라 이러한 특성이 다른 샘플과 어떠한 관계를 형성하는지도 학습한다. 이러한 접근 방식은 대규모 레이블 데이터셋(Labeled Dataset) 없이도 다양한 하위 작업(Downstream Task)을 지원할 수 있는 의미 정보(Semantic Information), 구조적 패턴(Structural Pattern), 불변 특징(Invariant Feature)의 추출을 촉진한다.

일반적인 대조 학습 프레임워크(Contrastive Learning Framework)는 데이터 증강(Data Augmentation), 샘플 쌍 구성(Sample Pairing), 인코더 네트워크(Encoder Network), 투영 헤드(Projection Head), 유사도 함수(Similarity Function), 대조 목적 함수(Contrastive Objective)로 구성된다. 이러한 구성 요소(Component)는 원시 관측값(Raw Observation)을 구조화된 임베딩 벡터(Embedding Vector)로 변환하기 위해 함께 작동한다. 학습 과정에서 최적화(Optimization)는 학습 쌍(Training Pair)의 구성을 통해 정의된 관계가 표현 공간(Representation Space)에 반영되도록 인코더 매개변수(Encoder Parameter)를 수정한다.

데이터 증강(Data Augmentation)은 동일한 원본 관측값(Underlying Observation)으로부터 다양한 관점(View)을 생성하는 데 중요한 역할을 한다. 컴퓨터 비전(Computer Vision)에서는 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 색상 왜곡(Color Distortion), 가우시안 흐림(Gaussian Blurring)과 같은 변환(Transformation)을 통해 핵심적인 의미 정보(Semantic Information)를 유지하면서 서로 다른 외형을 생성할 수 있다. 모델(Model)은 이러한 변환된 관측값의 연관성을 학습함으로써 목표 표현에 중요하지 않다고 판단되는 특정 변화에 대한 불변성(Invariance)을 확보한다.

양성 쌍(Positive Pair)은 유사한 임베딩(Embedding)을 가져야 하는 관측값을 나타내며, 음성 쌍(Negative Pair)은 서로 구별되어야 하는 관측값을 나타낸다. 양성 관계(Positive Relationship)는 동일한 이미지의 증강된 버전, 시간적으로 인접한 관측값(Temporal Observation), 의미적으로 동등한 문장(Semantically Equivalent Sentence)으로부터 생성될 수 있다. 음성 관계(Negative Relationship)는 일반적으로 서로 다른 샘플로 구성되지만, 서로 다른 관측값도 의미 있는 공통 특성을 가질 수 있으므로 신중한 선택이 필요하다.

인코더 네트워크(Encoder Network)는 일련의 학습 가능한 연산(Learnable Operation)을 통해 입력 관측값(Input Observation)을 고차원 특징 표현(High-Dimensional Feature Representation)으로 변환한다. 입력 양식(Input Modality)의 특성에 따라 합성곱 신경망(Convolutional Neural Network), 트랜스포머(Transformer) 및 기타 아키텍처(Architecture)가 인코더(Encoder)로 사용될 수 있다. 인코더는 원시 데이터(Raw Data)에서 재사용 가능한 정보를 추출하며, 대조 사전 학습(Contrastive Pretraining) 이후 하위 응용 분야(Downstream Application)로 전이되는 핵심 구성 요소가 된다.

투영 헤드(Projection Head)는 인코더 출력(Encoder Output)과 대조 목적 함수(Contrastive Objective) 사이에 자주 도입된다. 이 구성 요소는 일반적으로 소규모 다층 퍼셉트론(Multilayer Perceptron)으로 구성되며, 인코더 특징(Encoder Feature)을 대조 비교(Contrastive Comparison)에 최적화된 별도의 임베딩 공간(Embedding Space)으로 매핑(Mapping)한다. 표현 추출(Representation Extraction)과 대조 최적화(Contrastive Optimization)를 분리하면 특정 학습 목적 함수의 요구 사항으로 인해 억제될 수 있는 정보를 인코더 특징 내부에 보존하는 데 도움이 된다.

유사도 함수(Similarity Function)는 임베딩 벡터(Embedding Vector) 간의 관계를 정량화하며 대조 최적화(Contrastive Optimization)의 수치적 기반(Numerical Foundation)을 제공한다. 코사인 유사도(Cosine Similarity)와 정규화된 내적(Normalized Dot Product)은 표현 공간(Representation Space) 내부의 방향적 관계(Directional Relationship)를 강조하기 때문에 널리 사용된다. 특징 정규화(Feature Normalization)는 벡터 크기(Vector Magnitude)의 영향을 감소시켜 학습 과정이 상대적인 임베딩 방향(Embedding Orientation)과 관측값 간의 의미 있는 차이에 집중할 수 있도록 한다.

대조 목적 함수(Contrastive Objective)는 양성 쌍(Positive Pair) 간의 일치도(Agreement)를 증가시키는 동시에 음성 샘플(Negative Sample)과의 일치도를 감소시키는 최적화 메커니즘(Optimization Mechanism)을 제공한다. 정보 잡음 대조 추정(Information Noise Contrastive Estimation, InfoNCE)은 이러한 관계를 후보 임베딩(Candidate Embedding)에 대한 분류 문제(Classification Problem)로 구성하는 대표적인 목적 함수이다. 온도 매개변수(Temperature Parameter)는 유사도 점수(Similarity Score)의 차이에 대한 확률 분포(Probability Distribution)의 민감도(Sensitivity)를 제어한다.

기하학적 관점(Geometric Perspective)에서 대조 학습(Contrastive Learning)은 표현 공간(Representation Space) 내부의 정렬성(Alignment)과 균일성(Uniformity) 사이의 균형을 유지한다. 정렬성은 관련된 관측값이 서로 인접한 위치에 존재하도록 유도하며, 균일성은 정규화된 임베딩(Normalized Embedding)이 충분히 분산된 형태로 배치되도록 촉진한다. 이러한 균형을 유지하면 표현의 과도한 집중을 방지하고 개별 학습 샘플을 넘어 일반화(Generalization)할 수 있는 판별적 특징(Discriminative Feature)의 형성을 지원한다.

SimCLR은 비교적 단순한 대조 학습 아키텍처(Contrastive Learning Architecture)가 강력한 데이터 증강(Strong Data Augmentation), 공유 인코더(Shared Encoder), 비선형 투영 헤드(Nonlinear Projection Head), 배치 내부 음성 샘플(In-Batch Negative Sample)을 통해 효과적인 시각 표현(Visual Representation)을 생성할 수 있음을 보여준다. 성능은 데이터 증강 전략(Augmentation Strategy), 배치 크기(Batch Size), 학습 기간(Training Duration), 모델 용량(Model Capacity) 간의 상호작용에 따라 달라진다. 이러한 프레임워크는 자기 지도 표현 학습(Self-Supervised Representation Learning)에서 체계적인 학습 설계(Training Design)의 중요성을 보여준다.

모멘텀 대조 학습(Momentum Contrast, MoCo)은 매우 큰 학습 배치(Training Batch)를 요구하지 않으면서도 대규모 음성 임베딩(Negative Embedding) 집합을 유지하기 위해 모멘텀 인코더(Momentum Encoder)와 동적 큐(Dynamic Queue)를 도입한다. 모멘텀 인코더는 기본 인코더(Primary Encoder)의 매개변수를 사용하여 점진적으로 갱신되며, 저장된 표현(Stored Representation)의 일관성(Consistency)을 향상시킨다. 이러한 아키텍처는 기존 대조 학습(Conventional Contrastive Learning)과 관련된 주요 연산 및 메모리 제약(Computational and Memory Constraint)을 해결한다.

자체 잠재 표현 부트스트래핑(Bootstrap Your Own Latent, BYOL)은 명시적인 음성 쌍(Explicit Negative Pair)을 제거함으로써 더욱 광범위한 공동 임베딩 학습 패러다임(Joint-Embedding Learning Paradigm)을 확장한다. 온라인 네트워크(Online Network), 목표 네트워크(Target Network), 예측 헤드(Prediction Head), 모멘텀 기반 목표 갱신(Momentum-Based Target Update)을 활용하여 서로 다른 관점 간의 일치도를 향상시킨다. 관련 음성 샘플 없는 학습 방법(Negative-Free Method)은 아키텍처 비대칭성(Architectural Asymmetry), 기울기 중단 연산(Stop-Gradient Operation), 통계적 정규화(Statistical Regularization)를 활용하여 정보량이 풍부한 표현을 형성하고 표현 붕괴(Representation Collapse)를 완화한다.

대조 학습 프레임워크(Contrastive Learning Framework)는 자연어 처리(Natural Language Processing)와 다중 양식 학습(Multimodal Learning)으로도 자연스럽게 확장된다. 문장 수준 대조 학습(Sentence-Level Contrastive Learning)은 의미적 관계(Semantic Relationship)에 따라 텍스트 임베딩(Text Embedding)을 구성하여 검색(Retrieval)과 유사도 추정(Similarity Estimation)을 지원한다. CLIP과 같은 다중 양식 접근 방식(Multimodal Approach)은 대응하는 이미지와 텍스트 설명을 공유 임베딩 공간(Shared Embedding Space) 내부에 정렬함으로써 교차 양식 검색(Cross-Modal Retrieval), 의미적 매칭(Semantic Matching), 자연어 설명을 활용한 제로샷 분류(Zero-Shot Classification)를 가능하게 한다.

대조 학습(Contrastive Learning)의 효과는 궁극적으로 데이터 품질(Data Quality), 쌍 구성(Pair Construction), 증강 정책(Augmentation Policy), 아키텍처 선택(Architectural Choice), 최적화 안정성(Optimization Stability)에 따라 결정된다. 표현 품질(Representation Quality)은 선형 탐색(Linear Probing), 미세 조정(Fine-Tuning), 검색 성능(Retrieval Performance), 다양한 하위 작업(Downstream Task)에 대한 일반화(Generalization)를 통해 평가되어야 한다. 레이블이 없는 데이터(Unlabeled Data) 내부의 관계를 구조화된 학습 신호(Structured Learning Signal)로 변환함으로써 대조 학습 프레임워크는 확장 가능한 자기 지도 학습(Scalable Self-Supervised Learning)과 전이 가능한 인공지능 시스템(Transferable Artificial Intelligence System)을 구축하기 위한 중요한 기반을 제공한다.

## 02.01 Positive and Negative Pairs

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

양성 쌍(Positive Pair)과 음성 쌍(Negative Pair)은 대조 학습(Contrastive Learning)의 기본적인 학습 신호(Learning Signal)를 구성하며, 대규모 수동 주석(Manual Annotation) 없이도 신경망(Neural Network)이 의미 있는 관계를 발견할 수 있도록 한다. 양성 쌍은 유사한 표현(Representation)을 가져야 하는 관측값(Observation)을 나타내는 반면, 음성 쌍은 서로 구별되어야 하는 관측값을 나타낸다. 이러한 관계는 모델(Model)이 임베딩 공간(Embedding Space) 내부에서 정보를 구성하는 방식을 결정한다.

양성 쌍(Positive Pair)과 음성 쌍(Negative Pair)의 구성은 일반적으로 비교를 위한 기준 관측값(Reference Observation)으로 사용되는 앵커 샘플(Anchor Sample)에서 시작된다. 양성 샘플(Positive Sample)은 앵커와의 예상 관계에 따라 선택되거나 생성되며, 음성 샘플(Negative Sample)은 학습 목적 함수(Training Objective)에 따라 관련성이 낮다고 판단되는 관측값으로부터 획득된다. 인코더(Encoder)는 이러한 샘플을 유사도 함수(Similarity Function)를 통해 비교할 수 있는 임베딩 벡터(Embedding Vector)로 변환한다.

양성 쌍(Positive Pair)은 동일한 원본 샘플(Original Sample)에 독립적인 데이터 증강 연산(Data Augmentation Operation)을 적용하여 생성되는 경우가 많다. 컴퓨터 비전(Computer Vision)에서는 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 색상 왜곡(Color Distortion), 가우시안 흐림(Gaussian Blurring)을 통해 이미지의 다양한 관점(Alternative View)을 생성한다. 이러한 변환(Transformation)은 시각적 외형을 변경하지만 핵심적인 의미 정보(Semantic Information)를 보존하도록 설계되며, 모델이 서로 다른 관측값에 대해 일관된 표현(Consistent Representation)을 학습할 수 있도록 한다.

양성 쌍 구성(Positive Pair Construction)의 효과는 하위 작업(Downstream Task)과 관련된 정보를 보존하는 변환(Transformation)을 선택하는 데 달려 있다. 지나치게 약한 데이터 증강(Weak Data Augmentation)은 모델이 피상적인 특성(Superficial Characteristic)을 암기하도록 유도할 수 있으며, 지나치게 강한 데이터 증강(Strong Data Augmentation)은 중요한 의미적 특징(Semantic Feature)을 손상시킬 수 있다. 적절한 증강 전략(Augmentation Strategy)은 샘플 간의 정확한 구별에 필요한 충분한 정보를 유지하면서 유용한 불변성(Invariance)을 형성한다.

음성 쌍(Negative Pair)은 일반적으로 학습 데이터셋(Training Dataset)에서 서로 다른 관측값을 선택하여 구성된다. 주요 기능은 인코더(Encoder)가 모든 입력(Input)을 동일한 표현(Identical Representation)으로 매핑(Mapping)하는 것을 방지하는 것이다. 선택된 음성 샘플(Negative Sample)과 앵커(Anchor) 사이의 유사도를 감소시킴으로써 대조 학습(Contrastive Learning)은 판별적 특징 추출(Discriminative Feature Extraction)을 촉진하고, 임베딩이 의미 있는 차이를 구별하는 능력을 상실하는 표현 붕괴(Representation Collapse)를 방지하는 데 기여한다.

배치 내부 음성 샘플링(In-Batch Negative Sampling)은 학습 배치(Training Batch) 내부의 다른 관측값을 음성 예제(Negative Example)로 사용하는 널리 채택된 전략이다. 이러한 접근 방식은 별도의 음성 샘플링 파이프라인(Negative Sampling Pipeline)을 구성할 필요성을 제거하고 유사도 점수(Similarity Score)의 효율적인 병렬 연산(Parallel Computation)을 가능하게 한다. 배치 크기(Batch Size)를 증가시키면 일반적으로 더 많은 음성 샘플을 확보할 수 있지만, 학습 과정에서 연산 요구량(Computational Requirement)과 메모리 사용량(Memory Consumption)도 증가한다.

메모리 뱅크(Memory Bank)와 동적 큐(Dynamic Queue)는 여러 학습 반복(Training Iteration)에 걸쳐 음성 샘플(Negative Sample)을 유지하기 위한 대안적인 메커니즘(Mechanism)을 제공한다. 비교 대상을 현재 배치(Current Batch)로 제한하는 대신, 이러한 메커니즘은 이전에 계산된 임베딩(Embedding)을 이후에 사용할 수 있도록 저장한다. 모멘텀 기반 인코더 갱신(Momentum-Based Encoder Update)은 저장된 표현의 일관성(Consistency)을 향상시키고, 과거 임베딩(Historical Embedding)과 현재 임베딩(Current Embedding) 사이의 불일치를 감소시키면서 더욱 큰 음성 샘플 집합을 지원한다.

음성 샘플(Negative Sample)의 난이도(Difficulty)는 대조 최적화(Contrastive Optimization)의 효과에 상당한 영향을 미친다. 쉬운 음성 샘플(Easy Negative)은 이미 앵커(Anchor)와 낮은 유사도를 나타내는 관측값인 반면, 어려운 음성 샘플(Hard Negative)은 서로 다른 개체(Entity)나 개념(Concept)을 나타내면서도 유사한 특성을 가진다. 어려운 음성 샘플 마이닝(Hard Negative Mining)은 쉽게 발견되지 않을 수 있는 미세한 차이를 인식하도록 유도함으로써 인코더의 판별 능력(Discriminative Capability)을 강화할 수 있다.

거짓 음성 샘플(False Negative)은 기존 대조 학습(Conventional Contrastive Learning)의 중요한 한계를 나타낸다. 음성 샘플로 선택된 두 관측값이 실제로는 동일한 의미적 범주(Semantic Category)에 속하거나 관련된 특성을 공유할 수 있다. 이러한 관측값을 관련성이 없는 것으로 처리하면 상충하는 학습 신호(Conflicting Learning Signal)가 발생하고 의미 있는 표현이 불필요하게 분리될 수 있다. 편향 제거 목적 함수(Debiased Objective), 의미적 필터링(Semantic Filtering), 유사도 인식 샘플링(Similarity-Aware Sampling)은 이러한 문제를 완화하는 데 도움이 된다.

거짓 양성 샘플(False Positive)은 양성 쌍(Positive Pair)으로 지정된 관측값이 의도된 의미적 관계(Semantic Relationship)를 보존하지 못할 때 발생한다. 이러한 상황은 부적절한 데이터 증강(Inappropriate Augmentation), 부정확한 메타데이터(Metadata), 시간적 불연속성(Temporal Discontinuity), 서로 다른 양식(Modality) 간의 잘못된 대응 관계(Correspondence)로 인해 발생할 수 있다. 과도한 거짓 양성 샘플은 인코더가 바람직하지 않은 불변성(Undesirable Invariance)을 학습하도록 하여 중요한 차이에 대한 민감도(Sensitivity)를 감소시키고 하위 작업의 예측 성능(Prediction Performance)을 저하시킬 수 있다.

양성 쌍 구성(Positive Pair Construction)은 기존 데이터 증강(Data Augmentation)을 넘어 다양한 관계를 활용할 수도 있다. 자연어 처리(Natural Language Processing)에서는 바꿔 쓴 문장(Paraphrase)과 의미적으로 동등한 문장(Semantically Equivalent Sentence)이 의미 있는 양성 예제(Positive Example)를 제공한다. 시계열 학습(Time-Series Learning)에서는 기저 상태(Underlying State)가 일관되게 유지될 경우 시간적으로 인접한 관측값이 양성 쌍을 형성할 수 있다. 다중 양식 학습(Multimodal Learning)에서는 서로 대응하는 이미지와 텍스트 설명을 통해 다양한 입력 양식(Input Modality) 간의 양성 관계(Positive Relationship)를 설정할 수 있다.

양성 쌍(Positive Pair)과 음성 쌍(Negative Pair) 사이의 관계는 대조 손실 함수(Contrastive Loss Function)를 통해 수학적으로 표현된다. 이러한 목적 함수(Objective Function)는 양성 임베딩(Positive Embedding)의 상대적 유사도(Relative Similarity)를 증가시키는 동시에 음성 임베딩(Negative Embedding)의 상대적 유사도를 감소시킨다. 정보 잡음 대조 추정(Information Noise Contrastive Estimation, InfoNCE)은 후보 샘플(Candidate Sample) 집합에 대해 양성 관계를 평가하는 대표적인 사례이며, 온도 매개변수(Temperature Parameter)를 사용하여 유사도 차이가 최적화(Optimization)에 미치는 영향을 조절한다.

양성 샘플(Positive Sample)과 음성 샘플(Negative Sample)의 분포(Distribution)는 학습된 표현 공간(Representation Space)의 기하학적 구조(Geometric Structure)에 직접적인 영향을 미친다. 양성 쌍은 관련된 관측값 사이의 국소적 정렬(Local Alignment)을 촉진하며, 음성 쌍은 표현의 분리(Separation)와 더욱 광범위한 임베딩 분포(Embedding Distribution)를 유도한다. 적절한 균형(Balance)은 의미 있는 의미적 이웃 구조(Semantic Neighborhood)의 형성을 지원하고 특징 판별력(Feature Discrimination)을 향상시키며, 분류(Classification), 검색(Retrieval), 전이 학습(Transfer Learning)을 위한 표현의 활용도를 높인다.

현대적인 공동 임베딩 프레임워크(Joint-Embedding Framework)는 효과적인 자기 지도 학습(Self-Supervised Learning)을 위해 명시적인 음성 샘플(Explicit Negative Sample)이 반드시 필요한 것은 아니라는 점을 보여준다. 자체 잠재 표현 부트스트래핑(Bootstrap Your Own Latent, BYOL)과 같은 음성 샘플 없는 접근 방식(Negative-Free Approach)은 아키텍처 비대칭성(Architectural Asymmetry), 예측 메커니즘(Prediction Mechanism), 모멘텀 기반 목표 네트워크(Momentum-Based Target Network)를 활용하여 양성 관계로부터 학습한다. 다른 방법들은 분산 제약(Variance Constraint)과 공분산 제약(Covariance Constraint)을 도입하여 정보량이 풍부한 표현을 유지하면서 표현 붕괴(Representation Collapse)의 위험을 감소시킨다.

효과적인 쌍 구성(Pair Construction)을 위해서는 증강 강도(Augmentation Strength), 샘플링 다양성(Sampling Diversity), 음성 샘플 난이도(Negative Difficulty), 의미적 일관성(Semantic Consistency), 연산 효율성(Computational Efficiency)에 대한 체계적인 평가가 필요하다. 표현 품질(Representation Quality)은 하위 작업 분류(Downstream Classification), 최근접 이웃 검색(Nearest-Neighbor Retrieval), 선형 탐색(Linear Probing), 미세 조정 성능(Fine-Tuning Performance)을 통해 평가되어야 한다. 궁극적으로 양성 관계와 음성 관계의 신중한 설계는 레이블이 없는 관측값(Unlabeled Observation)을 유용한 지도 신호(Informative Supervision)로 변환하며, 강건하고(Robust), 확장 가능하며(Scalable), 전이 가능한(Transferable) 대조 학습 시스템(Contrastive Learning System)을 구축하기 위한 기반을 제공한다.

## 02.02 InfoNCE Loss [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

정보 잡음 대조 추정(Information Noise Contrastive Estimation, InfoNCE)은 대조 학습(Contrastive Learning)에서 널리 사용되는 손실 함수(Loss Function)로, 신경망(Neural Network)이 양성 샘플(Positive Sample)과 음성 후보(Negative Candidate)를 구별함으로써 정보량이 풍부한 표현(Informative Representation)을 획득할 수 있도록 한다. 사전에 정의된 클래스 레이블(Class Label)을 예측하는 대신, InfoNCE는 표현 학습(Representation Learning)을 상대적 판별 문제(Relative Discrimination Problem)로 구성하여 모델이 레이블 없는 데이터(Unlabeled Data) 내부의 의미 있는 관계를 식별하도록 유도한다.

InfoNCE의 기본 구조(Fundamental Structure)는 앵커 표현(Anchor Representation), 대응하는 양성 표현(Positive Representation), 음성 표현(Negative Representation) 집합으로 구성된다. 앵커(Anchor)는 비교를 위한 기준점(Reference Point)으로 사용되며, 양성 샘플(Positive Sample)은 앵커와 관련 정보를 공유할 것으로 예상되는 관측값(Observation)을 나타낸다. 음성 샘플(Negative Sample)은 최적화(Optimization) 과정에서 양성 관계(Positive Relationship)의 강도를 평가하기 위한 대안적인 후보(Alternative Candidate)를 제공한다.

InfoNCE의 수학적 공식(Mathematical Formulation)은 L = -log(exp(s(q,k+)/τ) / Σᵢ exp(s(q,kᵢ)/τ))로 표현할 수 있다. 여기서 q는 앵커 임베딩(Anchor Embedding), k+는 양성 임베딩(Positive Embedding), kᵢ는 양성 샘플을 포함하는 각각의 후보 임베딩(Candidate Embedding)을 나타낸다. 함수 s는 유사도 측정 함수(Similarity Measure)를 의미하며, τ는 확률 정규화(Probability Normalization) 이전에 유사도 점수(Similarity Score)의 스케일링(Scaling)을 제어하는 양의 온도 매개변수(Temperature Parameter)를 나타낸다.

InfoNCE 목적 함수(Objective Function)의 분모(Denominator)는 모든 후보 임베딩(Candidate Embedding)에 대한 지수화된 유사도 점수(Exponentiated Similarity Score)를 합산한다. 이러한 정규화(Normalization)는 점수를 지도 분류(Supervised Classification)에서 사용되는 소프트맥스 연산(Softmax Operation)과 유사한 확률 분포(Probability Distribution)로 변환한다. 분자(Numerator)는 양성 샘플의 기여도를 나타내며, 음의 로그(Negative Logarithm)를 최소화함으로써 모델이 올바른 양성 관계에 더욱 높은 상대적 확률(Relative Probability)을 할당하도록 유도한다.

사전에 정의된 의미적 범주(Semantic Category)를 구별하는 기존 분류 목적 함수(Conventional Classification Objective)와 달리, InfoNCE는 관측값 간의 관계로부터 분류 목표(Classification Target)를 동적으로 구성한다. 각각의 앵커(Anchor)는 여러 대안 후보(Alternative Candidate) 중 하나의 양성 후보(Positive Candidate)와 연결된다. 이러한 공식화(Formulation)는 데이터 증강(Data Augmentation), 시간적 대응 관계(Temporal Correspondence), 의미적 관계(Semantic Relationship), 서로 다른 입력 양식(Input Modality) 간의 연관성으로부터 학습 신호(Learning Signal)가 직접 생성될 수 있도록 한다.

유사도 함수(Similarity Function)는 학습된 표현 공간(Representation Space)의 기하학적 구조(Geometric Structure)를 결정하는 데 핵심적인 역할을 한다. 코사인 유사도(Cosine Similarity)와 정규화된 내적(Normalized Dot Product)은 임베딩 벡터(Embedding Vector) 간의 방향적 일치성(Directional Agreement)을 강조하기 때문에 일반적으로 사용된다. 유사도 계산(Similarity Computation) 이전에 L2 정규화(L2 Normalization)를 적용하면 특징 크기(Feature Magnitude)의 영향을 감소시키고 양성 관계와 음성 관계를 비교하기 위한 일관된 수치 범위(Numerical Range)를 설정할 수 있다.

온도 매개변수(Temperature Parameter)는 유사도 점수(Similarity Score)의 차이에 대한 InfoNCE 목적 함수의 민감도(Sensitivity)를 조절한다. 낮은 온도(Low Temperature)는 더욱 뚜렷한 확률 분포(Sharp Probability Distribution)를 생성하며, 어려운 음성 샘플(Hard Negative)을 포함하여 유사도가 높은 후보에 대한 상대적 중요도를 증가시킨다. 높은 온도(High Temperature)는 더욱 완만한 확률 분포(Smooth Probability Distribution)를 생성하여 개별 비교에 대한 민감도를 감소시킨다. 따라서 온도 선택(Temperature Selection)은 기울기 동작(Gradient Behavior)과 학습 안정성(Training Stability)에 영향을 미친다.

최적화 관점(Optimization Perspective)에서 InfoNCE는 앵커 임베딩(Anchor Embedding)과 양성 임베딩(Positive Embedding) 사이의 상대적 유사도를 증가시키는 동시에 경쟁하는 음성 임베딩(Negative Embedding)과의 유사도를 감소시키는 기울기(Gradient)를 생성한다. 유사도가 높은 음성 후보(Negative Candidate)는 일반적으로 소프트맥스 분포(Softmax Distribution)를 통해 더욱 높은 중요도를 부여받는다. 이러한 메커니즘(Mechanism)은 암묵적인 어려운 음성 샘플 가중치 부여(Hard Negative Weighting)를 제공하여 모델이 학습 과정에서 구별하기 어려운 차이에 집중할 수 있도록 한다.

InfoNCE는 상호 정보량 추정(Mutual Information Estimation)을 통해 정보 이론(Information Theory)과도 중요한 연관성을 가진다. 적절한 샘플링 가정(Sampling Assumption)하에서 InfoNCE의 기대 손실(Expected Loss)은 관련 변수(Related Variable) 간의 상호 정보량(Mutual Information)에 대한 하한(Lower Bound)을 설정하며, 이는 I(X;Y) ≥ log(N) − E[L]로 표현된다. 여기서 N은 전체 후보의 수를 나타낸다. 이러한 해석(Interpretation)은 대조 판별(Contrastive Discrimination)을 공유된 통계적 정보(Shared Statistical Information)의 보존과 연결한다.

음성 샘플(Negative Sample)의 수와 다양성(Diversity)은 대조 학습(Contrastive Learning)의 품질과 상호 정보량 하한(Mutual Information Lower Bound)의 잠재적 근접도(Tightness)에 영향을 미친다. 더욱 큰 후보 집합(Candidate Collection)은 풍부한 판별 신호(Discrimination Signal)를 제공할 수 있지만, 그 효과는 샘플링 품질(Sampling Quality)과 표현 일관성(Representation Consistency)에 따라 달라진다. 음성 샘플의 수를 증가시키는 것이 하위 작업 성능(Downstream Performance)의 향상을 자동으로 보장하지는 않으며, 특히 의미적으로 관련된 관측값이 거짓 음성 샘플(False Negative)이 되는 경우에는 더욱 그렇다.

실제 구현(Practical Implementation)에서 InfoNCE는 학습 배치(Training Batch) 내부의 정규화된 임베딩(Normalized Embedding)으로 구성된 유사도 행렬(Similarity Matrix)을 사용하여 계산되는 경우가 많다. 행렬 곱셈(Matrix Multiplication)은 쌍별 유사도 점수(Pairwise Similarity Score)를 효율적으로 계산하며, 마스킹 연산(Masking Operation)은 임베딩을 자기 자신과 비교하는 경우와 같은 유효하지 않은 비교(Invalid Comparison)를 제외한다. 양성 목표 인덱스(Positive Target Index)는 올바르게 대응하는 관측값을 식별하여 표준 교차 엔트로피 연산(Cross-Entropy Operation)으로 대조 목적 함수를 구현할 수 있도록 한다.

SimCLR은 정규화된 온도 스케일 교차 엔트로피 손실(Normalized Temperature-Scaled Cross-Entropy Loss, NT-Xent)로 알려진 InfoNCE의 대칭적 변형(Symmetric Variant)을 사용한다. 각각의 원본 샘플(Original Sample)에 대해 두 개의 증강된 관점(Augmented View)을 생성하며, 각각의 관점은 대응하는 다른 관점을 양성 후보(Positive Candidate)로 사용하는 앵커(Anchor)가 된다. 배치 내부의 나머지 관점은 음성 후보(Negative Candidate)를 제공한다. 양방향(Both Direction)에 대한 손실의 평균을 계산함으로써 배치 전체에서 일관된 표현 학습(Consistent Representation Learning)을 촉진한다.

모멘텀 대조 학습(Momentum Contrast, MoCo)은 질의 인코더(Query Encoder), 모멘텀 기반으로 갱신되는 키 인코더(Key Encoder), 음성 임베딩(Negative Embedding)의 동적 큐(Dynamic Queue)를 사용하여 InfoNCE 목적 함수를 적용한다. 이러한 아키텍처(Architecture)는 음성 후보 집합(Negative Candidate Collection)의 크기를 현재 학습 배치 크기(Training Batch Size)와 분리한다. 상대적으로 일관된 키 표현(Key Representation)을 유지함으로써 모든 음성 샘플을 동시에 처리하지 않고도 효율적인 대조 최적화(Contrastive Optimization)를 수행할 수 있다.

딥러닝 프레임워크(Deep Learning Framework)에서 InfoNCE를 구현할 때는 수치적 안정성(Numerical Stability)과 샘플링 신뢰성(Sampling Reliability)이 필수적이다. 큰 유사도 로짓(Similarity Logit)에 직접 지수 연산(Exponentiation)을 적용하면 수치적 오버플로(Numerical Overflow)가 발생할 수 있으므로, 안정적인 교차 엔트로피(Cross-Entropy) 또는 로그 합 지수 연산(Log-Sum-Exp Operation)을 사용하는 것이 바람직하다. 분산 학습(Distributed Training)은 여러 장치에 걸쳐 음성 후보 집합을 확장할 수 있지만, 동기화(Synchronization), 기울기 전파(Gradient Propagation), 통신 오버헤드(Communication Overhead)를 신중하게 관리해야 한다.

InfoNCE의 효과는 궁극적으로 학습 손실(Training Loss)만이 아니라 표현 품질(Representation Quality)을 통해 평가되어야 한다. 선형 탐색(Linear Probing), 미세 조정(Fine-Tuning), 최근접 이웃 분류(Nearest-Neighbor Classification), 검색 정확도(Retrieval Accuracy), 강건성 테스트(Robustness Testing)는 학습된 임베딩이 전이 가능한 의미 정보(Transferable Semantic Information)를 보존하는지를 확인할 수 있도록 한다. 확률적 판별(Probabilistic Discrimination), 유사도 기반 최적화(Similarity-Based Optimization), 정보 이론적 원리(Information-Theoretic Principle)를 결합함으로써 InfoNCE는 현대적인 자기 지도 학습(Self-Supervised Learning)의 핵심 기반을 제공한다.

## 02.03 SimCLR

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

SimCLR(A Simple Framework for Contrastive Learning of Visual Representations)은 시각 표현의 대조 학습을 위한 단순 프레임워크로, 신경망(Neural Network)이 수동으로 주석이 지정된 레이블(Manually Annotated Label) 없이 전이 가능한 시각적 특징(Transferable Visual Feature)을 획득할 수 있도록 하는 자기 지도 학습(Self-Supervised Learning) 방법이다. 2020년에 소개된 SimCLR은 신중하게 설계된 데이터 증강(Data Augmentation), 표현 아키텍처(Representation Architecture), 대조 최적화(Contrastive Optimization)를 통해 특수한 메모리 뱅크(Memory Bank)나 모멘텀 인코더(Momentum Encoder) 없이도 효과적인 시각 표현(Visual Representation)을 생성할 수 있음을 보여준다.

SimCLR의 기본 원리(Fundamental Principle)는 동일한 이미지에서 독립적으로 증강된 관점(Augmented View) 사이의 일치도(Agreement)를 최대화하는 동시에 다른 이미지에서 생성된 관점과 구별하는 것이다. 이러한 관계는 레이블 없는 관측값(Unlabeled Observation)으로부터 직접 양성 학습 쌍(Positive Training Pair)과 음성 학습 쌍(Negative Training Pair)을 구성한다. 반복적인 대조 최적화(Contrastive Optimization)를 통해 모델은 공유된 의미적 특성(Semantic Characteristic)을 보존하면서 시각적 외형(Visual Appearance)의 특정 변화에 대한 민감도를 감소시키는 방법을 학습한다.

SimCLR 아키텍처(Architecture)는 확률적 데이터 증강 모듈(Stochastic Data Augmentation Module), 공유 신경망 인코더(Shared Neural Network Encoder), 비선형 투영 헤드(Nonlinear Projection Head), 대조 손실 함수(Contrastive Loss Function)로 구성된다. 이러한 구성 요소는 원시 이미지(Raw Image)를 구조화된 임베딩 벡터(Structured Embedding Vector)로 변환하는 종단 간 학습 파이프라인(End-to-End Training Pipeline)을 형성한다. 인코더와 투영 헤드는 자기 지도 사전 학습(Self-Supervised Pretraining) 과정에서 공동으로 최적화되며, 인코더는 하위 응용 분야(Downstream Application)를 위한 핵심 표현을 제공한다.

데이터 증강(Data Augmentation)은 모델이 보존하도록 유도되는 의미적 관계(Semantic Relationship)를 결정하기 때문에 특히 중요하다. SimCLR은 일반적으로 무작위 크기 조정 자르기(Random Resized Cropping), 수평 반전(Horizontal Flipping), 색상 왜곡(Color Distortion), 회색조 변환(Grayscale Conversion), 가우시안 흐림(Gaussian Blurring)을 결합한다. 이러한 변환(Transformation)을 원본 이미지(Original Image)에 독립적으로 적용하면 서로 연관된 두 개의 관점(Correlated View)이 생성되며, 상당한 시각적 차이에도 불구하고 공유 정보를 포함하는 양성 쌍(Positive Pair)이 구성된다.

증강 연산(Augmentation Operation)의 구성과 강도(Strength)는 표현 품질(Representation Quality)에 직접적인 영향을 미친다. 무작위 자르기(Random Cropping)는 모델이 서로 다른 공간 영역(Spatial Region) 간의 관계를 인식하도록 유도하며, 색상 왜곡(Color Distortion)은 피상적인 색상 통계(Color Statistics)에 대한 의존성을 감소시킨다. 이러한 변환을 결합하면 지름길 학습(Shortcut Learning)을 억제할 수 있지만, 지나치게 강한 데이터 증강은 작업 관련 정보(Task-Relevant Information)를 제거하고 잘못된 양성 관계(Misleading Positive Relationship)를 형성할 수 있다.

인코더 네트워크(Encoder Network)는 증강된 이미지(Augmented Image)를 고차원 특징 표현(High-Dimensional Feature Representation)으로 매핑(Mapping)한다. 초기 SimCLR 프레임워크는 주로 ResNet 아키텍처(ResNet Architecture)를 사용하지만, 대안적인 합성곱 신경망(Convolutional Neural Network)과 비전 트랜스포머(Vision Transformer)도 사용할 수 있다. 증강된 두 관점은 동일한 인코더 매개변수(Encoder Parameter)를 사용하여 처리되므로, 일관된 특징 공간(Feature Space)에 표현되고 공유 학습 목적 함수(Shared Learning Objective)를 통해 비교될 수 있다.

비선형 투영 헤드(Nonlinear Projection Head)는 인코더 특징(Encoder Feature)을 대조 최적화(Contrastive Optimization)가 수행되는 별도의 임베딩 공간(Embedding Space)으로 변환한다. 이러한 구성 요소는 일반적으로 비선형 활성화 함수(Nonlinear Activation Function)를 포함하는 다층 퍼셉트론(Multilayer Perceptron)으로 구성된다. 인코더 표현(Encoder Representation)과 투영된 임베딩(Projected Embedding)을 분리하면 대조 목적 함수가 특정 입력 변환에 대한 불변성(Invariance)을 촉진하는 경우에도 인코더가 하위 작업(Downstream Task)에 유용할 수 있는 정보를 보존할 수 있다.

SimCLR은 각각의 학습 배치(Training Batch) 내부에서 직접 양성 관계(Positive Relationship)와 음성 관계(Negative Relationship)를 구성한다. N개의 원본 이미지가 주어지면 각각의 이미지에 대해 독립적으로 증강된 두 개의 관점을 생성하여 총 2N개의 표현(Representation)을 구성한다. 각각의 앵커 표현(Anchor Representation)에 대해 동일한 이미지의 다른 관점은 양성 샘플(Positive Sample)이 되며, 나머지 2N − 2개의 관점은 음성 후보(Negative Candidate)로 사용된다. 이러한 접근 방식은 음성 샘플링(Negative Sampling)을 위한 외부 메모리 뱅크(External Memory Bank)를 유지할 필요성을 제거한다.

학습 목적 함수(Training Objective)는 일반적으로 NT-Xent로 약칭되는 정규화된 온도 스케일 교차 엔트로피 손실(Normalized Temperature-Scaled Cross-Entropy Loss)이다. 정규화된 임베딩(Normalized Embedding) zᵢ와 zⱼ로 구성된 양성 쌍에 대한 손실은 Lᵢⱼ = -log(exp(sim(zᵢ,zⱼ)/τ) / Σₖ≠ᵢ exp(sim(zᵢ,zₖ)/τ))로 표현된다. 유사도 함수(Similarity Function)는 일반적으로 코사인 유사도(Cosine Similarity)를 사용하며, 온도 매개변수(Temperature Parameter) τ는 후보 표현(Candidate Representation)에 대한 확률 분포(Probability Distribution)의 첨예도(Sharpness)를 조절한다.

대조 목적 함수(Contrastive Objective)는 각각의 원본 이미지에서 생성된 두 개의 증강 관점이 모두 앵커(Anchor)로 사용되도록 대칭적으로 적용된다. 최종 학습 손실(Training Loss)은 전체 2N개의 앵커 표현에 대한 개별 손실(Individual Loss)의 평균으로 계산된다. 이러한 대칭적 공식화(Symmetric Formulation)는 양성 쌍 사이의 일관된 정렬(Consistent Alignment)을 촉진하는 동시에 음성 후보와의 분리(Separation)를 유도한다. 효율적인 행렬 곱셈(Matrix Multiplication)은 배치 전체에서 쌍별 유사도 점수(Pairwise Similarity Score)를 동시에 계산할 수 있도록 한다.

배치 크기(Batch Size)는 더욱 큰 배치가 각각의 앵커에 대해 더 많은 음성 후보(Negative Candidate)를 제공하기 때문에 초기 SimCLR 프레임워크에서 중요한 역할을 한다. 더욱 풍부한 음성 샘플 집합(Negative Sample Collection)은 판별력(Discrimination)을 강화하고 표현 학습(Representation Learning)을 향상시킬 수 있지만, 그 효과는 데이터 다양성(Data Diversity)과 샘플링 품질(Sampling Quality)에 따라 달라진다. 대규모 배치(Large Batch)는 메모리 요구량(Memory Requirement)도 증가시키므로 분산 학습(Distributed Training), 혼합 정밀도 연산(Mixed-Precision Computation), 효율적인 유사도 행렬 연산(Similarity Matrix Operation)의 활용이 요구된다.

최적화 전략(Optimization Strategy)은 배치 크기(Batch Size), 학습률(Learning Rate), 온도(Temperature), 모델 용량(Model Capacity), 학습 기간(Training Duration) 간의 상호작용을 고려해야 한다. 초기 SimCLR의 대규모 배치 실험(Large-Batch Experiment)은 일반적으로 LARS로 알려진 계층별 적응형 학습률 스케일링(Layer-wise Adaptive Rate Scaling)을 학습률 스케줄링(Learning Rate Scheduling)과 함께 사용한다. 소규모 구현(Smaller-Scale Implementation)에서는 안정적인 기울기(Stable Gradient)와 효과적인 대조 학습을 유지하도록 하이퍼파라미터(Hyperparameter)를 조정한다면 대안적인 최적화 알고리즘(Optimizer)을 사용할 수 있다.

자기 지도 사전 학습(Self-Supervised Pretraining) 이후에는 일반적으로 투영 헤드(Projection Head)를 제거하고 인코더(Encoder)를 하위 작업(Downstream Task)으로 전이한다. 선형 탐색(Linear Probing)은 인코더 매개변수를 동결(Frozen)한 상태에서 선형 분류기(Linear Classifier)를 학습하여 표현 품질(Representation Quality)을 평가한다. 반면 미세 조정(Fine-Tuning)은 작업별 레이블 데이터(Task-Specific Labeled Data)를 사용하여 사전 학습된 매개변수(Pretrained Parameter)의 일부 또는 전체를 갱신한다. 이러한 평가 전략(Evaluation Strategy)은 SimCLR이 레이블 없는 이미지로부터 전이 가능한 의미 정보(Transferable Semantic Information)를 얼마나 효과적으로 획득하는지를 보여준다.

실제 구현(Practical Implementation)에서는 데이터 증강 재현성(Augmentation Reproducibility), 특징 정규화(Feature Normalization), 양성 목표 인덱싱(Positive Target Indexing), 자기 비교(Self-Comparison)의 제외를 신중하게 관리해야 한다. 지수 함수(Exponential Function)와 로그 함수(Logarithmic Function)를 직접 계산하는 것보다 수치적으로 안정적인 교차 엔트로피 연산(Numerically Stable Cross-Entropy Operation)을 사용하는 것이 바람직하다. 분산 환경(Distributed Environment)에서는 여러 장치의 임베딩을 수집하여 음성 후보 집합을 확장할 수 있지만, 기울기 처리(Gradient Handling)와 통신 비용(Communication Cost)을 고려한 적절한 구현 방식이 필요하다.

SimCLR은 단순한 구조에도 불구하고 연산 비용(Computational Cost), 데이터 증강 민감도(Augmentation Sensitivity), 거짓 음성 관계(False Negative Relationship)와 관련된 한계를 가진다. 동일한 의미적 범주(Semantic Category)에 속하는 서로 다른 이미지가 음성 샘플로 처리될 수 있으며, 이는 의미 있는 특징 구성(Feature Organization)을 약화시킬 가능성이 있다. 그럼에도 불구하고 모듈형 아키텍처(Modular Architecture)와 명확한 최적화 원리(Optimization Principle)는 후속 대조 학습(Contrastive Learning) 및 음성 샘플 없는 학습(Negative-Free Learning) 방법의 기반을 확립하며, 확장 가능한 사전 학습(Scalable Pretraining)과 전이 가능한 컴퓨터 비전 시스템(Transferable Computer Vision System)의 구축을 지원한다.

## 02.04 MoCo

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

모멘텀 대조 학습(Momentum Contrast, MoCo)은 대규모의 일관된 음성 샘플(Negative Sample) 집합을 통해 전이 가능한 시각 표현(Transferable Visual Representation)을 획득하도록 설계된 자기 지도 대조 학습(Self-Supervised Contrastive Learning) 프레임워크이다. 2020년에 소개된 MoCo는 모멘텀 인코더(Momentum Encoder)와 동적 큐(Dynamic Queue)를 통해 음성 후보(Negative Candidate)의 수를 학습 배치 크기(Training Batch Size)로부터 분리함으로써 기존 대조 학습(Conventional Contrastive Learning)의 연산적 한계(Computational Limitation)를 해결한다.

MoCo의 기본 원리(Fundamental Principle)는 대조 학습(Contrastive Learning)을 사전 조회 문제(Dictionary Lookup Problem)로 공식화하는 것이다. 입력 관측값(Input Observation)은 질의 표현(Query Representation)으로 인코딩되며, 후보 키(Candidate Key) 집합에서 자신과 대응하는 양성 키(Positive Key)를 식별해야 한다. 학습 목적 함수(Learning Objective)는 질의가 양성 키와 더욱 유사해지는 동시에 음성 키(Negative Key)와 구별되도록 유도하여 임베딩 공간(Embedding Space) 내부에 의미 있는 관계를 형성한다.

MoCo 아키텍처(Architecture)는 확률적 데이터 증강 모듈(Stochastic Data Augmentation Module), 질의 인코더(Query Encoder), 키 인코더(Key Encoder), 동적 큐(Dynamic Queue), 대조 손실 함수(Contrastive Loss Function)로 구성된다. 동일한 이미지에서 독립적으로 증강된 두 개의 관점(Augmented View)은 별도의 인코더 분기(Encoder Branch)를 통해 처리된다. 질의 인코더는 기울기 기반 학습(Gradient-Based Learning)을 통해 최적화되는 반면, 키 인코더는 연속적인 학습 반복(Training Iteration) 사이의 일관성(Consistency)을 유지하는 모멘텀 메커니즘(Momentum Mechanism)을 통해 갱신된다.

데이터 증강(Data Augmentation)은 자기 지도 학습(Self-Supervised Learning)에 필요한 양성 관계(Positive Relationship)를 생성한다. 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 색상 왜곡(Color Distortion), 회색조 변환(Grayscale Conversion), 가우시안 흐림(Gaussian Blurring)은 동일한 원본 이미지(Original Image)에 대한 다양한 관점(Alternative View)을 생성할 수 있다. 하나의 증강된 관점은 질의 인코더의 입력으로 사용되며, 다른 관점은 키 인코더를 통해 처리되어 공유된 의미 정보(Shared Semantic Information)를 보존하는 표현 사이의 일치도(Agreement)를 높인다.

질의 인코더(Query Encoder)는 증강된 관측값(Augmented Observation)을 대조 비교(Contrastive Comparison)에 사용되는 특징 표현(Feature Representation)으로 변환한다. 일반적으로 ResNet과 같은 합성곱 신경망(Convolutional Neural Network)이 사용되지만, 다른 적절한 아키텍처도 통합할 수 있다. 질의 인코더는 대조 목적 함수(Contrastive Objective)로부터 기울기(Gradient)를 전달받고 역전파(Backpropagation)를 통해 매개변수(Parameter)를 갱신함으로써 학습 과정에서 형성된 관계에 따라 표현을 발전시킨다.

키 인코더(Key Encoder)는 대조 사전(Contrastive Dictionary) 내부에서 양성 후보(Positive Candidate)와 음성 후보(Negative Candidate)로 사용되는 표현을 생성한다. 질의 인코더와 달리 키 인코더의 매개변수는 역전파(Backpropagation)를 통해 직접 최적화되지 않는다. 대신 질의 인코더 매개변수의 지수 이동 평균(Exponential Moving Average)을 사용하여 갱신되며, 이를 통해 키 표현(Key Representation)이 점진적으로 변화하고 이전 학습 반복에서 생성된 임베딩(Embedding)과 상대적으로 높은 일관성을 유지할 수 있다.

모멘텀 갱신 메커니즘(Momentum Update Mechanism)은 θₖ ← mθₖ + (1 − m)θq로 표현할 수 있다. 여기서 θₖ는 키 인코더 매개변수(Key Encoder Parameter), θq는 질의 인코더 매개변수(Query Encoder Parameter), m은 모멘텀 계수(Momentum Coefficient)를 나타낸다. 0.999와 같이 1에 가까운 값은 점진적인 매개변수 갱신(Parameter Update)을 유도한다. 이러한 메커니즘은 키 인코더의 급격한 변화를 감소시키고 새롭게 생성된 임베딩과 이전에 저장된 임베딩 사이의 일관성을 유지하는 데 기여한다.

동적 큐(Dynamic Queue)는 이전 학습 배치(Training Batch)에서 생성된 음성 키 표현(Negative Key Representation)을 저장하는 사전(Dictionary)으로 기능한다. 각각의 학습 반복에서 새롭게 계산된 키 임베딩(Key Embedding)이 큐에 삽입되며, 가장 오래된 임베딩은 선입선출 정책(First-In, First-Out Policy, FIFO)에 따라 제거된다. 이러한 메커니즘은 고정된 사전 용량(Dictionary Capacity)을 유지하며, 모델이 모든 학습 반복에서 음성 후보를 다시 처리하지 않고도 대규모 음성 후보 집합(Negative Candidate Collection)에 접근할 수 있도록 한다.

동적 큐(Dynamic Queue)와 모멘텀 인코더(Momentum Encoder)의 결합은 대조 학습의 두 가지 중요한 요구사항인 사전 크기(Dictionary Size)와 표현 일관성(Representation Consistency)을 해결한다. 대규모 사전(Large Dictionary)은 다양한 음성 예제(Negative Example)를 제공하며, 점진적으로 변화하는 키 인코더는 저장된 임베딩과 현재 임베딩 사이의 불일치(Discrepancy)를 제한한다. 충분한 일관성이 확보되지 않으면 오래된 표현(Outdated Representation)이 상충하는 최적화 신호(Conflicting Optimization Signal)를 발생시키고 대조 비교의 효과를 감소시킬 수 있다.

MoCo는 사전에 저장된 음성 키(Negative Key)로부터 양성 키(Positive Key)를 구별하기 위해 InfoNCE 손실(InfoNCE Loss)을 사용한다. 목적 함수(Objective Function)는 L = -log(exp(q·k+/τ) / (exp(q·k+/τ) + Σᵢ exp(q·kᵢ/τ)))로 표현할 수 있다. 여기서 q는 질의 임베딩(Query Embedding), k+는 양성 키, kᵢ는 음성 키, τ는 온도 매개변수(Temperature Parameter)를 나타낸다. 정규화된 임베딩(Normalized Embedding)은 벡터 내적(Vector Dot Product)을 통한 유사도 비교(Similarity Comparison)를 가능하게 한다.

학습 절차(Training Procedure)는 증강된 이미지 쌍(Augmented Image Pair)을 생성하고, 질의 임베딩과 키 임베딩을 계산하며, 대조 손실(Contrastive Loss)을 평가하고, 기울기 기반 최적화(Gradient-Based Optimization)를 통해 질의 인코더를 갱신하는 과정을 반복한다. 키 인코더는 모멘텀 갱신(Momentum Update)을 통해 질의 인코더의 변화를 추종하며, 새롭게 생성된 키는 큐 내부의 오래된 항목(Old Entry)을 대체한다. 이러한 협조적 연산(Coordinated Operation)은 자기 지도 사전 학습(Self-Supervised Pretraining) 과정 전반에서 지속적으로 발전하는 대조 사전을 형성한다.

MoCo와 SimCLR의 주요 차이점은 음성 샘플 관리(Negative Sample Management) 방식에 있다. SimCLR은 현재 학습 배치 내부의 다른 증강된 관측값에 의존하므로 음성 후보의 수가 배치 크기(Batch Size)에 따라 결정된다. 반면 MoCo는 여러 학습 반복에 걸쳐 음성 표현(Negative Representation)을 유지함으로써 상대적으로 작은 배치(Small Batch)에서도 대규모 사전을 지원할 수 있다. 이러한 아키텍처적 차이(Architectural Distinction)는 제한된 가속기 메모리(Accelerator Memory) 환경에서 더욱 높은 유연성(Flexibility)을 제공한다.

MoCo의 후속 버전(Subsequent Version)은 개선된 데이터 증강 전략(Augmentation Strategy), 투영 아키텍처(Projection Architecture), 학습 구성(Training Configuration)을 통해 초기 프레임워크를 확장한다. MoCo v2는 비선형 투영 헤드(Nonlinear Projection Head), 더욱 강력한 데이터 증강(Strong Data Augmentation), 코사인 학습률 스케줄링(Cosine Learning Rate Scheduling)을 도입한다. MoCo v3는 비전 트랜스포머(Vision Transformer)를 활용한 모멘텀 기반 자기 지도 학습(Momentum-Based Self-Supervised Learning)을 추가로 연구하며, 변화하는 아키텍처 요구사항(Architectural Requirement)을 반영하여 외부 큐(External Queue)를 배치 내부 음성 후보(In-Batch Negative Candidate)로 대체한다.

실제 구현(Practical Implementation)에서는 큐 초기화(Queue Initialization), 임베딩 정규화(Embedding Normalization), 모멘텀 갱신(Momentum Update), 인코더 분기 간의 기울기 격리(Gradient Isolation)를 신중하게 관리해야 한다. 분산 학습(Distributed Training)에서는 일관된 사전(Dictionary)을 유지하기 위해 여러 장치에서 새롭게 생성된 키를 동기화(Synchronization)해야 할 수 있다. 초기 MoCo 구현은 배치 정규화(Batch Normalization)를 통한 정보 누출(Information Leakage)을 방지하기 위해 배치 셔플링(Batch Shuffling)을 도입하여 모델이 의미 있는 시각적 관계(Visual Relationship)를 학습하도록 한다.

MoCo의 효과는 선형 탐색(Linear Probing), 미세 조정(Fine-Tuning), 객체 검출(Object Detection), 분할(Segmentation), 기타 하위 작업(Downstream Task)을 통해 평가된다. 주요 한계로는 거짓 음성 샘플(False Negative), 오래된 사전 항목(Stale Dictionary Entry), 모멘텀 계수와 큐 용량(Queue Capacity)에 대한 민감도(Sensitivity)가 포함된다. 그럼에도 불구하고 모멘텀 기반 표현 갱신(Momentum-Based Representation Update)과 효율적인 음성 샘플링(Efficient Negative Sampling)의 통합은 자기 지도 시각 학습(Self-Supervised Visual Learning)과 전이 가능한 컴퓨터 비전 시스템(Transferable Computer Vision System)을 위한 확장 가능한 기반(Scalable Foundation)을 확립한다.

## 02.05 BYOL

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

자체 잠재 표현 부트스트래핑(Bootstrap Your Own Latent, BYOL)은 음성 샘플(Negative Sample)을 명시적으로 사용하지 않고 전이 가능한 시각 표현(Transferable Visual Representation)을 획득하는 자기 지도 학습(Self-Supervised Learning) 프레임워크이다. 2020년에 소개된 BYOL은 표현 붕괴(Representation Collapse)를 방지하기 위해 대조 학습(Contrastive Learning)에 음성 관계(Negative Relationship)가 필요하다는 기존의 가정에 도전한다. 대신 비대칭 신경망 아키텍처(Asymmetric Network Architecture)와 모멘텀 기반 목표 갱신(Momentum-Based Target Update)을 활용하여 효과적인 학습 신호(Learning Signal)를 형성한다.

BYOL의 기본 원리(Fundamental Principle)는 동일한 이미지의 한 증강 관점(Augmented View)으로부터 다른 증강 관점의 표현(Representation)을 예측하는 것이다. 양성 샘플(Positive Sample)을 음성 후보(Negative Candidate)와 구별하는 대신, 프레임워크는 표현 예측(Representation Prediction)을 통해 관련된 관측값(Related Observation) 사이의 일치도(Agreement)를 높인다. 이러한 접근 방식은 신경망(Neural Network)이 명시적인 음성 샘플 집합(Negative Sample Collection)을 구성하지 않고도 공유된 의미적 특성(Shared Semantic Characteristic)을 발견할 수 있도록 한다.

BYOL 아키텍처(Architecture)는 온라인 네트워크(Online Network)와 목표 네트워크(Target Network)로 알려진 상호작용하는 두 개의 신경망 분기(Neural Network Branch)로 구성된다. 온라인 네트워크는 인코더(Encoder), 투영 헤드(Projection Head), 예측 헤드(Prediction Head)를 포함하며, 목표 네트워크는 인코더와 투영 헤드를 포함한다. 두 분기는 동일한 입력(Input)에서 독립적으로 증강된 관점을 처리하여 자기 지도 표현 획득(Self-Supervised Representation Acquisition)을 지원하는 비대칭 학습 구조(Asymmetric Learning Structure)를 형성한다.

데이터 증강(Data Augmentation)은 BYOL 내부에서 학습 관계(Learning Relationship)를 형성하는 주요 원천을 제공한다. 무작위 크기 조정 자르기(Random Resized Cropping), 수평 반전(Horizontal Flipping), 색상 왜곡(Color Distortion), 회색조 변환(Grayscale Conversion), 가우시안 흐림(Gaussian Blurring), 솔라리제이션(Solarization)은 대안적인 시각적 관측값(Alternative Visual Observation)을 생성할 수 있다. 이러한 변환(Transformation)을 독립적으로 적용하면 모델이 서로 다른 관점에서 공유되는 정보를 보존하면서 외형(Appearance)의 특정 변화에 대한 민감도(Sensitivity)를 감소시키도록 유도할 수 있다.

온라인 인코더(Online Encoder)는 증강된 이미지(Augmented Image)를 고차원 특징 표현(High-Dimensional Feature Representation)으로 변환하며, 이후 해당 표현은 투영 헤드(Projection Head)를 통해 처리된다. 일반적으로 ResNet과 같은 합성곱 신경망(Convolutional Neural Network)이 인코더로 사용되지만, 다른 아키텍처도 통합할 수 있다. 온라인 네트워크는 예측 목적 함수(Prediction Objective)로부터 기울기(Gradient)를 전달받고 목표 표현(Target Representation)과의 일치도를 향상시키기 위해 매개변수(Parameter)를 지속적으로 조정한다.

예측 헤드(Prediction Head)는 온라인 네트워크(Online Network)와 목표 네트워크(Target Network) 사이에 아키텍처적 비대칭성(Architectural Asymmetry)을 도입하는 BYOL의 특징적인 구성 요소이다. 예측 헤드는 투영된 온라인 표현(Projected Online Representation)을 목표 임베딩(Target Embedding)에 대한 예측값(Prediction)으로 변환한다. 일반적으로 다층 퍼셉트론(Multilayer Perceptron)으로 구현되는 이러한 구성 요소는 효과적인 최적화 동역학(Optimization Dynamics)을 형성하는 데 기여하며, 온라인 네트워크가 점진적으로 변화하는 목표 네트워크에서 생성된 표현을 예측할 수 있도록 한다.

목표 네트워크(Target Network)는 온라인 네트워크의 최적화(Optimization)를 유도하는 참조 임베딩(Reference Embedding)을 생성한다. 공동으로 학습되는 기존 신경망 분기(Conventionally Jointly Trained Neural Network Branch)와 달리, 목표 네트워크는 예측 손실(Prediction Loss)로부터 기울기를 전달받지 않는다. 기울기 차단 연산(Stop-Gradient Operation)은 목표 표현을 통한 직접적인 역전파(Backpropagation)를 방지하여 각각의 학습 반복(Training Iteration)에서 최적화 과정이 목표 임베딩을 고정된 참조값(Fixed Reference)으로 처리하도록 보장한다.

목표 네트워크 매개변수(Target Network Parameter)는 온라인 네트워크 매개변수(Online Network Parameter)의 지수 이동 평균(Exponential Moving Average, EMA)을 통해 갱신된다. 이러한 메커니즘은 ξ ← τξ + (1 − τ)θ로 표현되며, 여기서 ξ는 목표 매개변수(Target Parameter), θ는 대응하는 온라인 매개변수(Online Parameter), τ는 모멘텀 계수(Momentum Coefficient)를 나타낸다. 점진적인 목표 갱신(Gradual Target Update)은 상대적으로 안정적인 예측 목표(Prediction Objective)를 제공하는 동시에 목표 네트워크가 학습 과정 전반에 걸쳐 지속적으로 발전할 수 있도록 한다.

BYOL은 일반적으로 L2 정규화된 임베딩(L2-Normalized Embedding) 사이의 제곱 유클리드 거리(Squared Euclidean Distance)를 기반으로 하는 예측 손실(Prediction Loss)을 사용한다. 정규화된 온라인 예측값(Normalized Online Prediction) p와 정규화된 목표 표현(Normalized Target Representation) z가 주어지면 목적 함수(Objective Function)는 L = \|\|p − z\|\|² = 2 − 2(p·z)로 표현된다. 이러한 목적 함수를 최소화하는 것은 코사인 유사도(Cosine Similarity)를 최대화하는 것과 동일하며, 독립적으로 증강된 관점으로부터 생성된 표현 사이의 방향적 정렬(Directional Alignment)을 촉진한다.

학습 목적 함수(Learning Objective)는 온라인 네트워크와 목표 네트워크에 제공되는 증강 관점(Augmented View)을 서로 교환함으로써 대칭적으로 적용된다. 따라서 각각의 관점은 양방향 예측(Prediction Direction)에 모두 기여하며, 생성된 손실값(Loss Value)은 온라인 네트워크를 갱신하기 전에 결합된다. 이러한 대칭적 학습 절차(Symmetric Training Procedure)는 서로 다른 관측값 사이의 일관성(Consistency)을 강화하는 동시에 예측 분기(Prediction Branch)와 목표 분기(Target Branch) 사이의 아키텍처적 비대칭성(Architectural Asymmetry)을 유지한다.

표현 붕괴(Representation Collapse)는 신경망이 서로 다른 관측값을 동일하거나 거의 동일한 임베딩(Embedding)으로 매핑하여 입력 간의 의미 있는 차이(Meaningful Distinction)를 제거할 때 발생한다. 붕괴된 표현(Collapsed Representation)이 BYOL의 예측 목적 함수를 최소화할 수 있음에도 불구하고, 실험적 결과(Empirical Result)는 비대칭 아키텍처(Asymmetric Architecture), 예측 헤드(Prediction Head), 정규화 메커니즘(Normalization Mechanism), 목표 갱신 동역학(Target Update Dynamics)이 종합적으로 표현 붕괴가 발생하지 않는 해(Noncollapsed Solution)를 지원할 수 있음을 보여준다.

SimCLR 및 MoCo와 달리 BYOL은 명시적인 음성 샘플링(Explicit Negative Sampling), 대규모 음성 사전(Large Negative Dictionary), 모든 후보 쌍(Candidate Pair)에 대한 유사도 비교(Similarity Comparison)를 요구하지 않는다. 이러한 차이점은 음성 샘플 가용성(Negative Sample Availability)에 대한 의존성을 감소시키며, 거짓 음성 샘플(False Negative)이 될 수 있는 의미적으로 관련된 관측값(Semantically Related Observation)을 직접적으로 분리하는 문제를 방지한다. 그러나 배치 크기(Batch Size)와 정규화 통계(Normalization Statistics)는 여전히 학습 안정성(Training Stability)과 표현 품질(Representation Quality)에 영향을 미칠 수 있다.

학습 절차(Training Procedure)는 증강된 이미지 쌍(Augmented Image Pair)을 생성하고, 온라인 예측값(Online Prediction)과 목표 임베딩(Target Embedding)을 계산하며, 대칭적 예측 손실(Symmetric Prediction Loss)을 평가하고, 역전파(Backpropagation)를 통해 온라인 네트워크를 갱신하는 과정을 반복한다. 이후 목표 인코더(Target Encoder)와 투영 헤드(Projection Head)는 지수 이동 평균(Exponential Moving Average)을 사용하여 갱신된다. 이러한 협조적 연산(Coordinated Operation)은 지속적으로 발전하는 표현이 추가 학습을 위한 목표를 제공하는 부트스트래핑 과정(Bootstrapping Process)을 형성한다.

실제 구현(Practical Implementation)에서는 목표 네트워크 초기화(Target Network Initialization), 기울기 격리(Gradient Isolation), 임베딩 정규화(Embedding Normalization), 모멘텀 스케줄링(Momentum Scheduling), 예측기 아키텍처(Predictor Architecture)를 신중하게 관리해야 한다. 목표 인코더(Target Encoder)와 투영기(Projector)는 일반적으로 대응하는 온라인 매개변수(Online Parameter)를 사용하여 초기화된다. 모멘텀 계수(Momentum Coefficient)는 학습 과정에서 점진적으로 증가할 수 있으며, 이를 통해 학습된 표현 공간(Representation Space)이 더욱 성숙해짐에 따라 더욱 안정적인 목표 표현을 제공할 수 있다.

자기 지도 사전 학습(Self-Supervised Pretraining) 이후에는 예측 헤드(Prediction Head), 투영 헤드(Projection Head), 목표 분기(Target Branch)를 제거할 수 있으며, 사전 학습된 온라인 인코더(Pretrained Online Encoder)는 하위 응용 분야(Downstream Application)를 위해 유지된다. 선형 탐색(Linear Probing), 미세 조정(Fine-Tuning), 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation)은 실질적인 평가 메커니즘(Evaluation Mechanism)을 제공한다. BYOL은 음성 샘플 없는 표현 학습(Negative-Free Representation Learning)을 위한 중요한 기반을 확립하며, 예측 일관성(Predictive Consistency)과 비대칭 최적화(Asymmetric Optimization)가 전이 가능한 시각 지능(Transferable Visual Intelligence)을 지원할 수 있음을 보여준다.

## 02.06 Negative Free Methods

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

음성 샘플 없는 학습 방법(Negative-Free Learning Method)은 자기 지도 표현 학습(Self-Supervised Representation Learning)의 주요 발전 방향으로, 신경망(Neural Network)이 음성 샘플 쌍(Negative Sample Pair)을 명시적으로 구성하지 않고도 정보량이 풍부한 특징(Informative Feature)을 획득할 수 있도록 한다. 양성 관측값(Positive Observation)을 음성 후보(Negative Candidate)와 구별하는 기존 대조 학습 접근 방식(Conventional Contrastive Learning Approach)과 달리, 이러한 방법은 예측 일관성(Predictive Consistency), 아키텍처적 비대칭성(Architectural Asymmetry), 통계적 정규화(Statistical Regularization), 자기 증류(Self-Distillation)를 활용하여 표현 공간(Representation Space)을 구성한다.

음성 샘플 없는 학습(Negative-Free Learning)의 개발 동기(Motivation)는 기존 대조 학습(Conventional Contrastive Learning)의 여러 한계에서 비롯된다. 대규모 음성 샘플 집합(Negative Sample Collection)을 구성하는 과정은 상당한 연산 요구사항(Computational Requirement)과 메모리 요구사항(Memory Requirement)을 발생시킬 수 있으며, 복잡한 데이터셋(Dataset)에서는 적절한 음성 샘플을 선택하기가 더욱 어려워진다. 의미적으로 관련된 관측값(Semantically Related Observation)이 음성 샘플로 잘못 처리될 수도 있으며, 이는 상충하는 학습 신호(Conflicting Learning Signal)를 발생시키고 표현 품질(Representation Quality)을 저하시킨다.

음성 샘플 없는 학습의 근본적인 과제(Fundamental Challenge)는 신경망이 서로 다른 입력에 대해 동일하거나 거의 동일한 임베딩(Embedding)을 생성하는 표현 붕괴(Representation Collapse)를 방지하는 것이다. 증강된 관점(Augmented View) 사이의 일치도(Agreement)를 단순히 최대화하면 자명한 상수 표현(Trivial Constant Representation)이 생성될 수 있다. 따라서 음성 샘플 없는 프레임워크(Negative-Free Framework)는 관련된 관측값 사이의 일관성(Consistency)을 촉진하는 동시에 특징 다양성(Feature Diversity)을 보존하는 대안적 메커니즘(Alternative Mechanism)을 도입해야 한다.

자체 잠재 표현 부트스트래핑(Bootstrap Your Own Latent, BYOL)은 비대칭 온라인 네트워크(Asymmetric Online Network)와 목표 네트워크(Target Network)를 통해 표현 붕괴(Representation Collapse) 문제를 해결한다. 온라인 네트워크는 모멘텀 기반으로 갱신되는 목표 네트워크(Momentum-Updated Target Network)에서 생성된 표현을 예측하며, 기울기 차단 연산(Stop-Gradient Operation)은 목표 분기(Target Branch)의 직접적인 최적화를 방지한다. 이러한 부트스트래핑 메커니즘(Bootstrapping Mechanism)은 명시적인 음성 관계(Negative Relationship)나 외부 메모리 뱅크(External Memory Bank) 없이도 효과적인 표현 학습(Representation Learning)을 가능하게 한다.

단순 샴 표현 학습(Simple Siamese Representation Learning, SimSiam)은 모멘텀 인코더(Momentum Encoder)와 대규모 음성 샘플 집합(Large Negative Sample Collection)을 제거함으로써 음성 샘플 없는 학습을 더욱 단순화한다. 이러한 아키텍처(Architecture)는 공유 인코더(Shared Encoder), 투영 헤드(Projection Head), 예측 헤드(Prediction Head)를 사용하며, 목표 표현(Target Representation)에 기울기 차단 연산(Stop-Gradient Operation)을 적용한다. 이 프레임워크는 아키텍처적 비대칭성(Architectural Asymmetry)과 적절한 기울기 처리(Gradient Handling)가 표현 붕괴 없는 표현 학습(Noncollapsed Representation Learning)을 지원할 수 있음을 보여준다.

기울기 차단 메커니즘(Stop-Gradient Mechanism)은 예측 목표(Prediction Target)를 직접 최적화되는 표현(Directly Optimized Representation)으로부터 분리함으로써 여러 음성 샘플 없는 학습 아키텍처에서 중요한 역할을 수행한다. 역전파(Backpropagation) 과정에서 기울기(Gradient)가 지정된 목표 분기(Designated Target Branch)를 통해 전달되는 것을 방지한다. 이러한 방식은 신경망 매개변수(Network Parameter)가 공유되는 경우에도 비대칭 최적화 동역학(Asymmetric Optimization Dynamics)을 형성하지만, 기울기 차단만으로 모든 상황에서 표현 붕괴(Representation Collapse)의 방지를 보장하지는 않는다.

Barlow Twins는 중복성 감소(Redundancy Reduction)를 기반으로 하는 음성 샘플 없는 표현 학습의 통계적 접근 방식(Statistical Approach)을 도입한다. 이 프레임워크는 독립적으로 증강된 관점에서 생성된 임베딩 사이의 교차 상관 행렬(Cross-Correlation Matrix)을 계산한다. 목적 함수(Objective Function)는 대각선 요소(Diagonal Element)가 1에 가까워지도록 유도하는 동시에 비대각선 요소(Off-Diagonal Element)를 0에 가깝게 감소시킨다. 이를 통해 대응하는 특징 사이의 일관성을 촉진하고 서로 다른 특징 차원(Feature Dimension) 사이의 중복 관계(Redundant Relationship)를 감소시킨다.

분산-불변성-공분산 정규화(Variance-Invariance-Covariance Regularization, VICReg)는 정보량이 풍부한 표현(Informative Representation)을 유지하기 위해 세 가지 상호 보완적 목적 함수(Complementary Objective)를 명시적으로 결합한다. 불변성 구성 요소(Invariance Component)는 관련된 임베딩 사이의 일치도를 촉진하고, 분산 구성 요소(Variance Component)는 개별 특징 차원이 상수(Constant)가 되는 것을 방지하며, 공분산 구성 요소(Covariance Component)는 서로 다른 차원 사이의 중복성을 감소시킨다. 이러한 메커니즘은 직접적인 통계적 제약조건(Statistical Constraint)을 통해 표현 붕괴 문제를 해결한다.

자기 증류(Self-Distillation)는 수동으로 주석이 지정된 레이블(Manually Annotated Label)을 요구하지 않고 학생 네트워크(Student Network)와 교사 네트워크(Teacher Network) 사이에서 지식(Knowledge)을 전달하는 음성 샘플 없는 학습의 또 다른 중요한 발전 방향이다. 학생 네트워크는 관련된 관측값으로부터 교사 네트워크가 생성한 출력 분포(Output Distribution)를 재현하도록 학습한다. 모멘텀 갱신(Momentum Update), 출력 정규화(Output Normalization), 분포 제약조건(Distributional Constraint)은 서로 다른 입력 사이의 의미 있는 차이를 보존하면서 안정적인 학습 목표(Stable Learning Target)를 형성할 수 있다.

레이블 없는 자기 증류(Self-Distillation with No Labels, DINO)는 특히 비전 트랜스포머(Vision Transformer)를 활용한 시각 표현 학습(Visual Representation Learning)에 자기 증류 원리(Self-Distillation Principle)를 적용한다. 학생 네트워크는 서로 다른 증강 이미지 관점(Augmented Image View)에 대한 교사 네트워크의 출력을 예측하며, 교사 네트워크는 지수 이동 평균(Exponential Moving Average)을 통해 발전한다. 중심화(Centering)와 첨예화(Sharpening) 연산은 출력 분포를 조절하고 퇴화된 해(Degenerate Solution)를 방지하는 데 기여하여 전이 가능한 의미 표현(Transferable Semantic Representation)의 형성을 지원한다.

음성 샘플 없는 학습 방법(Negative-Free Learning Method)은 표현 정렬(Representation Alignment)과 특징 다양성(Feature Diversity) 사이의 균형을 유지하는 방식에서 차이를 보인다. BYOL과 SimSiam은 주로 예측 아키텍처(Predictive Architecture)와 비대칭 최적화(Asymmetric Optimization)에 의존하는 반면, Barlow Twins와 VICReg는 임베딩 내부의 통계적 관계(Statistical Relationship)를 명시적으로 조절한다. 자기 증류 프레임워크(Self-Distillation Framework)는 분포 수준의 예측 목적 함수(Distribution-Level Prediction Objective)를 도입하여 정보량이 풍부한 표현 공간이 여러 상호 보완적 학습 메커니즘(Complementary Learning Mechanism)을 통해 형성될 수 있음을 보여준다.

데이터 증강(Data Augmentation)은 음성 샘플 없는 목적 함수(Negative-Free Objective)가 서로 다른 관점 사이에서 형성된 관계의 품질에 크게 의존하기 때문에 여전히 필수적이다. 변환(Transformation)은 관련된 의미 정보(Semantic Information)를 보존하면서 외형(Appearance), 공간 구조(Spatial Structure), 관측 조건(Observation Condition)에 의미 있는 변화를 도입해야 한다. 지나치게 제한적인 데이터 증강(Restrictive Augmentation)은 지름길 학습(Shortcut Learning)을 유발할 수 있으며, 반대로 지나치게 강한 변환(Aggressive Transformation)은 하위 작업(Downstream Task)에 필요한 정보를 제거할 수 있다.

연산 효율성(Computational Efficiency)은 많은 음성 샘플 없는 접근 방식이 음성 후보에 대한 대규모 쌍별 유사도 행렬(Pairwise Similarity Matrix)의 구성을 회피하기 때문에 중요한 장점으로 작용한다. 그러나 추가적인 인코더 분기(Encoder Branch), 투영 네트워크(Projection Network), 공분산 계산(Covariance Computation), 교사 네트워크 갱신(Teacher Network Update)은 각각 별도의 연산 요구사항을 발생시킨다. 따라서 실제 효율성(Actual Efficiency)은 모델 아키텍처(Model Architecture), 임베딩 차원(Embedding Dimensionality), 배치 크기(Batch Size), 가용 하드웨어 자원(Available Hardware Resource)에 따라 달라진다.

실제 구현(Practical Implementation)에서는 임베딩 분산(Embedding Variance), 특징 공분산(Feature Covariance), 유효 차원성(Effective Dimensionality), 학습 안정성(Training Stability)을 신중하게 모니터링해야 한다. 붕괴된 임베딩(Collapsed Embedding) 역시 작은 손실값(Loss Value)을 생성할 수 있으므로, 예측 손실(Prediction Loss)의 감소가 반드시 성공적인 표현 학습을 의미하지는 않는다. 따라서 통계적 진단(Statistical Diagnostics)과 하위 작업 평가(Downstream Evaluation)를 결합하여 퇴화된 해(Degenerate Solution), 과도한 중복성(Excessive Redundancy), 불충분한 의미적 판별력(Insufficient Semantic Discrimination)을 식별해야 한다.

음성 샘플 없는 학습의 효과는 궁극적으로 선형 탐색(Linear Probing), 미세 조정(Fine-Tuning), 검색(Retrieval), 객체 검출(Object Detection), 분할(Segmentation), 서로 다른 도메인(Domain)에 대한 전이 학습(Transfer Learning)을 통해 평가된다. 명시적인 음성 관계(Explicit Negative Relationship)에 대한 의존성을 감소시킴으로써 이러한 방법은 복잡한 시각 환경(Visual Environment), 언어 환경(Linguistic Environment), 다중 양식 환경(Multimodal Environment)으로 자기 지도 학습(Self-Supervised Learning)의 적용 가능성을 확장하는 동시에 확장 가능하고 전이 가능한 표현 학습(Scalable and Transferable Representation Learning)을 위한 대안적 기반(Alternative Foundation)을 확립한다.

## 02.07 Contrastive in NLP

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

자연어 처리(Natural Language Processing, NLP)에서의 대조 학습(Contrastive Learning)은 신경망(Neural Network)이 텍스트 관측값(Textual Observation) 사이의 관계를 식별함으로써 의미 있는 언어 표현(Linguistic Representation)을 획득할 수 있도록 한다. 토큰 예측(Token Prediction)이나 수동으로 주석이 지정된 분류 목표(Manually Annotated Classification Target)에만 의존하는 대신, 대조 목적 함수(Contrastive Objective)는 의미적으로 관련된 텍스트가 임베딩 공간(Embedding Space)에서 서로 가까운 위치를 차지하도록 유도하는 동시에 관련성이 없는 대안적 텍스트와 구별되도록 한다.

일반적으로 문장 대조 학습(Sentence Contrastive Learning, Sentence CL)이라고 불리는 문장 수준 대조 학습(Sentence-Level Contrastive Learning)은 완전한 문장(Complete Sentence)에 대한 정보량이 풍부한 표현(Informative Representation)을 구성하는 데 중점을 둔다. 기본 목적은 개별 단어(Individual Word)와 구문 패턴(Syntactic Pattern)을 넘어 의미적 내용(Semantic Meaning)을 포착하는 것이다. 양성 문장 쌍(Positive Sentence Pair)과 음성 문장 쌍(Negative Sentence Pair)을 비교함으로써 모델은 의미적 유사도 추정(Semantic Similarity Estimation), 정보 검색(Information Retrieval), 군집화(Clustering), 하위 언어 이해(Downstream Language Understanding)를 지원하는 표현을 학습한다.

문장 대조 학습 아키텍처(Sentence Contrastive Learning Architecture)는 일반적으로 사전 학습된 언어 인코더(Pretrained Language Encoder), 풀링 메커니즘(Pooling Mechanism), 선택적 투영 헤드(Optional Projection Head), 대조 손실 함수(Contrastive Loss Function)로 구성된다. BERT 및 RoBERTa와 같은 트랜스포머 기반 모델(Transformer-Based Model)이 문장 인코더(Sentence Encoder)로 자주 사용된다. 이러한 구성 요소는 가변 길이 텍스트 시퀀스(Variable-Length Textual Sequence)를 효율적인 의미 비교(Semantic Comparison)와 표현 최적화(Representation Optimization)에 적합한 고정 차원 임베딩 벡터(Fixed-Dimensional Embedding Vector)로 변환한다.

양성 문장 쌍(Positive Sentence Pair)의 구성은 모델이 보존해야 하는 언어적 속성(Linguistic Property)을 결정하기 때문에 핵심적인 요구사항이다. 양성 쌍(Positive Pair)은 의역 문장(Paraphrase), 의미적으로 동등한 문장(Semantically Equivalent Sentence), 동일한 텍스트의 증강된 버전(Augmented Version), 자연스럽게 연관된 관측값(Naturally Associated Observation)으로 구성될 수 있다. 신중하게 선택된 양성 관계(Positive Relationship)는 문맥적 의미(Contextual Meaning)와 의미적 의도(Semantic Intent)에 대한 민감도를 유지하면서 피상적인 언어적 차이(Superficial Linguistic Difference)에 대한 불변성(Invariance)을 촉진한다.

텍스트 증강(Text Augmentation)은 컴퓨터 비전(Computer Vision)에서 발생하는 문제와 상당히 다른 과제를 제시한다. 동의어 대체(Synonym Replacement), 토큰 삭제(Token Deletion), 역번역(Back-Translation), 문맥 기반 단어 치환(Contextual Word Substitution)과 같은 연산은 대안적인 문장 관점(Alternative Sentence View)을 생성할 수 있다. 그러나 사소한 텍스트 수정(Textual Modification)도 사실적 의미(Factual Meaning), 부정 표현(Negation), 문법적 관계(Grammatical Relationship)를 변경할 수 있다. 따라서 데이터 증강 전략(Augmentation Strategy)은 언어적 다양성(Linguistic Diversity)과 의미 보존(Semantic Preservation) 사이의 균형을 유지해야 한다.

음성 문장 쌍(Negative Sentence Pair)은 임베딩 공간(Embedding Space)을 구조화하는 데 필요한 경쟁적 대안(Competing Alternative)을 제공한다. 무작위로 선택된 문장(Randomly Selected Sentence), 관련성이 없는 문서(Unrelated Document), 동일한 학습 배치(Training Batch) 내부의 다른 관측값은 음성 후보(Negative Candidate)로 사용될 수 있다. 어려운 음성 샘플(Hard Negative)은 서로 다른 의미를 표현하면서 어휘적 유사성(Lexical Similarity)이나 구조적 유사성(Structural Similarity)을 나타낼 때 특히 유용하며, 모델이 피상적인 텍스트 중복(Textual Overlap)을 넘어 미묘한 의미적 차이(Subtle Semantic Difference)를 구별하도록 유도한다.

거짓 음성 샘플(False Negative)은 독립적으로 샘플링된 문장이 동등하거나 밀접하게 관련된 의미를 전달할 수 있기 때문에 중요한 과제를 제시한다. 이러한 관측값을 음성 샘플로 처리하면 상충하는 최적화 신호(Conflicting Optimization Signal)가 발생하고 표현 공간의 의미적 기하 구조(Semantic Geometry)가 왜곡될 수 있다. 의미 기반 필터링(Semantic Filtering), 중복 검출(Duplicate Detection), 지도 관계(Supervised Relationship), 신중하게 설계된 샘플링 전략(Sampling Strategy)은 잘못 할당된 음성 쌍(Incorrectly Assigned Negative Pair)의 영향을 감소시킬 수 있다.

단순 문장 임베딩 대조 학습(Simple Contrastive Learning of Sentence Embeddings, SimCSE)은 최소한의 데이터 증강(Minimal Augmentation)을 사용하여 효과적인 문장 표현(Sentence Representation)을 획득할 수 있음을 보여준다. 비지도 학습 변형(Unsupervised Variant)은 독립적으로 샘플링된 드롭아웃 마스크(Dropout Mask)를 적용하여 동일한 문장을 사전 학습된 언어 인코더(Pretrained Language Encoder)를 통해 두 번 처리한다. 그 결과 생성된 임베딩은 양성 쌍(Positive Pair)을 형성하며, 학습 배치 내부의 다른 문장과 연관된 임베딩은 음성 후보(Negative Candidate)를 제공한다.

지도 학습 기반 SimCSE(Supervised SimCSE)는 자연어 추론 데이터셋(Natural Language Inference Dataset, NLI)에서 도출된 관계를 통합하여 이러한 프레임워크를 확장한다. 함의 관계 문장 쌍(Entailment Sentence Pair)은 양성 예제(Positive Example)로 처리되며, 동일한 전제(Premise)와 연관된 모순 문장(Contradiction Sentence)은 어려운 음성 샘플(Hard Negative)을 제공한다. 이러한 접근 방식은 명시적인 의미적 지도 신호(Explicit Semantic Supervision)를 도입하며, 어휘적 유사성(Lexical Similarity)이나 비지도 데이터 증강(Unsupervised Augmentation)만으로 항상 포착할 수 없는 의미 관계(Semantic Relationship)를 모델이 구별하도록 지원한다.

InfoNCE 목적 함수(InfoNCE Objective)는 문장 표현(Sentence Representation)을 최적화하는 데 자주 사용된다. 앵커 임베딩(Anchor Embedding) q, 대응하는 양성 임베딩(Positive Embedding) k+, 후보 임베딩 집합(Candidate Embedding Collection) kᵢ가 주어지면 손실 함수(Loss Function)는 L = -log(exp(sim(q,k+)/τ) / Σᵢ exp(sim(q,kᵢ)/τ))로 표현된다. 분모(Denominator)는 양성 후보(Positive Candidate)를 포함하며, 온도 매개변수(Temperature Parameter) τ는 의미적 유사도 점수(Semantic Similarity Score)의 차이에 대한 목적 함수의 민감도(Sensitivity)를 조절한다.

풀링 전략(Pooling Strategy)은 토큰 수준 표현(Token-Level Representation)을 문장 수준 임베딩(Sentence-Level Embedding)으로 집계하는 방식을 결정한다. 일반적인 접근 방식에는 분류 토큰(Classification Token)의 문맥적 표현(Contextual Representation) 활용, 유효한 토큰(Valid Token)에 대한 평균 풀링(Mean Pooling), 어텐션 기반 집계(Attention-Based Aggregation)가 포함된다. 필요한 경우 패딩 토큰(Padding Token)을 제외해야 하며, L2 정규화(L2 Normalization)는 코사인 유사도 계산(Cosine Similarity Computation)과 효율적인 벡터 검색(Vector Retrieval)을 위해 일관된 임베딩 크기(Embedding Magnitude)를 설정할 수 있다.

문장 대조 학습(Contrastive Sentence Learning)은 사전 학습된 언어 표현(Pretrained Language Representation)이 임베딩 공간의 좁은 영역에 집중되는 현상인 비등방성(Anisotropy) 문제도 다룬다. 대조 최적화(Contrastive Optimization)는 양성 정렬(Positive Alignment)과 더욱 광범위한 표현 균일성(Representation Uniformity)을 촉진함으로써 문장 임베딩의 분포(Distribution)를 개선할 수 있다. 그러나 관측값 사이의 과도한 분리(Excessive Separation)는 의미 있는 의미적 이웃 구조(Semantic Neighborhood)를 훼손할 수 있으므로 신중한 온도 설정(Temperature Configuration)과 샘플링 구성(Sampling Configuration)이 요구된다.

실제 문장 대조 학습 구현(Practical Sentence CL Implementation)은 쌍으로 구성된 텍스트 입력(Paired Textual Input)을 공유 인코더(Shared Encoder)를 통해 처리하고, 풀링(Pooling)과 정규화(Normalization)를 적용하며, 배치 단위 유사도 행렬(Batchwise Similarity Matrix)을 구성한다. 양성 목표 인덱스(Positive Target Index)는 대응하는 문장 임베딩을 식별하며, 교차 엔트로피 연산(Cross-Entropy Operation)은 대조 목적 함수를 평가한다. 기울기 기반 최적화(Gradient-Based Optimization)는 학습 가능한 매개변수(Trainable Parameter)를 갱신하며, 분산 임베딩 수집(Distributed Embedding Collection)은 사용 가능한 음성 후보의 다양성을 증가시킬 수 있다.

대조 학습 기반 문장 표현(Contrastive Sentence Representation)은 의미 검색(Semantic Search), 질의응답(Question Answering), 문서 검색(Document Retrieval), 추천 시스템(Recommendation System), 중복 검출(Duplicate Detection), 검색 증강 생성(Retrieval-Augmented Generation, RAG)을 포함한 다양한 실제 자연어 처리 응용 분야(Real-World NLP Application)를 지원한다. 사전에 계산된 문장 임베딩(Precomputed Sentence Embedding)은 벡터 데이터베이스(Vector Database)에 저장될 수 있으며, 근사 최근접 이웃 검색(Approximate Nearest-Neighbor Search)을 통해 효율적으로 비교될 수 있다. 이를 통해 정확한 키워드 일치(Exact Keyword Correspondence)가 아닌 문맥적 의미(Contextual Meaning)를 기반으로 하는 확장 가능한 검색(Scalable Retrieval)이 가능해진다.

문장 대조 학습의 효과는 의미적 텍스트 유사도 벤치마크(Semantic Textual Similarity Benchmark), 검색 평가 지표(Retrieval Metric), 군집화 품질(Clustering Quality), 하위 작업 전이 성능(Downstream Transfer Performance)을 통해 평가되어야 한다. 스피어만 상관계수(Spearman Correlation), 상위 K개 재현율(Recall\\@K), 평균 역순위(Mean Reciprocal Rank, MRR), 정규화 할인 누적 이득(Normalized Discounted Cumulative Gain, NDCG)은 상호 보완적인 평가 관점(Evaluation Perspective)을 제공한다. 문장 대조 학습(Sentence CL)은 전이 가능한 언어 표현(Transferable Linguistic Representation)의 기반을 확립하고 자기 지도 언어 학습(Self-Supervised Language Learning)을 실용적인 의미 지능(Practical Semantic Intelligence)과 연결한다.

## 02.08 Multimodal Contrastive

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

다중 양식 대조 학습(Multimodal Contrastive Learning)은 인공지능 시스템(Artificial Intelligence System)이 이미지(Image), 텍스트(Text), 오디오(Audio), 비디오(Video)를 포함한 서로 다른 데이터 양식(Data Modality)으로부터 통합된 의미 표현(Unified Semantic Representation)을 획득할 수 있도록 한다. 양식별 특징(Modality-Specific Feature)을 독립적으로 학습하는 대신, 다중 양식 대조 목적 함수(Multimodal Contrastive Objective)는 서로 다른 양식에 걸쳐 대응하는 관측값 사이의 관계를 형성한다. 이러한 접근 방식은 이질적인 정보(Heterogeneous Information)를 의미 있게 비교할 수 있는 공유 표현 공간(Shared Representation Space)을 지원한다.

대조 언어-이미지 사전 학습(Contrastive Language-Image Pretraining, CLIP)은 2021년에 소개된 대표적인 다중 양식 학습 프레임워크(Multimodal Learning Framework)이다. CLIP은 대규모 대조 사전 학습(Large-Scale Contrastive Pretraining)을 통해 시각적 관측값(Visual Observation)과 자연어 설명(Natural Language Description) 사이의 관계를 학습한다. 공유 의미 공간(Shared Semantic Space) 내부에서 이미지 임베딩(Image Embedding)과 텍스트 임베딩(Text Embedding)을 정렬함으로써 기존의 작업별 분류 레이블(Task-Specific Classification Label) 없이도 시각 인식(Visual Recognition)과 교차 양식 검색(Cross-Modal Retrieval)을 수행할 수 있도록 한다.

CLIP의 기본 원리(Fundamental Principle)는 시각적 관측값(Visual Observation)과 언어적 관측값(Linguistic Observation)의 경쟁적인 조합 중에서 일치하는 이미지-텍스트 쌍(Image-Text Pair)을 식별하는 것이다. 이미지와 이에 대응하는 텍스트 설명(Textual Description)은 양성 쌍(Positive Pair)을 구성하며, 일치하지 않는 조합(Mismatched Combination)은 음성 후보(Negative Candidate)로 사용된다. 반복적인 최적화(Iterative Optimization)를 통해 모델은 자연어 표현(Natural Language Expression)에 대응하는 시각적 개념(Visual Concept)을 학습하고, 독립적으로 인코딩된 양식(Independently Encoded Modality) 사이의 의미적 연결(Semantic Connection)을 형성한다.

CLIP 아키텍처(Architecture)는 이미지 인코더(Image Encoder)와 텍스트 인코더(Text Encoder)로 알려진 두 개의 독립적인 신경망 분기(Independent Neural Network Branch)로 구성된다. 이미지 인코더는 합성곱 신경망(Convolutional Neural Network)이나 비전 트랜스포머(Vision Transformer)와 같은 아키텍처를 사용하여 시각적 특징(Visual Feature)을 추출한다. 텍스트 인코더는 트랜스포머 기반 아키텍처(Transformer-Based Architecture)를 통해 토큰화된 자연어 설명(Tokenized Natural Language Description)을 처리한다. 두 분기는 각각의 출력을 호환 가능한 차원성(Compatible Dimensionality)을 가진 공유 임베딩 공간(Shared Embedding Space)으로 투영한다.

이미지 인코더(Image Encoder)는 시각적 관측값을 객체(Object), 장면(Scene), 속성(Attribute), 기타 의미적 특성(Semantic Characteristic)을 포착하는 압축된 표현(Compact Representation)으로 변환한다. 이미지 전처리(Image Preprocessing)는 일반적으로 인코더 구성(Encoder Configuration)에 따른 크기 조정(Resizing), 자르기(Cropping), 정규화(Normalization)를 포함한다. 대조 사전 학습(Contrastive Pretraining) 과정에서 시각 표현(Visual Representation)은 언어적 지도 신호(Linguistic Supervision)에 반응하여 발전하며, 인코더가 자연어 설명과 연관될 수 있는 특성을 보존하도록 유도한다.

텍스트 인코더(Text Encoder)는 가변 길이 텍스트 시퀀스(Variable-Length Textual Sequence)를 고정 차원 의미 표현(Fixed-Dimensional Semantic Representation)으로 변환한다. 토큰화(Tokenization), 위치 임베딩(Positional Embedding), 트랜스포머 계층(Transformer Layer)은 인코더가 단어 사이의 문맥적 관계(Contextual Relationship)를 포착할 수 있도록 한다. 투영 연산(Projection Operation)은 생성된 언어적 특징(Linguistic Feature)을 공유 다중 양식 임베딩 공간(Shared Multimodal Embedding Space)으로 매핑하여 텍스트 설명과 시각적 관측값 사이의 직접적인 유사도 비교(Similarity Comparison)를 가능하게 한다.

CLIP은 서로 대응하는 이미지-텍스트 쌍(Image-Text Pair)의 배치(Batch)로부터 대조 관계(Contrastive Relationship)를 구성한다. N개의 이미지와 이에 대응하는 N개의 설명이 주어지면, 프레임워크는 가능한 모든 이미지-텍스트 조합(Image-Text Combination)을 포함하는 N×N 유사도 행렬(Similarity Matrix)을 계산한다. 대각선 요소(Diagonal Element)는 일치하는 양성 쌍(Matching Positive Pair)을 나타내며, 비대각선 요소(Off-Diagonal Element)는 음성 후보(Negative Candidate)를 나타낸다. 이러한 구조는 행렬 곱셈(Matrix Multiplication)을 통해 효율적인 교차 양식 판별(Cross-Modal Discrimination)을 가능하게 한다.

유사도 계산(Similarity Computation)은 일반적으로 L2 정규화된 이미지 임베딩(L2-Normalized Image Embedding)과 텍스트 임베딩(Text Embedding)을 사용하여 두 벡터의 내적(Dot Product)이 코사인 유사도(Cosine Similarity)를 나타내도록 한다. 이미지 임베딩 vᵢ와 텍스트 임베딩 tⱼ가 주어지면 유사도 로짓(Similarity Logit)은 Sᵢⱼ = α(vᵢ·tⱼ)로 표현할 수 있다. 여기서 α는 역온도(Inverse Temperature)에 대응하는 학습 가능한 양의 로짓 스케일링 계수(Learnable Positive Logit Scaling Factor)를 나타낸다. 이러한 매개변수(Parameter)는 교차 양식 확률 분포(Cross-Modal Probability Distribution)의 첨예도(Sharpness)를 조절한다.

CLIP은 이미지-텍스트 방향(Image-to-Text)과 텍스트-이미지 방향(Text-to-Image)의 분류 손실(Classification Loss)을 결합하는 대칭적 대조 목적 함수(Symmetric Contrastive Objective)를 사용한다. 각각의 이미지에 대해 모델은 모든 후보 텍스트(Candidate Text) 중에서 대응하는 설명을 식별한다. 마찬가지로 각각의 텍스트는 모든 후보 이미지(Candidate Image) 중에서 대응하는 이미지를 식별해야 한다. 양방향(Both Direction)의 교차 엔트로피 손실(Cross-Entropy Loss)을 평균화함으로써 상호 의미적 정렬(Reciprocal Semantic Alignment)과 공유 임베딩 공간의 일관된 구성(Consistent Organization)을 촉진한다.

대규모 이미지-텍스트 데이터셋(Large-Scale Image-Text Dataset)은 다중 양식 대조 사전 학습(Multimodal Contrastive Pretraining)에 필요한 다양한 의미적 관계(Semantic Relationship)를 제공한다. 초기 CLIP 프레임워크는 공개적으로 접근 가능한 인터넷 자료(Publicly Available Internet Source)에서 수집한 약 4억 개의 이미지-텍스트 쌍(Image-Text Pair)을 사용하여 학습되었다. 자연어 설명(Natural Language Description)은 수많은 시각적 개념을 포괄하는 유연한 지도 신호(Flexible Supervision)를 제공하지만, 잡음이 포함된 캡션(Noisy Caption), 불완전한 설명(Incomplete Description), 데이터셋 편향(Dataset Bias)은 생성되는 표현에 영향을 미칠 수 있다.

제로샷 분류(Zero-Shot Classification)는 추가적인 작업별 학습(Task-Specific Training) 없이 범주(Category)를 인식할 수 있도록 하는 CLIP의 특징적인 기능이다. 후보 클래스 이름(Candidate Class Name)은 특정 객체를 포함하는 사진에 대한 설명과 같은 자연어 프롬프트(Natural Language Prompt)에 통합된다. 텍스트 인코더는 이러한 프롬프트에 대한 임베딩을 생성하며, 이미지 인코더는 시각 임베딩(Visual Embedding)을 생성한다. 이후 시각 임베딩을 후보 텍스트 표현(Candidate Textual Representation)과 비교하여 예측 범주(Predicted Category)를 결정한다.

프롬프트 엔지니어링(Prompt Engineering)은 언어적 표현 방식(Linguistic Formulation)이 텍스트 인코더에서 생성되는 의미 표현(Semantic Representation)에 영향을 미치기 때문에 제로샷 성능(Zero-Shot Performance)에서 중요한 역할을 수행한다. 설명형 템플릿(Descriptive Template)은 시각적 관측값과의 정렬을 향상시키는 문맥 정보(Contextual Information)를 제공할 수 있다. 프롬프트 앙상블(Prompt Ensembling)은 여러 텍스트 표현 방식에서 생성된 표현을 결합함으로써 개별 단어 선택(Individual Wording Choice)에 대한 민감도를 감소시키고 다양한 시각적 도메인(Visual Domain)에서 분류 일관성(Classification Consistency)을 향상시킨다.

교차 양식 검색(Cross-Modal Retrieval)은 CLIP의 또 다른 주요 응용 분야(Major Application)이다. 텍스트-이미지 검색(Text-to-Image Retrieval)은 자연어 질의(Natural Language Query)에 대응하는 시각적 관측값을 식별하며, 이미지-텍스트 검색(Image-to-Text Retrieval)은 시각적 입력(Visual Input)에 관련된 텍스트 설명을 식별한다. 사전에 계산된 임베딩(Precomputed Embedding)은 벡터 데이터베이스(Vector Database) 내부에 인덱싱(Indexing)될 수 있으며, 근사 최근접 이웃 검색 알고리즘(Approximate Nearest-Neighbor Search Algorithm)을 사용하여 검색할 수 있다. 이를 통해 대규모 다중 양식 데이터 집합(Large Multimodal Collection)에 대한 확장 가능한 의미 검색(Scalable Semantic Search)을 지원한다.

실제 CLIP 구현(Practical CLIP Implementation)에서는 이미지 전처리(Image Preprocessing), 텍스트 토큰화(Text Tokenization), 임베딩 정규화(Embedding Normalization), 유사도 행렬 구성(Similarity Matrix Construction), 대칭적 손실 계산(Symmetric Loss Computation)이 상호 연계되어 수행되어야 한다. 두 인코더 분기(Encoder Branch)는 사전 학습 과정에서 공동으로 최적화되며, 하위 응용 분야(Downstream Application)에서는 동결된 인코더(Frozen Encoder) 또는 작업별 적응(Task-Specific Adaptation)을 활용할 수 있다. 분산 학습(Distributed Training)은 음성 후보 집합(Negative Candidate Collection)을 확장할 수 있지만, 통신 오버헤드(Communication Overhead)와 거짓 음성 관계(False Negative Relationship)를 신중하게 관리해야 한다.

CLIP은 광범위한 기능에도 불구하고 조합적 추론(Compositional Reasoning), 공간적 관계(Spatial Relationship), 세밀한 인식(Fine-Grained Recognition), 데이터셋 편향(Dataset Bias), 언어적 표현 방식에 대한 민감도(Sensitivity to Linguistic Formulation)와 관련된 한계를 가진다. 평가(Evaluation)는 제로샷 분류(Zero-Shot Classification), 교차 양식 검색(Cross-Modal Retrieval), 강건성 테스트(Robustness Testing), 하위 작업 전이 성능(Downstream Transfer Performance)을 결합해야 한다. 다중 양식 대조 학습(Multimodal Contrastive Learning)은 비전-언어 모델(Vision-Language Model), 다중 양식 검색 시스템(Multimodal Retrieval System), 인지(Perception)와 언어적 이해(Linguistic Understanding)를 연결하는 통합 인공지능 아키텍처(Integrated Artificial Intelligence Architecture)의 기반을 확립한다.
