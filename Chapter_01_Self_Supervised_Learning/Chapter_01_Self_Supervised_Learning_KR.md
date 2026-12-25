**Volume 12. Self Supervised and Semi Supervised Learning**

# 01. Self Supervised Learning

## 01.00 What is SSL

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

자기지도학습(Self-Supervised Learning, SSL)은 자기지도 학습 단계에서 사람이 직접 주석을 부여한 레이블(Manually Annotated Labels) 없이 데이터로부터 의미 있는 표현(Representation)을 학습하는 기계학습 패러다임(Machine Learning Paradigm)이다. 외부 감독(External Supervision)에 의존하는 대신, SSL은 데이터에 내재된 구조(Structure), 관계(Relationship), 통계적 특성(Statistical Properties)으로부터 직접 학습 신호(Learning Signal)를 구성한다. 이러한 접근 방식은 인공지능 시스템이 대규모 비레이블 정보(Unlabeled Information)를 활용할 수 있도록 한다.

SSL의 기본 원리(Fundamental Principle)는 원시 데이터(Raw Data)에 명시적인 학습 목표(Learning Objective)로 변환할 수 있는 암묵적 정보(Implicit Information)가 포함되어 있다는 것이다. 이미지(Image)에는 공간적 관계(Spatial Relationship)가, 텍스트(Text)에는 언어적 의존성(Linguistic Dependency)이, 시계열 신호(Time-Series Signal)에는 시간적 패턴(Temporal Pattern)이 포함되어 있다. 이러한 관계를 발견하도록 학습 과제를 설계함으로써 SSL은 신경망(Neural Network)이 입력 데이터의 근본적인 구조와 구성에 관한 유용한 지식을 획득하도록 유도한다.

입력 샘플(Input Sample)과 사전에 정의된 목표 레이블(Target Label)의 쌍을 요구하는 기존 지도학습(Supervised Learning)과 달리, SSL은 데이터 자체로부터 학습 목표값(Training Target)을 자동으로 도출한다. 예를 들어, 모델은 문장에서 누락된 단어를 예측하거나 이미지의 숨겨진 영역을 복원하거나 동일한 관측값(Observation)에 적용된 서로 다른 변환(Transformation) 사이의 관계를 식별할 수 있다. 이렇게 자동으로 생성된 목표값은 대규모 인간 주석(Human Annotation) 없이도 감독 신호(Supervisory Signal)를 제공한다.

SSL은 일반적으로 비지도학습(Unsupervised Learning)의 특수한 형태로 간주되지만, 최적화 과정(Optimization Process)은 종종 지도학습과 유사하다. 전통적인 비지도학습은 명시적인 목표 변수(Target Variable) 없이 군집(Cluster), 분포(Distribution), 잠재 구조(Latent Structure)를 발견하는 데 중점을 둔다. 반면 SSL은 의도적으로 구성된 예측 목표(Prediction Objective)를 도입하여 신경망이 명확하게 정의된 손실 함수(Loss Function)와 경사 기반 최적화(Gradient-Based Optimization)를 통해 표현을 학습하도록 한다.

SSL의 핵심 메커니즘(Core Mechanism)은 비레이블 데이터(Unlabeled Data)로부터 의미 있는 정보를 추출하도록 설계된 보조 학습 문제(Auxiliary Learning Problem)인 사전 과제(Pretext Task)이다. 사전 과제에는 누락된 정보 예측(Prediction), 손상된 입력 복원(Reconstruction), 공간적 배열(Spatial Arrangement) 식별, 시간적 관계(Temporal Relationship) 추정 등이 포함될 수 있다. 주요 목적은 반드시 보조 문제 자체를 해결하는 것이 아니라 다양한 하위 응용 과제(Downstream Application)에서 지속적으로 활용할 수 있는 표현을 개발하는 것이다.

표현학습(Representation Learning)은 SSL의 이론적 기반(Theoretical Foundation)을 제공한다. 학습 과정에서 인코더(Encoder)는 고차원 관측값(High-Dimensional Observation)을 원본 데이터의 주요 특성을 포착하는 잠재 표현(Latent Representation)으로 변환한다. 효과적인 표현은 의미적 정보(Semantic Information)를 보존하면서 관련성이 낮은 변화에 대한 민감도(Sensitivity)를 감소시킨다. 이러한 표현은 이후 분류(Classification), 회귀(Regression), 검색(Retrieval), 탐지(Detection), 분할(Segmentation) 및 기타 기계학습 과제를 지원하는 데 활용될 수 있다.

예측형 자기지도학습(Predictive SSL)은 이용 가능한 문맥 정보(Contextual Information)로부터 알려지지 않았거나 관측되지 않은 정보를 추정하는 방식으로 학습하는 데 중점을 둔다. 언어 모델(Language Model)은 앞선 텍스트로부터 후속 토큰(Subsequent Token)을 예측할 수 있으며, 시계열 모델(Time-Series Model)은 과거 측정값(Historical Measurement)을 기반으로 미래 관측값(Future Observation)을 추정할 수 있다. 반복적인 예측을 통해 신경망은 데이터 생성 과정(Data-Generating Process)의 의존성, 문맥적 관계 및 통계적 규칙성(Statistical Regularity)을 학습한다.

생성형 자기지도학습(Generative SSL)은 부분적이거나 압축되거나 손상된 관측값을 기반으로 데이터를 복원하거나 생성하도록 모델을 유도한다. 마스크 언어 모델링(Masked Language Modeling)과 마스크 이미지 모델링(Masked Image Modeling)은 이러한 전략의 대표적인 사례이다. 누락된 정보를 복원하는 과정에서 모델은 문맥적 의존성(Contextual Dependency)과 구조적 특성(Structural Characteristics)을 학습한다. 그러나 성공적인 복원 자체가 학습된 표현이 하위 과제에 최적화되어 있음을 반드시 보장하는 것은 아니다.

공동 임베딩 자기지도학습(Joint-Embedding SSL)은 여러 관측값 또는 동일한 관측값에 대한 변환된 뷰(Transformed View) 사이의 관계를 설정함으로써 표현을 학습한다. 이러한 방법은 원시 입력(Raw Input)을 직접 복원하는 대신 학습된 임베딩 공간(Embedding Space)에서 작동한다. 대조학습(Contrastive Learning), 교사-학생 아키텍처(Teacher-Student Architecture), 음성 샘플 없는 학습 방법(Negative-Free Learning Method)은 자명한 해(Trivial Solution)를 방지하면서 표현 일관성(Representation Consistency)을 향상하기 위한 서로 다른 메커니즘을 구현한다.

데이터 증강(Data Augmentation)은 원본 관측값의 대체 뷰(Alternative View)를 생성함으로써 다양한 SSL 프레임워크(Framework)에서 중요한 역할을 수행한다. 이미지 자르기(Image Cropping), 색상 변환(Color Transformation), 신호 교란(Signal Perturbation), 텍스트 마스킹(Text Masking)은 추가적인 주석 없이 다양한 학습 샘플을 생성할 수 있다. 신중하게 선택된 변환은 관측값 사이의 의미 있는 차이를 인식하는 데 필요한 정보를 보존하면서 관련성이 낮은 변화에 대한 불변성(Invariance)을 학습하도록 모델을 유도한다.

SSL의 중요한 도전 과제(Challenge)는 모델이 서로 다른 입력에 대해 동일하거나 거의 동일한 임베딩을 생성하는 표현 붕괴(Representation Collapse) 현상이다. 이러한 표현은 특정 일관성 목표(Consistency Objective)를 충족할 수 있지만 유용한 정보를 거의 포함하지 않는다. 현대적인 SSL 방법은 음성 샘플(Negative Sample), 비대칭 아키텍처(Asymmetric Architecture), 경사 중단 연산(Stop-Gradient Operation), 분산 제약(Variance Constraint), 공분산 정규화(Covariance Regularization), 신중하게 설계된 최적화 절차(Optimization Procedure)를 통해 이러한 문제를 해결한다.

컴퓨터 비전(Computer Vision, CV)에서 SSL은 모델이 대규모 비레이블 이미지와 비디오 데이터로부터 시각적 표현(Visual Representation)을 학습할 수 있도록 한다. 모델은 적절하게 설계된 학습 목표를 통해 질감(Texture), 형태(Shape), 객체(Object), 공간적 배열 및 시간적 연속성(Temporal Continuity)에 관한 정보를 획득할 수 있다. 이렇게 학습된 시각 인코더(Visual Encoder)는 비교적 제한된 레이블 데이터셋(Labeled Dataset)을 활용하여 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation), 산업 검사(Industrial Inspection), 로봇 인지(Robotic Perception)에 적용될 수 있다.

자연어 처리(Natural Language Processing, NLP)에서 SSL은 대규모 언어 모델(Large Language Model, LLM)을 학습하기 위한 핵심 메커니즘을 제공한다. 자기회귀 언어 모델링(Autoregressive Language Modeling)은 후속 토큰으로부터 예측 목표값을 도출하는 반면, 마스크 언어 모델링은 주변 문맥(Surrounding Context)으로부터 숨겨진 토큰을 복원하도록 모델에 요구한다. 이러한 학습 목표는 신경망이 문법적 구조(Grammatical Structure), 의미적 관계(Semantic Relationship), 문맥적 의존성을 포함하는 언어의 통계적 지식(Statistical Knowledge)을 획득하도록 한다.

SSL은 시계열 분석(Time-Series Analysis), 음성 처리(Speech Processing), 물리 지능 시스템(Physical Intelligence System)에서도 중요한 기회를 제공한다. 산업용 센서(Industrial Sensor), 로봇 플랫폼(Robotic Platform), 자율주행 차량(Autonomous Vehicle)은 수동으로 주석을 부여하기에 많은 비용이 소요되는 관측 데이터를 지속적으로 생성한다. SSL은 시간적 의존성(Temporal Dependency), 센서 간 관계(Cross-Sensor Relationship), 환경적 규칙성(Environmental Regularity)을 학습함으로써 예지 정비(Predictive Maintenance), 이상 탐지(Anomaly Detection), 인지(Perception), 자율주행(Autonomous Navigation)에 활용할 수 있는 재사용 가능한 표현(Reusable Representation)을 구축한다.

SSL의 실질적인 가치(Practical Value)는 사전학습(Pretraining) 및 전이학습(Transfer Learning)과 밀접하게 관련되어 있다. 모델은 먼저 대규모 비레이블 데이터를 활용하여 사전학습을 수행한 후 특정 하위 과제(Downstream Task)에 적응한다. 적응(Adaptation) 과정에는 경량 예측 헤드(Lightweight Prediction Head)의 학습, 전체 신경망의 미세조정(Fine-Tuning), 선택된 매개변수(Selected Parameter)의 갱신 등이 포함될 수 있다. 범용 표현 획득(General Representation Acquisition)과 과제별 적응(Task-Specific Adaptation)을 분리하는 이러한 접근 방식은 레이블 효율성(Label Efficiency)을 향상할 수 있다.

다양한 장점에도 불구하고 SSL은 신중한 데이터 준비(Data Preparation), 학습 목표 설계(Objective Design), 컴퓨팅 자원(Computational Resources), 하위 과제 평가(Downstream Evaluation)의 필요성을 제거하지 않는다. 부적절하게 선택된 사전 과제는 지름길 학습(Shortcut Learning)을 유발할 수 있으며, 편향된 학습 데이터셋(Biased Training Dataset)은 편향된 표현(Biased Representation)을 생성할 수 있다. 따라서 SSL은 확장 가능한 표현학습(Scalable Representation Learning)을 위한 강력하지만 일정한 조건이 수반되는 접근 방식이며, 현대적인 기반 모델(Foundation Model)과 데이터 효율적 인공지능 시스템(Data-Efficient AI System)을 구축하기 위한 필수적인 기반을 형성한다.

## 01.01 Pretext Tasks

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

사전 과제(Pretext Task)는 신경망(Neural Network)이 비레이블 데이터(Unlabeled Data)로부터 의미 있는 표현(Representation)을 획득할 수 있도록 설계된 보조 학습 문제(Auxiliary Learning Problem)이다. 이러한 과제는 사람이 직접 주석을 부여한 목표값(Manually Annotated Target)에 의존하는 대신, 이용 가능한 관측값(Observation)의 내재적 특성(Intrinsic Property)을 활용하여 감독 신호(Supervisory Signal)를 생성한다. 주요 목적은 모델이 후속 하위 응용 과제(Downstream Application)를 지원할 수 있는 근본적인 패턴(Pattern), 문맥적 의존성(Contextual Dependency), 의미적 관계(Semantic Relationship)를 발견하도록 유도하는 것이다.

사전 과제의 기본 메커니즘(Fundamental Mechanism)은 원본 관측값(Original Observation)을 입력-목표 관계(Input-Target Relationship)로 변환하는 것이다. 이용 가능한 정보의 일부를 제거하거나 수정하거나 재배열하거나 은폐할 수 있으며, 원본 정보는 이에 대응하는 학습 목표값(Training Target)을 제공한다. 예측값(Prediction)과 자동으로 생성된 목표값(Automatically Generated Target) 사이의 차이(Discrepancy)를 최소화함으로써 신경망은 데이터의 유용한 특성을 포착하는 내부 표현(Internal Representation)을 점진적으로 개발한다.

사전 과제의 효과성(Effectiveness)은 하위 응용 과제에서 요구하는 지식과의 관련성에 따라 결정된다. 지나치게 단순한 과제는 모델이 피상적인 통계적 패턴(Superficial Statistical Pattern)을 활용하도록 유도할 수 있는 반면, 지나치게 어려운 과제는 최적화 문제(Optimization Challenge)를 유발할 수 있다. 적절하게 설계된 과제는 모델이 전이 가능한 지식(Transferable Knowledge)을 거의 제공하지 않는 지름길(Shortcut)에 의존하는 대신 의미 있는 구조적 정보(Structural Information) 또는 문맥적 정보(Contextual Information)를 이해하도록 요구한다.

이미지 기반 사전 과제(Image-Based Pretext Task)는 시각 데이터(Visual Data)의 공간적, 구조적, 의미적 특성을 활용한다. 일반적인 접근 방식에는 이미지 회전 예측(Image Rotation Prediction), 공간적 배열 예측(Spatial Arrangement Prediction), 색상 복원(Colorization), 이미지 인페인팅(Image Inpainting), 마스크 이미지 복원(Masked Image Reconstruction)이 포함된다. 이러한 과제는 개별 이미지의 의미적 내용(Semantic Content)을 설명하는 명시적 주석(Explicit Annotation) 없이 시각 인코더(Visual Encoder)가 픽셀(Pixel), 질감(Texture), 형태(Shape), 객체(Object) 사이의 관계를 학습하도록 유도한다.

회전 예측(Rotation Prediction)은 사전에 정의된 회전 각도(Rotation Angle)를 사용하여 이미지를 변환하고 모델이 적용된 변환(Transformation)을 예측하는 대표적인 이미지 사전 과제이다. 회전 각도는 자동으로 생성된 분류 레이블(Classification Label)로 사용된다. 이러한 과제를 효과적으로 수행하기 위해 신경망은 객체 방향(Object Orientation), 기하학적 구조(Geometric Structure), 공간적 관계(Spatial Relationship)를 학습할 수 있다. 그러나 인위적인 이미지 경계(Image Boundary)와 보간 왜곡(Interpolation Artifact)은 바람직하지 않은 지름길 학습(Shortcut Learning)을 유발할 수 있다.

공간적 배열 예측(Spatial Arrangement Prediction)은 모델이 이미지 패치(Image Patch)의 상대적 위치(Relative Position)를 식별하거나 원래의 배열을 복원하도록 요구한다. 직소 퍼즐 학습(Jigsaw Puzzle Learning)에서는 이미지를 여러 영역으로 분할한 후 무작위로 섞는다. 올바른 배열을 복원하는 과정은 신경망이 공간적 연속성(Spatial Continuity), 객체 경계(Object Boundary), 문맥적 관계(Contextual Relationship)를 인식하도록 유도한다. 저수준 경계 정보(Low-Level Boundary Information)를 편법으로 활용하는 것을 방지하기 위해서는 신중한 전처리(Preprocessing)가 필요하다.

이미지 색상 복원(Image Colorization)과 인페인팅(Inpainting)은 자기지도학습(Self-Supervised Learning)을 복원 문제(Reconstruction Problem)로 정식화한다. 색상 복원은 모델이 회색조 이미지(Grayscale Image)로부터 누락된 색상 정보(Color Information)를 추정하도록 요구하는 반면, 인페인팅은 은폐된 이미지 영역(Concealed Image Region)을 복원하도록 요구한다. 타당한 복원(Plausible Reconstruction)은 종종 가시적 구조(Visible Structure)와 누락된 시각 정보(Missing Visual Information) 사이의 관계를 이해해야 하므로, 이러한 과제는 문맥적 지식(Contextual Knowledge)과 의미적 지식(Semantic Knowledge)의 획득을 촉진한다.

마스크 이미지 모델링(Masked Image Modeling)은 선택된 이미지 패치를 은폐하고 모델이 원본 내용(Original Content) 또는 잠재 표현(Latent Representation)을 복원하도록 학습함으로써 복원 기반 사전 과제(Reconstruction-Based Pretext Task)를 확장한다. 트랜스포머 기반 아키텍처(Transformer-Based Architecture)는 가시적 패치(Visible Patch)를 처리하고 문맥적 관계를 통해 누락된 영역에 관한 정보를 추론할 수 있다. 마스킹 비율(Masking Ratio), 복원 목표값(Reconstruction Target), 인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 표현 품질(Representation Quality)과 계산 효율성(Computational Efficiency)에 상당한 영향을 미친다.

텍스트 기반 사전 과제(Text-Based Pretext Task)는 자연적으로 발생하는 텍스트에 포함된 언어적 구조(Linguistic Structure)와 문맥적 의존성을 활용한다. 언어는 순서가 있는 토큰 시퀀스(Token Sequence)로 구성되므로 감독 목표값(Supervisory Target)을 원본 시퀀스로부터 직접 도출할 수 있다. 대표적인 접근 방식에는 마스크 언어 모델링(Masked Language Modeling), 다음 토큰 예측(Next-Token Prediction), 문장 순서 예측(Sentence Ordering), 손상된 텍스트 복원(Text Corruption Recovery)이 포함된다. 이러한 학습 목표는 문맥적 및 의미적 언어 표현(Language Representation)을 학습하기 위한 기반을 제공한다.

마스크 언어 모델링(Masked Language Modeling)은 텍스트 시퀀스 내의 토큰(Token)을 무작위로 선택하고 신경망에 입력하기 전에 해당 토큰을 은폐하거나 수정한다. 원본 토큰(Original Token)은 자동으로 생성된 예측 목표값(Prediction Target)을 제공한다. 모델은 주변 문맥(Surrounding Context)으로부터 누락된 토큰을 복원함으로써 문법적 구조(Grammatical Structure), 의미적 연관성(Semantic Association), 문맥적 의존성을 학습한다. 이러한 학습 목표는 인코더 기반 언어 모델(Encoder-Based Language Model)에서 양방향 문맥 표현학습(Bidirectional Contextual Representation Learning)을 지원한다.

다음 토큰 예측(Next-Token Prediction)은 모델이 이전에 관측된 토큰으로부터 후속 토큰(Subsequent Token)을 예측하도록 요구함으로써 사전 과제를 구성한다. 원본 텍스트 시퀀스는 추가적인 주석 없이 필요한 목표값을 제공한다. 자기회귀 언어 모델(Autoregressive Language Model)은 이러한 메커니즘을 활용하여 순차적 의존성(Sequential Dependency)과 조건부 확률분포(Conditional Probability Distribution)를 학습한다. 다양한 언어적 문맥(Linguistic Context)에 반복적으로 노출되는 과정은 모델이 점차 정교한 언어 표현을 획득할 수 있도록 한다.

문장 순서 예측(Sentence Ordering)과 손상된 텍스트 복원(Text Corruption Recovery)은 사전 과제 학습(Pretext Learning)을 개별 토큰 예측(Individual Token Prediction) 이상의 영역으로 확장한다. 문장 순서 예측은 모델이 재배열된 문장 사이의 일관된 관계(Coherent Relationship)를 식별하도록 요구하는 반면, 손상된 텍스트 복원은 수정된 시퀀스로부터 원본 텍스트를 복원하는 과정을 포함한다. 이러한 학습 목표는 담화 구조(Discourse Structure), 문맥적 일관성(Contextual Consistency), 서로 다른 추상화 수준(Level of Abstraction)에 존재하는 언어적 단위(Linguistic Unit) 사이의 관계를 학습하도록 유도할 수 있다.

사전 과제를 코드(Code)로 구현하려면 데이터 로딩(Data Loading), 변환(Transformation), 목표값 생성(Target Generation), 모델 아키텍처(Model Architecture), 손실 계산(Loss Computation), 매개변수 최적화(Parameter Optimization)를 통합하는 구조화된 파이프라인(Structured Pipeline)이 필요하다. 파이토치(PyTorch)와 텐서플로(TensorFlow) 같은 프레임워크(Framework)는 동적 변환(Dynamic Transformation)과 자동 생성 목표값을 구성하기 위한 메커니즘을 제공한다. 학습 과정에서 변환을 적용하면 수정된 모든 관측값을 별도로 저장하지 않고도 샘플 다양성(Sample Diversity)을 증가시킬 수 있다.

이미지 회전 구현(Image Rotation Implementation)에서는 데이터셋 로더(Dataset Loader)가 원본 이미지를 불러오고 사전에 정의된 회전 각도를 무작위로 선택한다. 변환된 이미지(Transformed Image)는 모델 입력(Model Input)이 되며, 이에 대응하는 회전 범주(Rotation Category)는 목표 레이블(Target Label)이 된다. 합성곱 신경망(Convolutional Neural Network, CNN) 또는 비전 트랜스포머(Vision Transformer, ViT)는 시각적 특징(Visual Feature)을 추출하고, 분류 헤드(Classification Head)는 회전 범주를 예측한다. 교차 엔트로피 손실(Cross-Entropy Loss)은 신경망 매개변수를 갱신하기 위한 최적화 신호(Optimization Signal)를 제공한다.

텍스트 마스킹 구현(Text Masking Implementation)에서는 원시 문서(Raw Document)를 수치 시퀀스(Numerical Sequence)로 토큰화(Tokenization)하고 선택된 토큰 위치(Token Position)를 은폐하거나 수정한다. 원본 토큰 식별자(Original Token Identifier)는 예측 목표값으로 유지되며, 선택되지 않은 위치는 손실 계산에서 제외할 수 있다. 트랜스포머 인코더(Transformer Encoder)는 손상된 시퀀스(Corrupted Sequence)를 처리하고 예측 헤드(Prediction Head)는 누락된 토큰을 추정한다. 학습 과정은 선택된 위치에 대한 교차 엔트로피 손실을 통해 모델을 최적화한다.

사전 과제 성능(Pretext Task Performance)을 평가하려면 보조 과제 정확도(Auxiliary Task Accuracy)와 하위 과제 표현 품질(Downstream Representation Quality)을 구분해야 한다. 사전 과제의 학습 목표에서 우수한 성능을 보이는 모델이 반드시 전이 가능한 특징(Transferable Feature)을 생성하는 것은 아니다. 선형 탐색 평가(Linear Probing), 미세조정(Fine-Tuning), 제한된 레이블 데이터 조건에서의 성능 비교는 더욱 의미 있는 평가(Assessment)를 제공한다. 궁극적으로 사전 과제 설계(Pretext Task Design)는 비레이블 데이터의 내재적 구조(Intrinsic Structure)와 표현학습(Representation Learning)의 실질적인 요구사항(Practical Requirement)을 연결하는 역할을 수행한다.

## 01.02 Representation Learning View

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

표현학습(Representation Learning)의 관점에서 자기지도학습(Self-Supervised Learning, SSL)은 사람이 직접 주석을 부여한 레이블(Manually Annotated Label)에 의존하지 않고 원시 관측값(Raw Observation)을 정보성이 높고 구조화되며 전이 가능한 특징 표현(Transferable Feature Representation)으로 변환하는 메커니즘이다. SSL은 사전에 정의된 예측 문제(Prediction Problem)를 해결하는 데에만 집중하는 대신, 다양한 하위 기계학습 과제(Downstream Machine Learning Task)를 지원할 수 있는 데이터의 근본적인 특성에 관한 재사용 가능한 지식(Reusable Knowledge)을 획득하고자 한다.

표현학습은 복잡한 고차원 관측값(High-Dimensional Observation)으로부터 어떤 정보를 추출해야 하는지를 결정하는 근본적인 문제를 다룬다. 원시 이미지(Raw Image), 텍스트 시퀀스(Text Sequence), 오디오 기록(Audio Recording), 센서 측정값(Sensor Measurement)에는 종종 중복 정보(Redundant Information)와 관련성이 낮은 변화(Irrelevant Variation)가 포함되어 있다. 효과적인 표현은 의미 있는 특성을 보존하면서 후속 예측(Prediction), 비교(Comparison), 의사결정(Decision-Making)을 용이하게 하는 형태로 정보를 구성한다.

일반적인 자기지도 표현학습 아키텍처(Self-Supervised Representation Learning Architecture)는 인코더(Encoder)와 하나 이상의 보조 학습 구성요소(Auxiliary Learning Component)로 구성된다. 인코더는 입력 관측값(Input Observation)을 잠재 특징 벡터(Latent Feature Vector)로 변환하는 반면, 예측 헤드(Prediction Head), 투영 헤드(Projection Head), 디코더(Decoder)는 특정 학습 목표(Training Objective)를 구현한다. 최적화(Optimization) 과정에서 보조 구성요소는 인코더가 원본 관측값에 대한 유용한 표현을 개발하도록 유도하는 학습 신호(Learning Signal)를 생성한다.

SSL을 통해 구축된 잠재 공간(Latent Space)은 관측값 사이의 관계를 기하학적으로 표현할 수 있는 수학적 환경(Mathematical Environment)을 제공한다. 학습 목표에 따라 의미적으로 관련된 샘플(Semantically Related Sample)은 인접한 영역에 위치할 수 있으며, 서로 다른 특성을 가진 관측값은 분리될 수 있다. 이러한 공간의 구성(Organization)은 유사도 측정(Similarity Measurement), 정보 검색(Information Retrieval), 분류(Classification), 군집화(Clustering), 전이학습(Transfer Learning)의 효과성에 영향을 미친다.

자기지도 표현학습의 핵심 원리(Core Principle)는 과제별 지식(Task-Specific Knowledge)과 일반화 가능한 지식(Generalizable Knowledge)을 구분하는 것이다. 기존 지도학습(Supervised Learning)은 일반적으로 사전에 정의된 목표 범주(Target Category)에 맞추어 특징을 최적화한다. 반면 SSL은 데이터 자체로부터 학습 목표를 도출함으로써 특정 레이블링 체계(Labeling Scheme)를 넘어서는 특성을 학습할 기회를 제공한다. 그러나 일반화 가능성(Generalizability)은 선택된 학습 목표와 학습 데이터 분포(Training Distribution)에 크게 의존한다.

불변성(Invariance)은 효과적인 표현이 갖추어야 하는 중요한 특성이다. 원본 입력(Original Input)이 변화하더라도 표현의 관련 특성이 일관되게 유지되는 경우, 해당 표현은 그 변환(Transformation)에 대해 불변성을 가진다. 예를 들어, 이미지 표현(Image Representation)은 조명(Illumination)이나 관측 시점(Viewpoint)이 적절한 범위에서 변화하더라도 객체 정체성(Object Identity)을 보존할 수 있다. 자기지도 학습 목표는 이러한 변환을 활용하여 의도된 하위 응용 과제와 관련성이 낮은 변화에 대한 안정성(Stability)을 향상한다.

등변성(Equivariance)은 입력 변환(Input Transformation)과 이에 대응하는 표현 변화(Representation Change) 사이의 예측 가능한 관계를 보존함으로써 불변성을 보완한다. 로봇공학(Robotics)과 공간 인지(Spatial Perception)에서는 위치(Position), 방향(Orientation), 움직임(Motion)에 관한 정보가 제거되지 않고 접근 가능한 상태로 유지되어야 하는 경우가 많다. 따라서 효과적인 SSL은 관련성이 낮은 교란(Disturbance)에 대한 불변성과 필수적인 기하학적, 시간적, 물리적 정보를 전달하는 의미 있는 변환에 대한 민감도(Sensitivity) 사이의 균형을 요구한다.

예측형 표현학습(Predictive Representation Learning)은 모델이 알려지지 않은 관측값(Unknown Observation)을 추정하는 데 유용한 정보를 인코딩(Encoding)하도록 유도한다. 미래 측정값(Future Measurement), 누락된 토큰(Missing Token), 은폐된 이미지 영역(Concealed Image Region)을 예측함으로써 신경망은 이용 가능한 문맥(Context) 내부의 의존성(Dependency)을 학습한다. 그 결과로 생성된 표현은 통계적 규칙성(Statistical Regularity)과 구조적 관계(Structural Relationship)를 포착할 수 있지만, 예측 정확도(Predictive Accuracy)만으로 모든 관련 의미적 정보(Semantic Information)가 보존되었음을 보장할 수는 없다.

생성형 표현학습(Generative Representation Learning)은 복원 목표(Reconstruction Objective) 또는 생성 목표(Generation Objective)를 활용하여 정보성이 높은 특징(Informative Feature)의 추출을 유도한다. 인코더는 관측값을 잠재 표현(Latent Representation)으로 압축하고, 디코더는 원본 데이터에서 선택된 특성을 복원하고자 한다. 복원 목표값(Reconstruction Target)의 선택은 학습 과정에서 어떤 정보가 강조되는지를 결정한다. 픽셀 수준 복원(Pixel-Level Reconstruction)은 세밀한 시각적 정보를 보존할 수 있는 반면, 잠재 표현 복원(Latent Reconstruction)은 더욱 추상적인 특징(Abstract Feature)을 강조할 수 있다.

공동 임베딩 접근 방식(Joint-Embedding Approach)은 원시 입력(Raw Input)을 직접 복원하는 대신 인코딩된 관측값(Encoded Observation)을 비교함으로써 표현을 학습한다. 동일한 관측값에 대한 서로 다른 뷰(View)가 일관된 임베딩(Consistent Embedding)을 생성하도록 유도할 수 있으며, 추가적인 메커니즘은 서로 다른 샘플 사이의 다양성(Diversity)을 유지한다. 대조학습(Contrastive Learning)과 비대조학습(Non-Contrastive Learning)은 이러한 원리를 서로 다른 방식으로 구현하며, 명시적 의미 레이블(Explicit Semantic Label) 없이 의미 있는 표현 공간(Representation Space)을 구축하기 위한 대안적 전략을 제공한다.

표현 붕괴(Representation Collapse)는 인코더가 다양한 관측값을 동일하거나 충분히 구별되지 않는 특징 벡터(Feature Vector)로 매핑(Mapping)할 때 발생한다. 이러한 해(Solution)는 유용한 정보를 소실시키면서도 특정 자기지도 일관성 목표(Self-Supervised Consistency Objective)를 충족할 수 있다. 표현 붕괴를 방지하려면 적절한 아키텍처 제약(Architectural Constraint), 손실 함수(Loss Function), 최적화 메커니즘(Optimization Mechanism)이 필요하다. 음성 샘플(Negative Sample), 분산 보존(Variance Preservation), 공분산 정규화(Covariance Regularization), 비대칭 교사-학생 설계(Asymmetric Teacher-Student Design)는 대표적인 해결 접근 방식이다.

학습된 표현의 정보량(Information Content)은 차원성(Dimensionality), 중복성(Redundancy), 관련성이 높은 차이를 보존하는 능력과 밀접하게 관련되어 있다. 지나치게 압축된 표현(Compressed Representation)은 중요한 특성을 제거할 수 있는 반면, 불필요하게 큰 표현은 잡음(Noise)과 중복 정보를 유지할 수 있다. 효과적인 SSL은 데이터의 복잡성(Data Complexity)과 하위 과제의 요구사항(Downstream Task Requirement)에 따라 압축성(Compactness)과 표현력(Expressiveness) 사이의 적절한 균형을 추구한다.

표현 품질(Representation Quality)은 일반적으로 선형 탐색 평가(Linear Probing), 미세조정(Fine-Tuning), 최근접 이웃 분류(Nearest-Neighbor Classification), 검색 실험(Retrieval Experiment)을 통해 평가된다. 선형 탐색 평가는 단순한 선형 예측 헤드(Linear Prediction Head)를 사용하여 고정된 표현(Frozen Representation)으로부터 유용한 정보를 추출할 수 있는지를 측정한다. 미세조정은 사전학습된 특징(Pretrained Feature)의 적응성(Adaptability)을 평가하며, 검색 및 유사도 기반 평가(Similarity-Based Assessment)는 학습된 임베딩 공간(Embedding Space)의 기하학적 구성(Geometric Organization)을 분석한다.

전이학습(Transfer Learning)은 범용 특징 획득(General Feature Acquisition)과 과제별 적응(Task-Specific Adaptation)을 분리함으로써 자기지도 표현의 실질적인 중요성을 보여준다. 사전학습된 인코더(Pretrained Encoder)는 여러 응용 분야에서 재사용될 수 있으며, 이를 통해 개별 과제에 필요한 레이블 데이터(Labeled Data)의 양을 줄일 수 있다. 그러나 성공적인 전이(Successful Transfer)는 사전학습 데이터(Pretraining Data), 학습된 불변성(Learned Invariance), 하위 과제 목표(Downstream Objective), 목표 운영 환경(Target Operating Environment)의 특성 사이의 호환성(Compatibility)에 따라 결정된다.

멀티모달 시스템(Multimodal System)에서 자기지도 표현학습은 이미지(Image), 언어(Language), 오디오(Audio), 센서 측정값(Sensor Measurement)을 포함하는 이질적인 정보원(Heterogeneous Information Source) 사이의 관계를 구축할 수 있다. 공유 임베딩 공간(Shared Embedding Space)과 교차 모달 예측 목표(Cross-Modal Prediction Objective)는 모델이 상호 보완적인 관측값(Complementary Observation)을 연관시킬 수 있도록 한다. 이러한 능력은 점차 복잡해지는 인공지능 시스템에서 멀티모달 검색(Multimodal Retrieval), 센서 융합(Sensor Fusion), 문맥적 추론(Contextual Reasoning), 통합 인지(Integrated Perception)를 지원한다.

궁극적으로 표현학습 관점(Representation Learning Perspective)은 SSL을 대규모 비레이블 데이터로부터 재사용 가능한 지식을 획득하기 위한 범용 방법론(General Methodology)으로 정립한다. 그 효과성은 데이터 품질(Data Quality), 인코더 아키텍처(Encoder Architecture), 학습 목표(Learning Objective), 최적화 전략(Optimization Strategy), 평가 절차(Evaluation Procedure) 사이의 상호작용(Interaction)에 따라 결정된다. 정보성이 높고 전이 가능한 표현을 우선시함으로써 SSL은 데이터 효율적 학습(Data-Efficient Learning), 기반 모델(Foundation Model), 적응형 지능 시스템(Adaptable Intelligent System)을 구축하기 위한 필수적인 기반을 제공한다.

## 01.03 Predictive SSL

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

예측형 자기지도학습(Predictive Self-Supervised Learning, Predictive SSL)은 모델이 이용 가능한 관측값(Observation)으로부터 알려지지 않았거나 은폐되었거나 미래에 발생할 정보를 예측함으로써 의미 있는 표현(Representation)을 획득하는 학습 패러다임(Learning Paradigm)이다. 외부에서 주석을 부여한 레이블(Externally Annotated Label)에 의존하는 대신, 예측형 SSL은 데이터에 내재된 관계(Intrinsic Relationship)로부터 감독 목표값(Supervisory Target)을 직접 도출한다. 이러한 접근 방식은 신경망(Neural Network)이 문맥적 의존성(Contextual Dependency)과 근본적인 통계적 규칙성(Statistical Regularity)을 발견하도록 유도한다.

예측형 SSL의 기본 원리(Fundamental Principle)는 자연적, 언어적 또는 물리적 과정(Physical Process)에 의해 생성된 관측값이 일반적으로 예측 가능한 관계(Predictable Relationship)를 나타낸다는 것이다. 순차적 측정값(Sequential Measurement)에는 시간적 의존성(Temporal Dependency)이, 이미지에는 공간적 의존성(Spatial Dependency)이, 언어에는 문맥적 의존성이 포함되어 있다. 접근 가능한 문맥(Accessible Context)으로부터 관측되지 않은 정보를 추정하는 방법을 학습함으로써 모델은 이러한 과정의 중요한 특성을 포착하는 내부 표현(Internal Representation)을 개발한다.

일반적인 예측형 SSL 아키텍처(Predictive SSL Architecture)는 인코더(Encoder), 예측 모듈(Prediction Module), 목적 함수(Objective Function)로 구성된다. 인코더는 이용 가능한 관측값을 잠재 표현(Latent Representation)으로 변환하고, 예측 모듈은 선택된 목표 정보(Target Information)를 추정한다. 목적 함수는 예측된 목표값과 실제 목표값(Actual Target) 사이의 차이(Discrepancy)를 측정하며, 경사 기반 최적화(Gradient-Based Optimization)를 통해 데이터 내부의 유용한 관계를 포착하는 모델의 능력을 향상한다.

자기회귀 예측(Autoregressive Prediction)은 모델이 이전에 관측된 요소를 사용하여 시퀀스(Sequence)의 후속 요소(Subsequent Element)를 추정하는 대표적인 예측형 SSL 전략이다. 언어 모델링(Language Modeling)에서 다음 토큰(Next Token)은 자동으로 생성된 감독 목표값을 제공한다. 대규모 텍스트 집합(Text Collection)에 대해 후속 토큰을 반복적으로 예측함으로써 신경망은 언어적 구조(Linguistic Structure), 의미적 연관성(Semantic Association), 조건부 확률분포(Conditional Probability Distribution)를 학습한다.

시간적 예측(Temporal Prediction)은 이러한 원리를 센서 측정값(Sensor Measurement), 오디오 기록(Audio Recording), 비디오 프레임(Video Frame), 로봇 궤적(Robotic Trajectory)과 같은 순차적 관측값(Sequential Observation)으로 확장한다. 모델은 과거 관측값(Historical Observation)을 입력받고 지정된 예측 구간(Prediction Horizon)에 대한 미래 측정값(Future Measurement)을 예측한다. 성공적인 시간적 예측을 위해서는 반복 패턴(Recurring Pattern), 움직임 의존성(Motion Dependency), 환경 변화(Environmental Change), 여러 관측 변수(Observed Variable) 사이의 관계를 포함하는 관련 동적 특성(Dynamic Characteristic)을 학습해야 한다.

공간적 예측(Spatial Prediction)은 주변의 공간적 문맥(Spatial Context)으로부터 알려지지 않은 정보를 추정하는 데 중점을 둔다. 시각 모델(Visual Model)은 은폐된 이미지 영역(Concealed Image Region), 상대적 패치 위치(Relative Patch Position), 인접 관측값(Neighboring Observation)과 관련된 특징(Feature)을 예측할 수 있다. 이러한 학습 목표는 기하학적 구조(Geometric Structure), 공간적 연속성(Spatial Continuity), 문맥적 관계(Contextual Relationship)에 관한 지식의 획득을 촉진한다. 목표 표현(Target Representation)에 따라 공간적 예측은 생성형 모델링(Generative Modeling) 및 마스크 모델링(Masked Modeling) 접근 방식과 중첩될 수 있다.

예측형 SSL은 원본 데이터 공간(Original Data Space)에서 직접 작동하거나 학습된 잠재 공간(Learned Latent Space)에서 작동할 수 있다. 원시 공간 예측(Raw-Space Prediction)은 픽셀(Pixel), 토큰(Token), 센서 값(Sensor Value)과 같은 관측 가능한 수량을 추정하는 반면, 잠재 공간 예측(Latent-Space Prediction)은 목표 관측값(Target Observation)의 인코딩된 표현(Encoded Representation)을 추정한다. 잠재 공간 예측은 관련성이 낮은 세부 정보를 복원할 필요성을 줄이고 모델이 유용한 구조에 집중하도록 유도할 수 있지만, 그 효과성은 목표 표현의 품질에 따라 결정된다.

대조 예측 코딩(Contrastive Predictive Coding, CPC)은 잠재 표현학습(Latent Representation Learning)과 미래 관측값 예측을 결합한다. 인코더는 개별 관측값으로부터 특징을 추출하고, 문맥 모델(Context Model)은 앞서 추출된 특징의 정보를 집계(Aggregation)한다. 예측 목표(Prediction Objective)는 실제 미래 표현(Actual Future Representation)을 대체 샘플(Alternative Sample)과 구별하도록 구성된다. 이를 통해 모델은 현재 입력을 단순히 복원하는 대신 미래 상태(Future State)를 예측하는 데 유용한 정보를 보존하도록 유도된다.

공동 임베딩 예측 아키텍처(Joint-Embedding Predictive Architecture, JEPA)는 문맥 임베딩(Contextual Embedding)으로부터 목표 임베딩(Target Embedding)을 추정함으로써 예측형 표현학습(Predictive Representation Learning)을 수행하는 또 다른 접근 방식이다. 예측기(Predictor)는 원본 관측값의 모든 세부 정보를 복원하는 대신 학습된 표현 공간(Representation Space)에서 작동한다. 문맥 인코더(Context Encoder)와 목표 인코더(Target Encoder)는 적절한 학습 메커니즘과 함께 예측하기 어려운 저수준 세부 정보(Low-Level Detail)에 대한 강조를 줄이면서 추상적 특징(Abstract Feature)을 획득할 수 있도록 한다.

예측 구간(Prediction Horizon)의 선택은 학습된 표현의 특성에 상당한 영향을 미친다. 단기 예측(Short-Term Prediction)은 국소적 연속성(Local Continuity)과 즉각적인 통계적 의존성(Statistical Dependency)을 강조할 수 있는 반면, 장기 예측(Long-Term Prediction)은 더욱 지속적인 구조(Persistent Structure)의 추출을 촉진할 수 있다. 그러나 미래 관측값은 관측되지 않은 사건(Unobserved Event), 외부 교란(External Disturbance), 확률적 과정(Stochastic Process)에 의존할 수 있으므로 예측 구간의 증가는 불확실성(Uncertainty)도 증가시킨다.

예측형 SSL을 구현하려면 비레이블 관측값(Unlabeled Observation)으로부터 문맥-목표 쌍(Context-Target Pair)을 자동으로 구성할 수 있는 데이터 파이프라인(Data Pipeline)이 필요하다. 순차적 데이터셋(Sequential Dataset)은 과거 입력 윈도우(Historical Input Window)와 후속 예측 윈도우(Subsequent Prediction Window)로 분할할 수 있으며, 공간적 데이터셋(Spatial Dataset)은 가시적 영역(Visible Region)과 은폐된 영역(Concealed Region)으로 분할할 수 있다. 데이터 준비(Data Preparation)는 의미 있는 관계를 보존하고 문맥과 예측 목표값 사이에서 의도하지 않은 정보 누출(Information Leakage)이 발생하는 것을 방지해야 한다.

시계열 예측(Time-Series Prediction)을 위한 실질적인 파이토치(PyTorch) 구현에서는 데이터셋 클래스(Dataset Class)가 고정 길이 입력 시퀀스(Fixed-Length Input Sequence)와 이에 대응하는 미래 관측값을 추출한다. 순환 신경망(Recurrent Neural Network, RNN), 시간적 합성곱 신경망(Temporal Convolutional Network, TCN), 트랜스포머(Transformer)는 입력 시퀀스를 처리하고 예측값(Predicted Value)을 생성한다. 이후 평균제곱오차(Mean Squared Error, MSE), 평균절대오차(Mean Absolute Error, MAE), 확률적 손실 함수(Probabilistic Loss Function)를 통해 예측 품질(Prediction Quality)을 측정하고 역전파(Backpropagation)를 통해 모델 매개변수(Model Parameter)를 갱신할 수 있다.

잠재 공간 예측(Latent-Space Prediction)의 구현은 일반적으로 문맥 관측값(Contextual Observation)과 목표 관측값을 별도의 특징 표현(Feature Representation)으로 인코딩하는 과정을 포함한다. 예측 신경망(Prediction Network)은 문맥 표현(Contextual Representation)으로부터 목표 표현을 추정하고, 적절한 손실 함수(Loss Function)는 두 표현 사이의 차이를 측정한다. 학습 안정화(Training Stabilization)와 표현 붕괴(Representation Collapse)의 감소를 위해 경사 중단 연산(Stop-Gradient Operation), 모멘텀 갱신 목표 인코더(Momentum-Updated Target Encoder), 명시적 분산 제약(Explicit Variance Constraint)을 도입할 수 있다.

예측형 SSL의 평가(Evaluation)는 예측 성능(Prediction Performance)과 학습된 표현의 유용성(Usefulness)을 모두 검토해야 한다. 특히 단순한 통계적 지름길(Statistical Shortcut)을 통해 과제를 해결할 수 있는 경우, 낮은 예측 오차(Prediction Error)가 인코더의 전이 가능한 의미적 지식(Transferable Semantic Knowledge) 획득을 반드시 의미하지는 않는다. 하위 과제 분류(Downstream Classification), 이상 탐지(Anomaly Detection), 미래 예측(Forecasting), 선형 탐색 평가(Linear Probing), 미세조정(Fine-Tuning)은 표현 품질(Representation Quality)과 일반화(Generalization)에 대한 상호 보완적인 평가를 제공한다.

예측형 SSL은 연속적인 관측값(Continuous Observation)이 풍부하지만 수동 주석(Manual Annotation)에 많은 비용이 소요되는 산업 모니터링(Industrial Monitoring), 자율 시스템(Autonomous System), 로봇공학(Robotics) 분야에서 특히 중요하다. 모델은 과거 데이터(Historical Data)로부터 장비 동작(Equipment Behavior), 환경 동역학(Environmental Dynamics), 센서 간 의존성(Cross-Sensor Dependency)을 학습할 수 있다. 이러한 표현은 이후 예지 정비(Predictive Maintenance), 이상 탐지, 움직임 예측(Motion Forecasting), 세계 모델(World Model)을 지원할 수 있다. 다만 예측 자체만으로 인과적 이해(Causal Understanding)나 신뢰할 수 있는 제어(Reliable Control)가 확립되는 것은 아니다.

궁극적으로 예측형 SSL은 비레이블 데이터(Unlabeled Data)로부터 재사용 가능한 지식(Reusable Knowledge)을 획득하기 위한 근본적인 메커니즘으로 예측(Prediction)을 정립한다. 그 효과성은 문맥과 목표값 사이의 관계, 예측 구간, 표현 아키텍처(Representation Architecture), 목적 함수, 학습 데이터 분포(Training Distribution)에 따라 결정된다. 외부 레이블(External Label)에 전적으로 의존하는 대신 알려지지 않은 정보를 예측하는 능력을 학습함으로써 예측형 SSL은 확장 가능한 표현학습(Scalable Representation Learning)과 적응형 지능 시스템(Adaptive Intelligent System)을 구축하기 위한 중요한 기반을 제공한다.

## 01.04 Generative SSL

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

생성형 자기지도학습(Generative Self-Supervised Learning, Generative SSL)은 모델이 이용 가능한 관측값(Observation)으로부터 데이터를 재구성하거나 복원하거나 생성함으로써 의미 있는 표현(Representation)을 획득하는 학습 패러다임(Learning Paradigm)이다. 사람이 직접 주석을 부여한 레이블(Manually Annotated Label)에 의존하는 대신, 생성형 SSL은 원본 데이터 자체로부터 감독 목표값(Supervisory Target)을 구성한다. 이러한 접근 방식은 신경망(Neural Network)이 구조적 특성(Structural Characteristic), 문맥적 의존성(Contextual Dependency), 근본적인 통계적 분포(Statistical Distribution)를 학습하도록 유도한다.

생성형 SSL의 기본 원리(Fundamental Principle)는 성공적인 데이터 재구성(Data Reconstruction) 또는 생성(Generation)을 위해 관측 가능한 특징(Observable Feature) 사이의 관계에 관한 지식이 필요하다는 것이다. 이미지에는 공간적 구조(Spatial Structure)가, 언어에는 의미적 및 문법적 의존성(Semantic and Grammatical Dependency)이, 순차적 측정값에는 시간적 규칙성(Temporal Regularity)이 포함되어 있다. 이러한 관측값을 복원하거나 생성하는 방법을 학습함으로써 모델은 데이터 생성 과정(Data-Generating Process)의 유용한 특성을 포착하는 내부 표현(Internal Representation)을 개발한다.

일반적인 생성형 SSL 아키텍처(Generative SSL Architecture)는 인코더(Encoder), 잠재 표현(Latent Representation), 디코더(Decoder), 생성형 학습 목표(Generative Learning Objective)로 구성된다. 인코더는 입력 관측값(Input Observation)을 내부 특징(Internal Feature)으로 변환하고, 디코더는 원본 데이터에서 선택된 특성을 재구성한다. 목적 함수(Objective Function)는 재구성 품질(Reconstruction Quality) 또는 확률적 일관성(Probabilistic Consistency)을 측정하며, 최적화 알고리즘(Optimization Algorithm)을 통해 모델의 표현 및 생성 능력(Representation and Generation Capability)을 향상할 수 있도록 한다.

오토인코더(Autoencoder)는 신경망이 중간 표현(Intermediate Representation)을 통해 원본 입력(Original Input)을 재구성하도록 학습하는 생성형 SSL의 기초적인 접근 방식이다. 인코더는 관측값을 잠재 공간(Latent Space)으로 압축하고, 디코더는 원본 정보(Original Information)를 복원하고자 한다. 아키텍처 병목 구조(Architectural Bottleneck)와 정규화 메커니즘(Regularization Mechanism)은 모델이 단순히 항등 변환(Identity Transformation)을 암기하는 대신 정보성이 높은 특징(Informative Feature)을 추출하도록 유도한다.

잡음 제거 오토인코더(Denoising Autoencoder)는 입력 관측값에 의도적으로 손상(Corruption)을 도입함으로써 기존 재구성 학습(Reconstruction Learning)을 확장한다. 잡음 주입(Noise Injection), 특징 제거(Feature Removal), 무작위 마스킹(Random Masking)은 수정된 입력(Modified Input)을 생성하며, 손상되지 않은 원본 관측값(Uncorrupted Observation)은 감독 목표값을 제공한다. 손상된 입력(Corrupted Input)으로부터 깨끗한 데이터(Clean Data)를 복원하는 과정은 모델이 불완전한 관측 조건(Imperfect Observation Condition)에서도 유용성을 유지하는 강건한 표현(Robust Representation)과 통계적 의존성(Statistical Dependency)을 학습하도록 유도한다.

변분 오토인코더(Variational Autoencoder, VAE)는 잠재 변수(Latent Variable)를 확률분포(Probability Distribution)로 표현함으로써 생성형 표현학습(Generative Representation Learning)에 확률적 모델링(Probabilistic Modeling)을 도입한다. 학습 목표는 재구성 품질과 근사 사후분포(Approximate Posterior Distribution)가 사전에 정의된 사전분포(Predefined Prior Distribution)와 일관성을 유지하도록 유도하는 정규화(Regularization)를 결합한다. 이러한 구조는 확률적 생성(Probabilistic Generation), 잠재 공간 탐색(Latent-Space Exploration), 연속적 표현(Continuous Representation)의 획득을 지원한다.

마스크 생성형 모델링(Masked Generative Modeling)은 관측값의 선택된 부분을 은폐하고 모델이 누락된 정보(Missing Information)를 재구성하도록 요구함으로써 학습 목표를 구성한다. 컴퓨터 비전(Computer Vision)에서는 마스킹된 이미지 패치(Masked Image Patch)가 재구성 목표값(Reconstruction Target)을 제공하며, 자연어 처리(Natural Language Processing)에서는 은폐된 토큰(Concealed Token)이 예측 목표값(Prediction Target)으로 사용된다. 이러한 학습 목표는 모델이 문맥적 정보(Contextual Information)를 활용하고 가시적 데이터 구성요소(Visible Data Component)와 은폐된 데이터 구성요소(Hidden Data Component) 사이의 관계를 학습하도록 유도한다.

마스크 오토인코더(Masked Autoencoder, MAE)는 시각적 표현학습(Visual Representation Learning)을 위한 생성형 SSL의 대표적인 구현 방식이다. 이미지 패치(Image Patch)의 상당 부분을 은폐하고 인코더는 나머지 가시적 패치(Visible Patch)를 처리한다. 이후 디코더는 인코딩된 특징(Encoded Feature)과 위치 정보(Positional Information)를 사용하여 누락된 이미지 내용(Missing Image Content)을 재구성한다. 이러한 비대칭 아키텍처(Asymmetric Architecture)는 인코더의 계산량(Encoder Computation)을 줄이는 동시에 문맥적 시각 표현(Contextual Visual Representation)의 획득을 촉진할 수 있다.

자기회귀 생성형 모델링(Autoregressive Generative Modeling)은 데이터 시퀀스(Data Sequence)의 연속적인 요소를 예측함으로써 조건부 확률분포(Conditional Probability Distribution)를 학습한다. 언어 모델(Language Model)은 이전 문맥(Preceding Context)으로부터 후속 토큰(Subsequent Token)을 생성하며, 자기회귀 이미지 모델(Autoregressive Image Model)은 픽셀(Pixel) 또는 시각 토큰(Visual Token)을 순차적으로 생성할 수 있다. 원본 시퀀스(Original Sequence)가 예측 목표값을 자동으로 제공하므로 자기회귀 생성(Autoregressive Generation)은 현대 생성형 기반 모델(Generative Foundation Model)을 구성하는 주요 자기지도학습 메커니즘이다.

확산 기반 학습(Diffusion-Based Learning)은 관측값에 점진적으로 잡음(Noise)을 도입하고 신경망이 손상 과정(Corruption Process)을 역전하도록 학습시키는 또 다른 생성형 접근 방식이다. 학습 목표값(Training Target)은 원본 관측값과 인위적으로 생성된 잡음(Artificially Generated Noise)으로부터 도출할 수 있다. 확산 모델(Diffusion Model)은 주로 분포 학습(Distribution Learning)과 샘플 생성(Sample Generation)에 중점을 두지만, 중간 특징(Intermediate Feature)은 하위 인식 및 인지 과제(Downstream Recognition and Perception Task)를 위한 유용한 표현을 제공할 수도 있다.

재구성 목표값(Reconstruction Target)의 선택은 학습된 표현의 특성에 큰 영향을 미친다. 픽셀 수준 재구성(Pixel-Level Reconstruction)은 세밀한 시각적 정보를 강조하는 반면, 토큰 수준 재구성(Token-Level Reconstruction)은 이산적 요소(Discrete Element) 사이의 관계를 포착한다. 특징 수준 재구성(Feature-Level Reconstruction)은 학습된 표현 공간(Learned Representation Space)에서 작동하며 더욱 추상적인 구조(Abstract Structure)를 강조할 수 있다. 따라서 적절한 목표값 선택(Target Selection)은 생성 충실도(Generative Fidelity)와 하위 과제 표현의 유용성(Downstream Representation Usefulness) 사이에서 의도하는 균형에 따라 결정된다.

생성형 SSL을 구현하려면 비레이블 관측값(Unlabeled Observation)으로부터 원본 목표값(Original Target)과 변환된 입력(Transformed Input)을 자동으로 구성하는 데이터 파이프라인(Data Pipeline)이 필요하다. 실질적인 파이토치(PyTorch) 구현에서는 데이터셋 로더(Dataset Loader)가 원본 샘플(Original Sample)을 불러오고 마스킹(Masking) 또는 손상(Corruption)을 적용한 후 생성된 입력-목표 쌍(Input-Target Pair)을 반환한다. 인코더-디코더 신경망(Encoder-Decoder Network)은 수정된 입력을 처리하며, 재구성 손실(Reconstruction Loss)은 경사 기반 매개변수 최적화(Gradient-Based Parameter Optimization)에 필요한 학습 신호(Learning Signal)를 제공한다.

연속적 관측값(Continuous Observation)에 대해서는 평균제곱오차(Mean Squared Error, MSE)와 평균절대오차(Mean Absolute Error, MAE)가 일반적으로 재구성 목표(Reconstruction Objective)로 사용되며, 이산 토큰(Discrete Token)과 같은 범주형 목표값(Categorical Target)에는 교차 엔트로피 손실(Cross-Entropy Loss)이 적합하다. 변분 모델(Variational Model)은 추가적인 분포 정규화(Distribution Regularization)를 도입하며, 확산 모델은 잡음 예측(Noise Prediction) 또는 관련 매개변수화(Parameterization)를 최적화할 수 있다. 손실 함수의 선택(Loss Selection)은 데이터 특성(Data Characteristic), 재구성 요구사항(Reconstruction Requirement), 학습된 표현에서 요구되는 속성(Desired Property)을 반영해야 한다.

생성형 SSL의 주요 과제(Major Challenge)는 정확한 재구성(Accurate Reconstruction)이 반드시 의미 있는 의미적 이해(Semantic Understanding)를 나타내지는 않는다는 것이다. 모델은 저수준 세부 정보(Low-Level Detail)에 과도한 모델 용량(Model Capacity)을 할당하거나 피상적인 상관관계(Superficial Correlation)를 활용하거나 관련성이 낮은 변화(Irrelevant Variation)를 보존할 수 있다. 병목 구조 설계(Bottleneck Design), 마스킹 전략(Masking Strategy), 잠재 공간 목표(Latent-Space Objective), 적절한 정규화는 불필요한 정보 대신 유용한 구조를 포착하는 표현을 학습하도록 유도함으로써 이러한 한계(Limitation)를 완화할 수 있다.

생성형 SSL의 평가(Evaluation)는 생성 품질(Generation Quality)과 하위 과제 표현 성능(Downstream Representation Performance)을 모두 고려해야 한다. 재구성 오차(Reconstruction Error), 가능도 추정(Likelihood Estimation), 샘플 품질(Sample Quality)은 생성 능력(Generative Capability)에 관한 정보를 제공하며, 선형 탐색 평가(Linear Probing), 미세조정(Fine-Tuning), 분류(Classification), 검색(Retrieval)은 특징의 유용성(Feature Usefulness)을 평가한다. 현실적인 관측값(Realistic Observation)을 생성하는 모델이 판별형 응용 분야(Discriminative Application)에 반드시 최적의 표현(Optimal Representation)을 제공하는 것은 아니므로 이러한 상호 보완적 평가(Complementary Assessment)가 필요하다.

궁극적으로 생성형 SSL은 비레이블 데이터(Unlabeled Data)로부터 재사용 가능한 지식(Reusable Knowledge)을 획득하기 위한 메커니즘으로 재구성(Reconstruction)과 생성(Generation)을 정립한다. 그 응용 분야는 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 음성 분석(Speech Analysis), 산업 모니터링(Industrial Monitoring), 로봇공학(Robotics), 멀티모달 기반 모델(Multimodal Foundation Model)에 이르기까지 광범위하게 확장된다. 자동으로 도출된 감독 목표값(Automatically Derived Supervisory Target)과 높은 표현력을 가진 생성형 아키텍처(Expressive Generative Architecture)를 결합함으로써 이러한 접근 방식은 확장 가능한 학습(Scalable Learning), 전이 가능한 표현(Transferable Representation), 데이터 효율적 지능 시스템(Data-Efficient Intelligent System)을 구축하기 위한 기반을 제공한다.

## 01.05 Joint Embedding SSL

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

공동 임베딩 자기지도학습(Joint-Embedding Self-Supervised Learning, Joint-Embedding SSL)은 공유 임베딩 공간(Shared Embedding Space)에서 서로 다른 관측값(Observation) 사이의 관계를 구축함으로써 모델이 의미 있는 표현(Representation)을 획득하는 학습 패러다임(Learning Paradigm)이다. 원시 데이터(Raw Data)를 직접 재구성하거나 사전에 정의된 의미적 레이블(Semantic Label)을 예측하는 대신, 이러한 접근 방식은 인코딩된 특징(Encoded Feature) 사이의 관계를 최적화하여 신경망(Neural Network)이 재사용 가능한 구조(Reusable Structure)와 의미적 유사성(Semantic Similarity)을 발견하도록 유도한다.

공동 임베딩 SSL의 기본 원리(Fundamental Principle)는 서로 다른 관측값이 관측 가능한 특성(Observable Characteristic)의 변화에도 불구하고 공통된 근본 정보(Shared Underlying Information)를 포함할 수 있다는 것이다. 하나의 이미지에서 생성된 두 가지 증강 버전(Augmented Version), 비디오의 서로 다른 구간(Video Segment), 여러 센서로부터 획득된 관련 측정값(Related Measurement)은 동일한 근본 개체(Entity) 또는 사건(Event)을 설명할 수 있다. 이러한 관측값에 걸쳐 일관된 표현(Consistent Representation)을 학습함으로써 모델은 관련성이 낮은 변동성(Irrelevant Variability)을 줄이면서 의미 있는 정보를 보존할 수 있다.

일반적인 공동 임베딩 아키텍처(Joint-Embedding Architecture)는 두 개의 인코딩 분기(Encoding Branch), 선택적 투영 모듈(Projection Module) 또는 예측 모듈(Prediction Module), 표현 수준 목적 함수(Representation-Level Objective Function)로 구성된다. 각 분기는 관측값의 서로 다른 뷰(View)를 처리하고 공통 임베딩 공간(Common Embedding Space)에서 특징 벡터(Feature Vector)를 생성한다. 목적 함수는 이러한 벡터 사이의 관계를 평가함으로써 모델이 사람이 직접 주석을 부여한 의미적 범주(Manually Annotated Semantic Category) 없이 정보성이 높은 표현(Informative Representation)을 학습할 수 있도록 한다.

데이터 증강(Data Augmentation)은 공동 임베딩 SSL을 위한 감독 신호(Supervisory Signal)를 구성하는 데 핵심적인 역할을 수행한다. 무작위 자르기(Random Cropping), 색상 왜곡(Color Distortion), 기하학적 변형(Geometric Modification), 시간적 교란(Temporal Perturbation)과 같은 변환(Transformation)은 원본 관측값의 대체 뷰(Alternative View)를 생성한다. 이러한 변환은 표현 사이에서 어떤 특성이 일관되게 유지되어야 하는지를 정의한다. 따라서 증강 전략(Augmentation Strategy)은 의도된 하위 응용 과제(Downstream Application)와 관련된 정보를 보존해야 한다.

대조학습(Contrastive Learning)은 양성 쌍(Positive Pair)이 유사한 표현을 생성하도록 유도하는 동시에 음성 쌍(Negative Pair)이 서로 구별되는 상태를 유지하도록 하는 공동 임베딩 SSL의 주요 범주이다. 양성 쌍은 일반적으로 서로 관련된 관측값(Related Observation)으로부터 생성되는 반면, 음성 쌍은 다른 샘플(Sample)로부터 선택된다. 이러한 학습 메커니즘(Learning Mechanism)은 관측값 사이의 상대적 관계(Relative Relationship)를 구축함으로써 임베딩 공간 내부의 의미적 구성(Semantic Organization)을 촉진한다.

SimCLR은 데이터 증강(Data Augmentation), 공유 인코더(Shared Encoder), 투영 헤드(Projection Head), 대조 학습 목표(Contrastive Objective)를 결합하는 대표적인 대조학습 프레임워크(Contrastive Learning Framework)이다. 각각의 학습 샘플(Training Sample)로부터 여러 개의 증강된 뷰(Augmented View)를 생성하고, 투영된 임베딩(Projected Embedding)을 학습 배치(Training Batch) 내부의 다른 임베딩과 비교한다. 인코더는 전이 가능한 시각적 특징(Transferable Visual Feature)을 학습하며, 투영 헤드는 대조 학습 목표를 최적화하기 위한 특화된 공간(Specialized Space)을 제공한다.

모멘텀 대조학습(Momentum Contrast, MoCo)은 모멘텀 갱신 인코더(Momentum-Updated Encoder)와 이전에 계산된 임베딩의 큐(Queue)를 도입함으로써 대조 표현학습(Contrastive Representation Learning)을 확장한다. 이러한 아키텍처는 그에 상응하는 대규모 학습 배치(Large Training Batch)를 요구하지 않으면서도 비교적 많은 음성 표현(Negative Representation)을 제공한다. 모멘텀 인코더(Momentum Encoder)의 점진적인 갱신(Gradual Update)은 저장된 표현 사이의 일관성(Consistency)을 유지하는 데 도움을 주며, 대조 최적화(Contrastive Optimization)의 안정성(Stability)과 확장성(Scalability)을 향상한다.

비대조 공동 임베딩 방법(Non-Contrastive Joint-Embedding Method)은 양성 샘플(Positive Sample)과 음성 샘플(Negative Sample)을 명시적으로 분리하지 않고 표현을 학습한다. BYOL(Bootstrap Your Own Latent)은 온라인 신경망(Online Network), 목표 신경망(Target Network), 예측 모듈(Prediction Module)을 사용하여 증강된 관측값 사이의 일관성을 구축한다. 목표 신경망은 온라인 신경망 매개변수(Online Network Parameter)의 지수 이동 평균(Exponential Moving Average, EMA)을 통해 갱신되며, 최적화 과정에서 점진적으로 변화하는 학습 목표값(Learning Target)을 제공한다.

SimSiam은 공동 임베딩 학습(Joint-Embedding Learning)이 음성 샘플이나 모멘텀 갱신 목표 신경망(Momentum-Updated Target Network) 없이도 작동할 수 있음을 보여준다. 이러한 아키텍처는 공유 인코더 매개변수(Shared Encoder Parameter), 비대칭 예측 헤드(Asymmetric Prediction Head), 경사 중단 연산(Stop-Gradient Operation)을 결합한다. 이러한 메커니즘은 최적화 동역학(Optimization Dynamics)을 변경함으로써 안정적인 표현학습(Stable Representation Learning)에 기여하지만, 그 효과성은 아키텍처 선택(Architectural Choice)과 적절한 학습 구성(Training Configuration)에 따라 결정된다.

표현 붕괴(Representation Collapse)는 동일한 특징 벡터가 특정 유사도 목표(Similarity Objective)를 자명하게 충족할 수 있기 때문에 공동 임베딩 SSL에서 발생하는 근본적인 문제이다. 표현 붕괴가 발생하면 표현은 서로 다른 관측값을 구별하는 능력(Discriminative Capability)을 상실한다. 이러한 바람직하지 않은 결과를 방지하려면 음성 샘플링(Negative Sampling), 아키텍처 비대칭성(Architectural Asymmetry), 경사 중단 연산, 명시적 통계 정규화(Explicit Statistical Regularization)와 같이 정보적 다양성(Informational Diversity)을 보존하는 메커니즘이 필요하다.

분산-불변성-공분산 정규화(Variance-Invariance-Covariance Regularization, VICReg)는 관련 임베딩 사이의 일치성(Agreement)을 촉진하고, 충분한 특징 분산(Feature Variance)을 유지하며, 표현 차원(Representation Dimension) 사이의 공분산(Covariance)을 감소시키는 상호 보완적인 학습 목표를 통해 표현 붕괴 문제를 해결한다. Barlow Twins 역시 교차 상관관계 최적화(Cross-Correlation Optimization)를 통해 중복성(Redundancy)을 감소시키면서 일관성을 촉진한다. 이러한 접근 방식은 통계적 제약(Statistical Constraint)이 정보성이 높은 임베딩 공간의 구축을 어떻게 지원할 수 있는지를 보여준다.

공동 임베딩 예측 아키텍처(Joint-Embedding Predictive Architecture, JEPA)는 표현 공간(Representation Space) 내부에 예측(Prediction)을 도입함으로써 공동 임베딩 학습을 확장한다. 문맥 인코더(Context Encoder)는 이용 가능한 관측값을 처리하며, 예측기(Predictor)는 목표 인코더(Target Encoder)에 의해 생성된 표현을 추정한다. 단순한 뷰 일치 목표(View-Matching Objective)와 달리 이러한 접근 방식은 원본 데이터의 모든 세부 정보를 재구성할 필요 없이 서로 다른 관측값 사이의 문맥적 관계(Contextual Relationship) 또는 시간적 관계(Temporal Relationship)를 학습할 수 있다.

공동 임베딩의 품질(Joint-Embedding Quality)은 정렬(Alignment)과 다양성(Diversity) 사이의 균형에 따라 결정된다. 정렬은 서로 관련된 관측값이 인접한 영역(Neighboring Region)에 위치하도록 유도하는 반면, 다양성은 표현이 지나치게 집중되거나 중복되는 것을 방지한다. 효과적인 임베딩 공간(Effective Embedding Space)은 효율적인 비교(Efficient Comparison)를 지원하면서 의미 있는 유사성(Similarity)과 차이점(Distinction)을 보존해야 한다. 그러나 적절한 기하학적 구성(Geometric Organization)은 의도된 과제(Intended Task)와 학습 데이터 분포(Training Distribution)에 따라 결정된다.

멀티모달 공동 임베딩 학습(Multimodal Joint-Embedding Learning)은 이러한 원리를 이미지(Image), 언어(Language), 오디오(Audio), 센서 측정값(Sensor Measurement)을 포함하는 이질적인 정보원(Heterogeneous Information Source)으로 확장한다. 모달리티별 인코더(Modality-Specific Encoder)는 서로 다른 관측값을 호환 가능한 표현(Compatible Representation)으로 변환하며, 교차 모달 학습 목표(Cross-Modal Objective)는 대응하는 샘플 사이의 관계를 구축한다. 이러한 접근 방식은 광범위한 과제별 주석(Task-Specific Annotation)을 요구하지 않으면서 멀티모달 검색(Multimodal Retrieval), 의미적 일치(Semantic Matching), 센서 융합(Sensor Fusion), 통합 인지(Integrated Perception)를 지원한다.

공동 임베딩 SSL의 평가(Evaluation)는 원래의 학습 목표(Original Training Objective)를 넘어 표현 품질(Representation Quality)을 검토해야 한다. 선형 탐색 평가(Linear Probing), 미세조정(Fine-Tuning), 최근접 이웃 분류(Nearest-Neighbor Classification), 유사도 기반 검색(Similarity-Based Retrieval)은 특징의 유용성(Feature Usefulness)에 대한 상호 보완적인 측정 방법을 제공한다. 임베딩 분산(Embedding Variance), 공분산(Covariance), 차원 활용도(Dimensional Utilization)에 대한 통계적 분석(Statistical Analysis)은 표현 붕괴 또는 중복성을 발견할 수 있으며, 하위 과제 평가(Downstream Evaluation)는 학습된 특징이 효과적으로 일반화(Generalization)되는지를 판단한다.

궁극적으로 공동 임베딩 SSL은 비레이블 데이터(Unlabeled Data) 또는 자연적으로 쌍을 이루는 데이터(Naturally Paired Data)로부터 학습하기 위한 근본적인 메커니즘으로 표현 수준 관계(Representation-Level Relationship)를 정립한다. 그 효과성은 인코더 아키텍처(Encoder Architecture), 뷰 구성(View Construction), 유사도 목표(Similarity Objective), 표현 붕괴 방지(Collapse Prevention), 데이터 다양성(Data Diversity)에 따라 결정된다. 세부적인 재구성(Detailed Reconstruction)보다 의미 있는 관계를 우선시함으로써 공동 임베딩 방법(Joint-Embedding Method)은 전이 가능한 표현(Transferable Representation)과 확장 가능한 지능 시스템(Scalable Intelligent System)을 구축하기 위한 중요한 기반을 제공한다.

## 01.06 SSL in CV NLP

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

자기지도학습(Self-Supervised Learning, SSL)은 컴퓨터 비전(Computer Vision, CV)과 자연어 처리(Natural Language Processing, NLP)의 근본적인 방법론(Fundamental Methodology)으로 자리 잡았으며, 모델이 대규모 비레이블 데이터(Unlabeled Data) 집합으로부터 의미 있는 표현(Representation)을 획득할 수 있도록 한다. 이미지와 텍스트 시퀀스(Text Sequence)의 내재적 구조(Inherent Structure)로부터 감독 신호(Supervisory Signal)를 도출함으로써 SSL은 수동 주석(Manual Annotation)에 대한 의존성을 줄이는 동시에 다양한 하위 응용 과제(Downstream Application)에 걸쳐 전이 가능한 지식(Transferable Knowledge)을 지원한다.

컴퓨터 비전에서 자기지도학습은 이미지와 비디오 내부의 공간적 관계(Spatial Relationship), 기하학적 구조(Geometric Structure), 시각적 연속성(Visual Continuity), 의미적 일관성(Semantic Consistency)을 활용한다. 시각적 관측값(Visual Observation)은 객체(Object), 질감(Texture), 경계(Boundary), 환경 조건(Environmental Condition)에 관한 정보를 포함하며, 이러한 정보는 자동으로 생성되는 학습 목표값(Learning Target)을 제공할 수 있다. 이러한 관계를 통해 신경망(Neural Network)은 명시적인 객체 범주(Object Category)나 경계 상자 주석(Bounding Box Annotation) 없이 시각적 표현(Visual Representation)을 개발할 수 있다.

초기의 시각적 SSL 방법은 이미지 회전 예측(Image Rotation Prediction), 색상 복원(Colorization), 공간적 배열 예측(Spatial Arrangement Prediction), 이미지 인페인팅(Image Inpainting)과 같은 사전 과제(Pretext Task)를 활용하였다. 이러한 과제는 신경망이 시각적 관측값 내부의 구조적 관계(Structural Relationship)와 문맥적 특성(Contextual Characteristic)을 인식하도록 유도하였다. 그 효과성은 과제 설계(Task Design)에 따라 달라졌지만, 이미지의 통계적 특성(Statistical Property)으로부터 시각적 특징(Visual Feature)을 직접 학습하기 위한 중요한 원리를 확립하였다.

시각적 대조학습(Contrastive Visual Learning)은 서로 관련된 이미지의 다양한 증강 뷰(Augmented View)로부터 양성 쌍(Positive Pair)을 구성하고, 음성 샘플(Negative Sample)을 활용하여 구별 가능한 표현( distinguishable Representation)을 유지한다. SimCLR과 MoCo와 같은 프레임워크(Framework)는 대조 학습 목표(Contrastive Objective)가 임베딩 공간(Embedding Space) 내부의 시각적 특징을 어떻게 구성할 수 있는지를 보여준다. 그 결과로 생성된 표현은 적절한 적응(Adaptation) 과정을 거쳐 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미적 분할(Semantic Segmentation), 시각적 유사도 검색(Visual Similarity Retrieval)을 지원할 수 있다.

BYOL, SimSiam, DINO를 포함하는 비대조 시각적 SSL 방법(Non-Contrastive Visual SSL Method)은 명시적으로 음성 샘플 쌍(Negative Sample Pair)을 사용하지 않고 관련 관측값 사이의 일관성(Consistency)을 구축한다. 이러한 접근 방식은 표현 붕괴(Representation Collapse)를 방지하기 위해 비대칭 예측(Asymmetric Prediction), 모멘텀 갱신 교사 신경망(Momentum-Updated Teacher Network), 출력 정규화(Output Regularization)와 같은 메커니즘을 활용한다. 학습된 특징은 하위 시각 인지 과제(Downstream Visual Perception Task)에 유용한 의미적 구조(Semantic Structure)와 공간적 관계를 포착할 수 있다.

마스크 이미지 모델링(Masked Image Modeling, MIM)은 선택된 이미지 패치(Image Patch)를 은폐하고 모델이 누락된 정보를 재구성하거나 대응하는 특징을 예측하도록 요구하는 시각적 SSL의 또 다른 주요 접근 방식이다. 마스크 오토인코더(Masked Autoencoder, MAE)는 인코더(Encoder)를 통해 가시적 패치(Visible Patch)를 처리하고 디코더(Decoder)를 통해 은폐된 영역(Concealed Region)을 재구성한다. 이러한 전략은 문맥적 시각 학습(Contextual Visual Learning)을 촉진하는 동시에 마스킹된 패치(Masked Patch)를 인코더 입력에서 제외함으로써 사전학습(Pretraining) 과정의 인코더 계산량(Encoder Computation)을 감소시킨다.

자연어 처리에서 자기지도학습은 텍스트 데이터(Textual Data) 내부의 문법적 구조(Grammatical Structure), 의미적 연관성(Semantic Association), 문맥적 의존성(Contextual Dependency), 순차적 관계(Sequential Relationship)를 활용한다. 언어적 시퀀스(Linguistic Sequence)는 본질적으로 예측 정보(Predictive Information)를 포함하므로 단어(Word)와 토큰(Token)은 외부 주석(External Annotation) 없이 감독 목표값(Supervisory Target)을 제공할 수 있다. 이러한 특성은 대규모 텍스트 집합(Large Text Collection)을 확장 가능한 자기지도 사전학습(Scalable Self-Supervised Pretraining)과 언어 표현학습(Language Representation Learning)에 특히 적합하게 만든다.

마스크 언어 모델링(Masked Language Modeling, MLM)은 주변의 언어적 문맥(Linguistic Context)을 활용하여 은폐된 토큰(Concealed Token)을 복원하도록 신경망을 학습시킨다. BERT는 이러한 접근 방식의 기초적인 구현 사례로서 양방향 트랜스포머 표현(Bidirectional Transformer Representation)을 활용하여 입력 시퀀스(Input Sequence) 전반의 관계를 포착한다. 그 결과로 생성된 문맥적 임베딩(Contextual Embedding)은 이후 감성 분석(Sentiment Analysis), 개체명 인식(Named Entity Recognition, NER), 질의응답(Question Answering), 기타 언어 이해 응용 분야(Language Understanding Application)를 지원할 수 있다.

자기회귀 언어 모델링(Autoregressive Language Modeling)은 모델이 이전에 관측된 시퀀스로부터 후속 토큰(Subsequent Token)을 예측하는 상호 보완적인 SSL 전략이다. GPT 계열 아키텍처(GPT-Style Architecture)는 대규모 텍스트 집합에 대해 다음 토큰 예측(Next-Token Prediction)을 반복함으로써 조건부 확률분포(Conditional Probability Distribution)를 학습한다. 이러한 생성형 학습 목표(Generative Objective)는 언어적 패턴(Linguistic Pattern), 문맥적 연관성(Contextual Association), 텍스트 생성(Text Generation), 문맥 내 학습(In-Context Learning)과 관련된 능력의 획득을 지원한다.

자연어 처리에서의 대조학습(Contrastive Learning in NLP)은 임베딩 수준 관계(Embedding-Level Relationship)를 통해 의미 있는 문장 표현(Sentence Representation), 문서 표현(Document Representation), 토큰 표현(Token Representation)을 구축하는 데 중점을 둔다. SimCSE와 같은 방법은 관련 문장의 대체 표현(Alternative Representation)을 활용하여 의미적 일관성을 구축한다. 이러한 표현은 의미적 텍스트 유사도(Semantic Textual Similarity), 정보 검색(Information Retrieval), 문서 군집화(Document Clustering), 검색 증강 생성(Retrieval-Augmented Generation, RAG)을 지원하지만, 그 성능은 양성 샘플과 음성 샘플의 품질에 따라 결정된다.

시각적 데이터(Visual Data)와 언어적 데이터(Linguistic Data) 사이의 차이는 자기지도 학습 목표(Self-Supervised Objective)의 설계에 영향을 미친다. 이미지는 일반적으로 연속적인 공간적 관계(Continuous Spatial Relationship)를 나타내며 선택적인 기하학적 변환(Geometric Transformation)을 허용하는 반면, 언어는 배열 방식이 의미에 큰 영향을 미치는 이산 토큰(Discrete Token)으로 구성된다. 따라서 시각적 데이터 증강(Visual Augmentation)과 텍스트 데이터 증강(Textual Augmentation)은 의미 보존(Semantic Preservation), 문맥적 일관성(Contextual Consistency), 표현이 유지해야 하는 정보에 대해 서로 다른 가정(Assumption)을 요구한다.

트랜스포머 아키텍처(Transformer Architecture)는 컴퓨터 비전과 자연어 처리 모두에서 SSL을 위한 공통 계산 기반(Common Computational Foundation)을 제공한다. 비전 트랜스포머(Vision Transformer, ViT)는 이미지를 패치 임베딩(Patch Embedding)으로 변환하는 반면, 언어 트랜스포머(Language Transformer)는 토큰 임베딩(Token Embedding)을 처리한다. 자기 어텐션 메커니즘(Self-Attention Mechanism)은 이러한 요소 사이의 관계를 포착함으로써 모델이 마스크 모델링(Masked Modeling), 자기회귀 예측(Autoregressive Prediction), 대조학습 또는 기타 자기지도 학습 목표를 통해 문맥적 표현(Contextual Representation)을 학습할 수 있도록 한다.

멀티모달 표현학습(Multimodal Representation Learning)은 이미지 임베딩(Image Embedding)과 텍스트 임베딩(Text Embedding) 사이의 관계를 구축함으로써 시각적 정보(Visual Information)와 언어적 정보(Linguistic Information)를 통합한다. CLIP(Contrastive Language-Image Pretraining)은 자연적으로 쌍을 이루는 이미지와 텍스트 설명(Textual Description)이 사람이 직접 정의한 분류 범주(Classification Category) 없이 대조 감독 신호(Contrastive Supervisory Signal)를 어떻게 제공할 수 있는지를 보여준다. 자연어 감독(Natural-Language Supervision)으로도 설명되는 이러한 접근 방식은 교차 모달 검색(Cross-Modal Retrieval), 제로샷 인식(Zero-Shot Recognition), 시각-언어 기반 모델(Vision-Language Foundation Model)을 지원한다.

컴퓨터 비전과 자연어 처리에서 SSL을 평가하려면 사전학습 성능(Pretraining Performance)과 하위 과제 일반화(Downstream Generalization)를 모두 검토해야 한다. 시각적 표현은 일반적으로 분류(Classification), 탐지(Detection), 분할(Segmentation), 검색(Retrieval)을 통해 평가되는 반면, 언어적 표현은 언어 이해(Language Understanding), 생성(Generation), 의미적 유사도(Semantic Similarity)를 통해 평가된다. 선형 탐색 평가(Linear Probing)와 미세조정(Fine-Tuning)은 사전학습된 모델(Pretrained Model)에서 쉽게 추출할 수 있는 정보와 모델의 보다 광범위한 적응 능력(Adaptability)을 구분하는 데 도움을 준다.

이러한 장점에도 불구하고 컴퓨터 비전과 자연어 처리에서의 SSL은 계산 비용(Computational Cost), 데이터 품질(Data Quality), 분포 변화(Distribution Shift), 의도하지 않은 편향(Unintended Bias)과 관련된 문제에 직면한다. 시각 모델(Visual Model)은 피상적인 질감(Superficial Texture)이나 배경 상관관계(Background Correlation)를 활용할 수 있으며, 언어 모델(Language Model)은 학습 말뭉치(Training Corpus)에 존재하는 부정확한 정보(Inaccurate Information)와 편향(Bias)을 재현할 수 있다. 신뢰할 수 있는 배포(Reliable Deployment)를 위해서는 신중한 데이터셋 구성(Dataset Construction), 학습 목표 선택(Objective Selection), 데이터 오염 관리(Contamination Control), 하위 과제 검증(Downstream Validation)이 필수적이다.

궁극적으로 자기지도학습은 광범위한 수동 주석 없이 대규모 데이터(Large-Scale Data)로부터 시각적 지식(Visual Knowledge)과 언어적 지식(Linguistic Knowledge)을 획득하기 위한 통합 기반(Unified Foundation)을 제공한다. 예측형 학습 목표(Predictive Objective), 생성형 학습 목표(Generative Objective), 공동 임베딩 학습 목표(Joint-Embedding Objective)를 높은 표현력을 가진 신경망 아키텍처(Expressive Neural Architecture)와 결합함으로써 SSL은 전이 가능한 표현(Transferable Representation)과 데이터 효율적 적응(Data-Efficient Adaptation)을 지원한다. 또한 컴퓨터 비전과 자연어 처리 전반에 걸친 SSL의 통합은 멀티모달 인공지능(Multimodal Artificial Intelligence)을 구축하기 위한 중요한 기반을 확립한다.

## 01.07 SSL in TimeSeries

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 데이터(Time-Series Data)를 위한 자기지도학습(Self-Supervised Learning, SSL)은 모델이 사람이 직접 주석을 부여한 레이블(Manually Annotated Label) 없이 순차적 관측값(Sequential Observation)으로부터 의미 있는 표현(Representation)을 획득하는 학습 패러다임(Learning Paradigm)이다. 시간적 의존성(Temporal Dependency), 반복 패턴(Recurring Pattern), 측정 변수(Measured Variable) 사이의 관계를 활용함으로써 SSL은 신경망(Neural Network)이 동적 시스템(Dynamic System)의 유용한 특성을 발견하고 하위 응용 과제(Downstream Application)를 위한 전이 가능한 특징(Transferable Feature)을 개발할 수 있도록 한다.

시계열 데이터는 측정값(Measurement)의 시간순 배열(Chronological Arrangement)이 필수적인 정보를 포함한다는 점에서 기존의 독립적 관측값(Independent Observation)과 다르다. 과거 값(Historical Value)은 후속 관측값(Subsequent Observation)에 영향을 미칠 수 있으며, 추세(Trend), 주기성(Periodicity), 과도적 사건(Transient Event)은 근본적인 과정(Underlying Process)의 동작 특성을 설명한다. 따라서 자기지도 학습 목표(Self-Supervised Objective)는 개별 측정값을 서로 관련이 없는 샘플로 취급하는 대신 의미 있는 시간적 구조(Temporal Structure)를 보존해야 한다.

일반적인 시계열 SSL 아키텍처(Time-Series SSL Architecture)는 시간적 인코더(Temporal Encoder), 보조 예측 모듈(Auxiliary Prediction Module) 또는 재구성 모듈(Reconstruction Module), 학습 목표(Learning Objective)로 구성된다. 순환 신경망(Recurrent Neural Network, RNN), 시간적 합성곱 신경망(Temporal Convolutional Network, TCN), 트랜스포머(Transformer)는 순차적 관측값을 잠재 표현(Latent Representation)으로 변환하는 인코더로 사용될 수 있다. 보조 모듈(Auxiliary Module)은 원본 시퀀스(Original Sequence) 내부의 관계 또는 변환된 관측값(Transformed Observation) 사이의 관계를 활용하여 감독 신호(Supervisory Signal)를 생성한다.

시간적 예측(Temporal Prediction)은 모델이 과거 입력 윈도우(Historical Input Window)로부터 미래 관측값(Future Observation)을 추정하는 대표적인 SSL 전략이다. 후속 측정값을 예측하는 방법을 학습함으로써 신경망은 시간적 의존성, 반복적 동작(Recurring Behavior), 시스템 동역학(System Dynamics)을 포착할 수 있다. 단기 학습 목표(Short-Term Objective)는 국소적 연속성(Local Continuity)을 강조하는 반면, 장기 학습 목표(Long-Term Objective)는 더욱 지속적인 표현(Persistent Representation)의 획득을 촉진할 수 있으므로 예측 구간(Prediction Horizon)을 신중하게 선택해야 한다.

마스크 시계열 모델링(Masked Time-Series Modeling)은 개별 측정값(Individual Measurement), 연속 구간(Consecutive Interval), 전체 센서 채널(Entire Sensor Channel)을 은폐함으로써 감독 목표값(Supervisory Target)을 구성한다. 모델은 이용 가능한 문맥적 정보(Contextual Information)를 활용하여 누락된 값(Missing Value)을 재구성하거나 이에 대응하는 잠재 표현을 예측하고자 한다. 이러한 접근 방식은 시간적 의존성과 변수 간 의존성(Cross-Variable Dependency)의 획득을 촉진하는 동시에 적절한 학습 조건(Training Condition)에서 불완전한 관측값(Incomplete Observation)을 처리하는 능력을 향상한다.

시계열 대조학습(Contrastive Time-Series Learning)은 서로 관련되거나 관련되지 않은 순차적 관측값으로부터 생성된 임베딩(Embedding) 사이의 관계를 구축한다. 양성 쌍(Positive Pair)은 동일한 시퀀스의 서로 다른 증강 뷰(Augmented View) 또는 시간적으로 관련된 구간(Temporally Related Segment)으로 구성될 수 있으며, 음성 쌍(Negative Pair)은 다른 관측값으로부터 생성된다. 대조 학습 목표(Contrastive Objective)는 서로 다른 시스템 동작(System Behavior) 사이의 구별 가능성을 유지하면서 의미 있는 시간적 패턴(Temporal Pattern)에 대한 일관된 표현(Consistent Representation)을 학습하도록 유도한다.

시계열 SSL을 위한 데이터 증강(Data Augmentation)은 순차적 관측값의 물리적 의미(Physical Meaning)와 통계적 의미(Statistical Meaning)를 신중하게 고려해야 한다. 잡음 주입(Noise Injection), 진폭 스케일링(Amplitude Scaling), 시간적 자르기(Temporal Cropping), 시간 왜곡(Time Warping), 주파수 영역 변환(Frequency-Domain Transformation)은 대체 뷰(Alternative View)를 생성할 수 있다. 그러나 부적절한 변환(Inappropriate Transformation)은 중요한 사건을 왜곡하거나 진단적 특성(Diagnostic Characteristic)을 제거하거나 물리적 관계(Physical Relationship)를 위반함으로써 학습된 표현의 유용성(Usefulness)을 감소시킬 수 있다.

대조 예측 코딩(Contrastive Predictive Coding, CPC)은 과거 문맥(Historical Context)으로부터 미래 잠재 특징(Future Latent Feature)을 추정함으로써 시간적 예측과 대조 표현학습(Contrastive Representation Learning)을 결합한다. 모델은 실제 미래 표현(Actual Future Representation)을 대체 샘플(Alternative Sample)과 구별하며, 이를 통해 인코더가 예측 정보(Predictive Information)를 보존하도록 유도한다. 이러한 접근 방식은 직접적인 재구성(Direct Reconstruction)만으로 포착하기 어려운 복잡한 의존성(Complex Dependency)을 포함하는 순차적 데이터에 특히 적합하다.

계층적 표현학습(Hierarchical Representation Learning)은 개별 측정값부터 장기간의 동작 패턴(Extended Behavioral Pattern)에 이르기까지 다양한 해상도(Multiple Resolution)에서 시간적 정보(Temporal Information)를 포착한다. TS2Vec과 같은 프레임워크(Framework)는 계층적 대조 학습 목표(Hierarchical Contrastive Objective)를 통해 문맥적 표현(Contextual Representation)을 구축한다. 다중 스케일 표현(Multiscale Representation)은 국소적 사건 탐지(Localized Event Detection)와 보다 광범위한 시퀀스 분류(Sequence Classification)를 모두 지원할 수 있으며, 하위 응용 과제가 서로 다른 시간 구간(Temporal Interval)에서 작동할 때 유연성(Flexibility)을 제공한다.

다변량 시계열 SSL(Multivariate Time-Series SSL)은 상호 연결된 여러 변수(Interconnected Variable) 또는 센서 채널(Sensor Channel)을 포함하는 관측값으로 표현학습을 확장한다. 교차 채널 예측(Cross-Channel Prediction)과 마스크 재구성(Masked Reconstruction)은 모델이 온도(Temperature), 압력(Pressure), 진동(Vibration), 전류(Electrical Current), 기타 측정값 사이의 관계를 발견하도록 유도한다. 이러한 의존성은 장비 상태(Equipment Condition), 환경 변화(Environmental Change), 복잡한 물리적 시스템(Complex Physical System) 내부의 상호작용(Interaction)에 관한 유용한 정보를 제공할 수 있다.

불규칙 샘플링(Irregular Sampling), 누락된 측정값(Missing Measurement), 비동기 센서 관측값(Asynchronous Sensor Observation)은 시계열 SSL에 추가적인 문제를 발생시킨다. 모델은 이러한 조건을 표현하기 위해 타임스탬프(Timestamp), 관측 마스크(Observation Mask), 시간 간격 임베딩(Time-Interval Embedding), 연속시간 아키텍처(Continuous-Time Architecture)를 도입할 수 있다. 데이터 준비(Data Preparation)는 시간순 일관성(Chronological Consistency)을 보존하고 정보 누출(Information Leakage)을 방지하는 동시에 실제로 누락된 정보와 인위적으로 은폐된 학습 목표값(Artificially Concealed Training Target)을 구별해야 한다.

시계열 SSL은 운영 측정값(Operational Measurement)이 풍부한 반면 주석이 부여된 고장 사건(Annotated Failure Event)이 상대적으로 부족한 산업 모니터링(Industrial Monitoring)과 예지 정비(Predictive Maintenance) 분야에서 특히 높은 가치를 가진다. 모델은 과거 센서 스트림(Historical Sensor Stream)으로부터 장비 동작(Equipment Behavior)에 관한 표현을 학습하고, 이후 고장 분류(Fault Classification), 이상 탐지(Anomaly Detection), 잔여 유효 수명 추정(Remaining Useful Life Estimation, RUL)을 지원할 수 있다. 그러나 신뢰할 수 있는 배포(Reliable Deployment)를 위해서는 다양한 운영 조건(Operating Condition)에서의 검증(Validation)이 필요하다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)에서 자기지도 시간적 학습(Self-Supervised Temporal Learning)은 관성 센서(Inertial Sensor), 카메라(Camera), 라이다(LiDAR), 모터 제어기(Motor Controller), 측위 시스템(Positioning System)으로부터 획득되는 연속적 관측값(Continuous Observation)을 활용할 수 있다. 예측형 학습 목표(Predictive Objective)와 공동 임베딩 학습 목표(Joint-Embedding Objective)는 움직임 패턴(Motion Pattern), 센서 간 의존성(Cross-Sensor Dependency), 환경 동역학(Environmental Dynamics)을 포착할 수 있다. 이러한 표현은 광범위한 수동 주석 없이 위치 추정(Localization), 궤적 예측(Trajectory Prediction), 센서 융합(Sensor Fusion), 세계 모델링(World Modeling)을 지원할 수 있다.

시계열 SSL의 평가(Evaluation)는 사전학습 성능(Pretraining Performance)과 하위 과제 표현 품질(Downstream Representation Quality)을 모두 검토해야 한다. 미래 예측 오차(Forecasting Error), 재구성 정확도(Reconstruction Accuracy), 분류 성능(Classification Performance), 이상 탐지 지표(Anomaly Detection Metric)는 상호 보완적인 평가(Complementary Assessment)를 제공한다. 중첩된 윈도우(Overlapping Window) 또는 반복되는 운영 시퀀스(Repeated Operating Sequence)가 일반화 성능(Generalization Performance)에 대한 잘못된 추정 결과를 초래할 수 있으므로 시간순 데이터셋 분할(Chronological Dataset Partitioning)과 장비 단위 분리(Equipment-Level Separation)가 중요하다.

비정상성(Nonstationarity)은 순차적 관측값의 통계적 특성(Statistical Characteristic)이 시간에 따라 변화할 수 있기 때문에 시계열 SSL의 주요 한계(Limitation)로 작용한다. 장비 열화(Equipment Degradation), 계절적 변화(Seasonal Variation), 환경적 교란(Environmental Disturbance), 운영상의 변화(Operational Change)는 데이터 분포 변화(Distribution Shift)를 발생시킬 수 있다. 적응형 미세조정(Adaptive Fine-Tuning), 지속학습(Continual Learning), 표현 모니터링(Representation Monitoring)은 모델의 유용성을 유지하는 데 도움을 줄 수 있지만, 이러한 메커니즘은 망각(Forgetting)과 불안정한 적응(Unstable Adaptation)을 방지하기 위한 보호 메커니즘(Safeguard)을 요구한다.

궁극적으로 시계열 데이터를 위한 자기지도학습은 시간적 관계(Temporal Relationship)를 감독 정보(Supervisory Information)의 근본적인 원천으로 정립한다. 예측형 학습 목표(Predictive Objective), 생성형 학습 목표(Generative Objective), 공동 임베딩 학습 목표(Joint-Embedding Objective)를 적절한 시간적 아키텍처(Temporal Architecture)와 결합함으로써 SSL은 동적 과정(Dynamic Process)에 대한 전이 가능한 표현(Transferable Representation)을 지원한다. 그 효과성은 데이터 품질(Data Quality), 시간적 해상도(Temporal Resolution), 학습 목표 설계(Objective Design), 실제적인 운영 조건(Realistic Operating Condition) 전반에 걸친 엄격한 검증(Rigorous Validation)에 따라 결정된다.

## 01.08 SSL Applications [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

자기지도학습(Self-Supervised Learning, SSL)은 비레이블 데이터(Unlabeled Data)가 풍부하지만 수동 주석(Manual Annotation)에 많은 비용과 시간이 소요되거나 현실적으로 적용하기 어려운 인공지능 응용 분야(Artificial Intelligence Application)를 위한 다목적 기반(Versatile Foundation)을 제공한다. 이용 가능한 관측값(Observation)으로부터 감독 신호(Supervisory Signal)를 직접 도출함으로써 SSL은 모델이 재사용 가능한 표현(Reusable Representation)을 획득하고 이를 이후 특화된 과제(Specialized Task)에 적응시킬 수 있도록 하며, 레이블링 요구사항(Labeling Requirement)을 줄이고 개발 효율성(Development Efficiency)을 향상한다.

컴퓨터 비전(Computer Vision)에서 SSL은 대규모 비레이블 이미지(Unlabeled Image) 집합으로부터 표현을 학습함으로써 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미적 분할(Semantic Segmentation), 시각 검사(Visual Inspection)를 지원한다. 대조학습(Contrastive Learning)과 마스크 이미지 모델링(Masked Image Modeling)은 인코더(Encoder)가 시각적 구조(Visual Structure)와 문맥적 관계(Contextual Relationship)를 포착하도록 유도한다. 이후 사전학습된 시각 인코더(Pretrained Visual Encoder)는 비교적 작은 레이블 데이터셋(Labeled Dataset)을 활용하여 응용 분야별 인식 요구사항(Application-Specific Recognition Requirement)에 대응하도록 적응시킬 수 있다.

산업용 시각 검사(Industrial Visual Inspection)는 불량 제품(Defective Product)이 정상 제품(Acceptable Product)보다 상대적으로 적게 발생하기 때문에 특히 가치가 높은 응용 분야이다. 자기지도학습 모델(Self-Supervised Model)은 재구성(Reconstruction), 대조학습, 특징 예측(Feature Prediction)을 통해 정상적인 제조 조건(Normal Manufacturing Condition)에 관한 표현을 학습할 수 있다. 이후 학습된 패턴(Learned Pattern)으로부터의 편차(Deviation)는 이상 탐지(Anomaly Detection), 표면 결함 식별(Surface Defect Identification), 자동화된 품질 평가(Automated Quality Assessment)에 활용될 수 있다.

자연어 처리(Natural Language Processing, NLP)에서 SSL은 언어 이해(Language Understanding)와 생성형 언어 모델(Generative Language Model)을 위한 기반을 제공한다. 마스크 언어 모델링(Masked Language Modeling, MLM)과 자기회귀 예측(Autoregressive Prediction)은 신경망(Neural Network)이 대규모 텍스트 집합(Text Collection)으로부터 언어적 구조(Linguistic Structure)와 문맥적 의존성(Contextual Dependency)을 획득할 수 있도록 한다. 사전학습된 언어 표현(Pretrained Language Representation)은 문서 분류(Document Classification), 의미적 검색(Semantic Search), 정보 추출(Information Extraction), 질의응답(Question Answering), 도메인 특화 언어 적응(Domain-Specific Language Adaptation)을 지원한다.

음성 및 오디오 처리(Speech and Audio Processing)는 대응하는 전사 데이터(Transcription Data)나 의미적 주석(Semantic Annotation) 없이도 대량의 기록된 신호(Recorded Signal)를 수집할 수 있으므로 SSL의 이점을 활용할 수 있다. 모델은 은폐된 신호 구간(Concealed Signal Segment)을 예측하거나 관련 오디오 관측값(Audio Observation)을 구별함으로써 음향 표현(Acoustic Representation)을 학습한다. 이러한 표현은 이후 자동 음성 인식(Automatic Speech Recognition, ASR), 화자 식별(Speaker Identification), 환경 소리 분류(Environmental Sound Classification), 음향 이상 탐지(Acoustic Anomaly Detection)를 지원할 수 있다.

산업 모니터링(Industrial Monitoring)에서 SSL은 온도(Temperature), 압력(Pressure), 진동(Vibration), 전류(Electrical Current), 장비 운영 조건(Equipment Operating Condition)에 대한 연속적인 측정값(Continuous Measurement)으로부터 정보성이 높은 표현(Informative Representation)을 추출할 수 있다. 시간적 예측(Temporal Prediction)과 마스크 재구성(Masked Reconstruction)은 모델이 반복적 동작(Recurring Behavior)과 센서 간 의존성(Cross-Sensor Dependency)을 학습하도록 유도한다. 이러한 표현은 제한된 레이블 고장 데이터(Labeled Failure Data)를 활용하여 예지 정비(Predictive Maintenance), 고장 진단(Fault Diagnosis), 운영 상태 모니터링(Operational Condition Monitoring)을 지원한다.

의료 영상 응용 분야(Medical Imaging Application)는 SSL을 활용하여 비레이블 방사선 영상(Unlabeled Radiograph), 컴퓨터 단층촬영 영상(Computed Tomography Scan, CT), 자기공명영상(Magnetic Resonance Image, MRI)으로부터 표현을 학습할 수 있다. 사전학습된 인코더(Pretrained Encoder)는 모델을 질병 분류(Disease Classification), 해부학적 분할(Anatomical Segmentation), 이상 소견 탐지(Abnormality Detection)에 적응시킬 때 필요한 주석 요구사항(Annotation Requirement)을 줄일 수 있다. 그러나 임상 응용 분야(Clinical Application)에서는 엄격한 외부 검증(External Validation), 대표성 있는 데이터셋(Representative Dataset), 개인정보 보호(Privacy Protection), 적절한 의료적 감독(Medical Oversight)이 요구된다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)은 운영 과정에서 시각적 관측값(Visual Observation), 공간적 관측값(Spatial Observation), 시간적 관측값(Temporal Observation), 고유수용성 관측값(Proprioceptive Observation)으로 구성된 대규모 데이터 스트림(Data Stream)을 생성한다. 자기지도 학습 목표(Self-Supervised Objective)는 이러한 관측값을 활용하여 환경 구조(Environmental Structure), 움직임 패턴(Motion Pattern), 센서 관계(Sensor Relationship)를 학습할 수 있다. 학습된 표현은 과제별 안전 검증(Task-Specific Safety Validation)을 전제로 위치 추정(Localization), 장애물 인식(Obstacle Recognition), 궤적 예측(Trajectory Prediction), 물체 조작(Manipulation), 세계 모델링(World Modeling)을 지원할 수 있다.

멀티모달 SSL(Multimodal SSL)은 이미지(Image), 언어(Language), 오디오(Audio), 물리적 센서(Physical Sensor)와 같은 이질적인 정보원(Heterogeneous Information Source)으로부터 획득된 정보를 통합한다. 공동 임베딩 학습 목표(Joint-Embedding Objective)와 교차 모달 예측 목표(Cross-Modal Prediction Objective)는 호환 가능한 표현 공간(Compatible Representation Space) 내부에서 상호 보완적인 관측값(Complementary Observation) 사이의 관계를 구축한다. 이러한 능력은 점차 복잡해지는 지능 시스템(Intelligent System)에서 멀티모달 검색(Multimodal Retrieval), 시각-언어 상호작용(Vision-Language Interaction), 센서 융합(Sensor Fusion), 통합 인지(Integrated Perception)를 지원한다.

원격 탐사(Remote Sensing)와 환경 모니터링(Environmental Monitoring)은 비레이블 위성 영상(Unlabeled Satellite Imagery), 항공 사진(Aerial Photograph), 지리적으로 분산된 센서 측정값(Geographically Distributed Sensor Measurement)의 분석을 통해 SSL의 이점을 활용할 수 있다. 모델은 과거 관측값(Historical Observation)으로부터 공간적 구조(Spatial Structure), 계절적 변화(Seasonal Variation), 환경적 특성(Environmental Characteristic)을 학습할 수 있다. 이러한 표현은 토지 피복 분류(Land-Cover Classification), 농업 모니터링(Agricultural Monitoring), 환경 변화 탐지(Environmental Change Detection), 재난 평가(Disaster Assessment)를 지원한다.

실질적인 응용 프로그램 개발(Application Development)에서 SSL 파이프라인(SSL Pipeline)은 목표 도메인(Target Domain)의 비레이블 관측값을 수집(Collection), 정제(Cleaning), 구성(Organization)하는 과정으로 시작된다. 이후 적절한 변환(Transformation), 마스킹 절차(Masking Procedure), 문맥-목표 관계(Context-Target Relationship)가 자동으로 구성된다. 인코더는 선택된 자기지도 학습 목표를 사용하여 사전학습(Pretraining)되며, 이후 학습된 매개변수(Learned Parameter)는 필요한 경우 레이블이 부여된 예제(Labeled Example)를 활용하여 하위 과제 모델(Downstream Model)로 전이된다.

시각적 분류(Visual Classification)를 위한 실질적인 파이토치(PyTorch) 구현에서는 합성곱 신경망(Convolutional Neural Network, CNN) 또는 비전 트랜스포머(Vision Transformer, ViT)를 인코더로 활용할 수 있다. 사전학습 과정에서는 증강된 이미지 쌍(Augmented Image Pair)이 자동으로 생성되며, 대조 학습 목표(Contrastive Objective)를 사용하여 처리된다. 사전학습 이후에는 투영 헤드(Projection Head)를 제거하고 인코더에 분류 헤드(Classification Head)를 연결하여 보다 작은 레이블 데이터셋을 활용한 지도 미세조정(Supervised Fine-Tuning) 또는 고정 특징 평가(Frozen-Feature Evaluation)를 수행할 수 있다.

시계열 응용 분야(Time-Series Application)에서는 데이터셋 클래스(Dataset Class)가 기록된 센서 스트림(Recorded Sensor Stream)으로부터 과거 입력 윈도우(Historical Input Window)와 이에 대응하는 미래 목표값(Future Target)을 직접 생성할 수 있다. 시간적 인코더(Temporal Encoder)는 미래 예측(Forecasting) 또는 마스크 재구성 학습 목표(Masked Reconstruction Objective)를 통해 예측형 표현(Predictive Representation)을 학습한다. 이후 사전학습된 인코더는 이상 탐지 모델(Anomaly Detection Model)이나 장비 분류 모델(Equipment Classification Model)에 통합될 수 있으며, 시간순 데이터 분할(Chronological Data Partitioning)을 통해 학습과 평가 사이의 정보 누출(Information Leakage)을 방지한다.

응용 프로그램 성능(Application Performance)은 비교 가능한 조건(Comparable Condition)에서 적절한 지도학습 기준 모델(Supervised Baseline) 및 대안적 사전학습 전략(Alternative Pretraining Strategy)과 비교하여 평가되어야 한다. 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), 재구성 오차(Reconstruction Error), 미래 예측 오차(Forecasting Error)는 과제별 측정 지표(Task-Specific Metric)를 제공하며, 레이블 효율성 실험(Label-Efficiency Experiment)은 서로 다른 주석 예산(Annotation Budget)에서 SSL의 이점을 평가한다. 또한 예측 성능(Predictive Performance)과 함께 계산 요구사항(Computational Requirement) 및 배포 지연시간(Deployment Latency)도 고려해야 한다.

SSL 기반 응용 프로그램(SSL-Based Application)을 배포하려면 모델 압축(Model Compression), 하드웨어 호환성(Hardware Compatibility), 분포 변화(Distribution Shift), 운영 신뢰성(Operational Reliability)에 대한 고려가 필요하다. 지식 증류(Knowledge Distillation), 양자화(Quantization), 매개변수 효율적 적응(Parameter-Efficient Adaptation)은 엣지 디바이스(Edge Device)의 자원 요구사항(Resource Requirement)을 감소시킬 수 있다. 지속적인 성능 모니터링(Continuous Performance Monitoring)과 신중하게 검증된 모델 갱신(Validated Model Update)은 환경 조건(Environmental Condition)이나 응용 프로그램 요구사항(Application Requirement)이 변화할 때 표현의 유용성(Representation Usefulness)을 유지하는 데 도움을 준다.

궁극적으로 SSL 응용 분야는 재사용 가능한 표현(Reusable Representation)이 대규모 비레이블 데이터(Large-Scale Unlabeled Data)와 특화된 인공지능 솔루션(Specialized Artificial Intelligence Solution)을 어떻게 연결할 수 있는지를 보여준다. 성공적인 구현(Successful Implementation)은 과제 관련 정보(Task-Relevant Information)를 보존하는 학습 목표의 선택, 대표성 있는 데이터셋의 구성, 하위 과제 성능(Downstream Performance)의 검증에 따라 결정된다. 수동 주석에 대한 의존성을 감소시킴으로써 SSL은 디지털 환경(Digital Environment)과 물리적 환경(Physical Environment) 전반에 걸쳐 확장 가능하고 적응적인 학습(Scalable and Adaptable Learning)을 지원한다.
