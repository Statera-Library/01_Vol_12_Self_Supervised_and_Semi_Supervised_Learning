**Volume 12. Self Supervised and Semi Supervised Learning**

# 06. Pretraining and Finetuning

## 06.00 Pretraining Concept

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

사전학습(Pretraining)은 모델이 특정 다운스트림 작업(Downstream Task)에 적응하기 전에 일반적인 지식(General Knowledge)과 재사용 가능한 표현(Reusable Representation)을 획득하도록 하는 현대 인공지능(Artificial Intelligence)의 핵심 학습 전략이다. 각각의 응용 분야에 대해 무작위로 초기화된 매개변수(Randomly Initialized Parameters)에서 신경망(Neural Network)을 처음부터 학습시키는 대신, 사전학습은 서로 다른 도메인(Domain)의 다양한 학습 목표(Learning Objective)를 지원할 수 있는 공통의 계산 기반(Computational Foundation)을 구축한다.

사전학습의 핵심 동기는 원시 데이터(Raw Data)의 가용성과 정확하게 레이블링된 데이터(Labeled Data)의 가용성 사이에 존재하는 불균형이다. 대량의 이미지(Image), 텍스트(Text), 오디오 녹음(Audio Recording), 비디오(Video), 센서 측정값(Sensor Measurement)은 비교적 쉽게 수집할 수 있지만, 신뢰할 수 있는 주석(Annotation)을 생성하려면 상당한 인적 노력이 필요하다. 사전학습은 이러한 풍부한 데이터 자원(Data Resource)을 활용하여 비용이 많이 드는 수동 감독(Manual Supervision)에 대한 의존성을 감소시킨다.

자기지도학습(Self-Supervised Learning)은 기초 데이터 자체에서 감독 신호(Supervision Signal)를 구성할 수 있기 때문에 사전학습을 위한 효과적인 메커니즘(Mechanism)을 제공한다. 모델은 누락된 정보 예측(Missing Information Prediction), 손상된 입력 복원(Corrupted Input Reconstruction), 관측값 간의 관계 식별(Relationship Identification), 서로 다른 표현의 정렬(Representation Alignment)을 통해 학습할 수 있다. 이러한 학습 목표는 수동으로 할당된 의미적 레이블(Semantic Label) 없이도 신경망이 의미 있는 통계적 구조(Statistical Structure)를 발견하도록 유도한다.

사전학습 과정(Pretraining Process)은 일반적으로 적절한 신경망 아키텍처(Neural Network Architecture), 대표성 있는 데이터세트(Representative Dataset), 학습 목표(Learning Objective)를 선택하는 것에서 시작된다. 모델은 학습 샘플(Training Sample)을 처리하고 예측 오차(Prediction Error) 또는 표현 오차(Representation Error)를 계산하며, 경사 기반 최적화(Gradient-Based Optimization)를 통해 매개변수를 갱신한다. 다양한 학습 사례에 반복적으로 노출됨으로써 신경망은 반복되는 패턴(Recurring Pattern), 문맥적 관계(Contextual Relationship), 계층적 특징(Hierarchical Feature)을 점진적으로 인코딩한다.

대조학습(Contrastive Learning)은 자기지도 사전학습(Self-Supervised Pretraining)의 중요한 접근 방식이다. 대조학습은 관련된 관측값의 표현이 서로 유사해지도록 유도하며, 음성 샘플(Negative Sample)을 사용하는 경우 관련성이 없는 관측값을 구분하도록 한다. 동일한 입력에서 생성된 증강 뷰(Augmented View)를 비교함으로써 모델은 관련성이 낮은 변환에 대한 불변성(Invariance)을 학습하는 동시에 후속 분류(Classification), 검색(Retrieval), 인식(Recognition) 작업에 유용한 정보를 보존할 수 있다.

마스킹 모델링(Masked Modeling)은 입력의 특정 부분을 의도적으로 숨기는 또 다른 대표적인 사전학습 메커니즘이다. 신경망은 사용 가능한 문맥(Context)을 기반으로 누락된 토큰(Token), 이미지 패치(Image Patch), 잠재 표현(Latent Representation)을 예측하도록 학습한다. 이러한 과정은 문맥적 이해(Contextual Understanding)를 촉진하며, 모델이 원본 데이터 분포(Original Data Distribution) 내의 국소적 관측값(Local Observation)과 보다 광범위한 구조 사이의 의존 관계(Dependency)를 포착할 수 있도록 한다.

사전학습은 초기 학습 목표(Initial Learning Objective)와 최종 응용 분야(Final Application) 사이의 관계에서 기존 지도학습(Conventional Supervised Learning)과 차이가 있다. 지도학습 모델은 일반적으로 사전에 정의된 예측 작업(Prediction Task)에 직접 최적화되지만, 사전학습 모델(Pretrained Model)은 초기 단계에서 보다 일반적인 학습 문제를 해결할 수 있다. 이러한 과정을 통해 획득한 매개변수는 이후 특정 다운스트림 응용 분야(Downstream Application)의 요구사항에 따라 재사용되고 적응된다.

사전학습의 효과는 학습된 표현(Learned Representation)의 품질(Quality)과 전이 가능성(Transferability)에 크게 의존한다. 신경망의 초기 계층(Early Layer)은 일반적으로 비교적 보편적인 패턴을 포착하는 반면, 심층 계층(Deeper Layer)은 보다 추상적이거나 문맥 의존적인 정보(Context-Dependent Information)를 인코딩할 수 있다. 그러나 이러한 구조는 아키텍처와 학습 목표에 따라 달라진다. 유용한 표현은 원래의 사전학습 작업에 지나치게 특화되지 않으면서 관련 정보를 보존한다.

대규모 사전학습(Large-Scale Pretraining)은 데이터세트의 다양성(Dataset Diversity), 모델 용량(Model Capacity), 계산 자원(Computational Resource)을 증가시킴으로써 이러한 원리를 확장한다. 이질적인 관측값(Heterogeneous Observation)에 대한 노출은 신경망이 복잡한 관계를 표현하고 다양한 작업에 걸쳐 일반화(Generalization)하는 능력을 향상시킬 수 있다. 그러나 데이터 품질(Data Quality), 학습 목표 설계(Objective Design), 최적화 안정성(Optimization Stability)이 여전히 중요한 요소이므로 학습 규모의 증가가 자동으로 더 우수한 성능을 보장하는 것은 아니다.

사전학습이 완료되면 미세조정(Fine-Tuning)을 통해 모델은 추가적인 학습 데이터를 사용하여 목표 응용 분야(Target Application)에 특화될 수 있다. 전체 미세조정(Full Fine-Tuning)은 사전학습된 매개변수 전체 또는 대부분을 갱신하는 반면, 선형 탐색(Linear Probing)은 기존 표현 네트워크(Representation Network)를 고정하고 경량 예측 계층(Lightweight Prediction Layer)만 학습한다. 이러한 전략은 계산 효율성(Computational Efficiency), 적응 유연성(Adaptation Flexibility), 기존에 획득한 지식의 보존(Knowledge Preservation) 사이에서 서로 다른 균형을 제공한다.

전이학습(Transfer Learning)의 관점에서 사전학습은 관련된 작업과 도메인 사이에서 전이할 수 있는 재사용 가능한 지식(Reusable Knowledge)의 원천을 구축한다. 성공적인 지식 전이(Knowledge Transfer)는 학습된 표현이 목표 데이터 분포(Target Data Distribution)에서도 유효한 구조를 포착할 때 이루어진다. 반면, 원천 환경(Source Environment)과 목표 환경(Target Environment) 사이에 상당한 차이가 존재하면 부정적 전이(Negative Transfer)가 발생할 수 있으며, 이를 해결하기 위해 추가적인 적응(Adaptation)이나 도메인 특화 사전학습(Domain-Specific Pretraining)이 필요할 수 있다.

매개변수 효율적 미세조정(Parameter-Efficient Fine-Tuning)은 적응 과정에서 갱신해야 하는 매개변수의 수를 제한함으로써 사전학습 모델의 실용성을 더욱 향상시킨다. 저랭크 적응(Low-Rank Adaptation, LoRA)과 같은 기술은 기존 모델 가중치(Model Weight)의 대부분을 보존하면서 학습 가능한 구성요소(Trainable Component)를 도입한다. 이러한 접근 방식은 하나의 공통 사전학습 모델이 다수의 특화된 응용 분야를 지원하는 경우 메모리 사용량(Memory Consumption), 학습 비용(Training Cost), 저장 공간 요구사항(Storage Requirement)을 감소시킬 수 있다.

기반 모델(Foundation Model)은 다양한 다운스트림 작업을 지원할 수 있는 범용 아키텍처(General-Purpose Architecture)를 제공함으로써 사전학습의 광범위한 중요성을 보여준다. 대규모 언어 모델(Large Language Model, LLM)은 일반적으로 다음 토큰 예측(Next-Token Prediction)을 통해 언어적 패턴(Linguistic Pattern)과 문맥적 의존 관계(Contextual Dependency)를 획득하며, 멀티모달 모델(Multimodal Model)은 텍스트, 이미지, 오디오 및 기타 정보 원천 사이의 관계를 학습한다. 이러한 모델의 적응 능력(Adaptability)은 학습된 표현의 포괄성과 관련성에 의존한다.

실제 인공지능 엔지니어링(AI Engineering)에서 사전학습은 데이터세트 구성(Dataset Composition), 계산 자원 예산(Computational Budget), 최적화 일정(Optimization Schedule), 체크포인트 저장(Checkpoint Storage), 평가 절차(Evaluation Procedure)에 대한 체계적인 관리를 요구한다. 표현 품질(Representation Quality)은 다운스트림 벤치마크(Downstream Benchmark), 선형 탐색(Linear Probing), 처음부터 학습된 모델(Models Trained from Scratch)과의 비교를 통해 평가되어야 한다. 이러한 평가는 초기 학습 과정이 일반화 성능(Generalization Performance)과 데이터 효율성(Data Efficiency)에서 측정 가능한 개선을 제공하는지 판단하는 데 도움이 된다.

궁극적으로 사전학습은 인공지능 개발(AI Development)을 개별적으로 분리된 작업 특화 학습(Task-Specific Training)에서 재사용 가능한 학습 생명주기(Reusable Learning Lifecycle)로 전환한다. 일반적인 표현 획득(General Representation Acquisition)과 응용 분야별 적응(Application-Specific Adaptation)을 분리함으로써 레이블이 없는 데이터(Unlabeled Data)와 계산 자원을 더욱 효율적으로 활용할 수 있도록 한다. 이러한 패러다임(Paradigm)은 자기지도학습(Self-Supervised Learning), 전이학습(Transfer Learning), 미세조정(Fine-Tuning), 기반 모델(Foundation Model)을 확장 가능한 인공지능 개발(Scalable AI Development)을 위한 통합 프레임워크(Unified Framework) 내에서 연결한다.

## 06.01 Large Scale Pretraining

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 사전학습(Large-Scale Pretraining)은 신경망(Neural Network)이 특정 다운스트림 작업(Downstream Task)에 적응하기 전에 방대하고 다양한 데이터세트(Dataset)를 처리함으로써 범용 표현(General-Purpose Representation)을 획득하는 학습 전략이다. 주요 목표는 광범위한 관측값(Observation)과 응용 도메인(Application Domain)에 걸쳐 복잡한 통계적 관계(Statistical Relationship), 의미적 구조(Semantic Structure), 문맥적 의존 관계(Contextual Dependency)를 포착하는 재사용 가능한 지식 기반(Reusable Knowledge Foundation)을 구축하는 것이다.

대규모 사전학습의 등장은 작업 특화 모델 개발(Task-Specific Model Development)에서 재사용 가능한 인공지능 아키텍처(Reusable AI Architecture)로의 근본적인 전환을 반영한다. 기존 지도학습(Conventional Supervised Learning)은 개별 응용 분야에 상당한 양의 레이블링된 데이터세트(Labeled Dataset)를 요구하는 반면, 대규모 자기지도 사전학습(Large-Scale Self-Supervised Pretraining)은 원시 데이터(Raw Data)에 내재된 정보를 활용한다. 이러한 접근 방식은 데이터 주석 요구사항(Annotation Requirement)을 감소시키고 다양한 다운스트림 작업에 대한 더욱 유연한 적응(Flexible Adaptation)을 지원한다.

대규모 사전학습의 효과는 데이터세트 크기(Dataset Size), 모델 용량(Model Capacity), 계산 자원(Computational Resource) 사이의 상호작용에 의존한다. 더 큰 데이터세트는 모델을 더욱 다양한 패턴에 노출시키며, 증가된 모델 용량은 점점 더 복잡한 관계를 표현할 수 있도록 한다. 계산 자원은 반복적 최적화(Iterative Optimization)를 통해 이러한 관계를 얼마나 광범위하게 탐색할 수 있는지를 결정하므로, 효율적인 학습을 위해서는 균형 잡힌 자원 할당(Balanced Resource Allocation)이 필수적이다.

데이터 다양성(Data Diversity)은 사전학습 모델(Pretrained Model)의 일반화 능력(Generalization Capability)이 학습 과정에서 경험하는 조건의 범위에 의존하기 때문에 특히 중요하다. 이질적인 시각적 장면(Visual Scene), 언어적 표현(Linguistic Expression), 음향 신호(Acoustic Signal), 시간적 관측값(Temporal Observation)을 포함하는 데이터세트는 전이 가능한 특징(Transferable Feature)의 획득을 촉진할 수 있다. 그러나 다양성이나 품질의 개선 없이 데이터 규모(Data Volume)만 증가시키면 데이터 중복성(Data Redundancy)과 바람직하지 않은 통계적 편향(Statistical Bias)이 발생할 수 있다.

따라서 데이터 준비(Data Preparation)는 대규모 사전학습 파이프라인(Large-Scale Pretraining Pipeline)의 핵심 구성요소이다. 원시 데이터세트(Raw Dataset)는 학습 과정에 투입되기 전에 필터링(Filtering), 중복 제거(Deduplication), 정규화(Normalization), 품질 평가(Quality Assessment)를 거쳐야 한다. 손상된 샘플(Corrupted Sample), 과도한 중복 데이터(Excessive Duplication), 관련성이 낮은 정보(Irrelevant Information)를 제거하면 계산 효율성(Computational Efficiency)이 향상되며, 모델이 의미 있는 표현을 획득하는 대신 바람직하지 않은 패턴을 암기할 가능성을 감소시킬 수 있다.

자기지도학습 목표(Self-Supervised Learning Objective)는 대규모 데이터세트가 효과적인 감독 신호(Supervision Signal)로 변환되는 방식을 결정한다. 대조학습(Contrastive Learning)은 관측값 사이의 관계에 따라 표현을 구성하는 반면, 마스킹 모델링(Masked Modeling)은 선택된 입력 구성요소를 숨김으로써 문맥적 예측(Contextual Prediction)을 촉진한다. 자기회귀 학습(Autoregressive Learning)은 시퀀스(Sequence) 내의 후속 요소를 예측하여 모델이 순차적 데이터(Sequential Data)로부터 구조적 및 의미적 의존 관계(Structural and Semantic Dependency)를 획득할 수 있도록 한다.

대규모 대조 사전학습(Large-Scale Contrastive Pretraining)은 의미 있는 표현학습(Representation Learning)을 위해 관측값 사이에 충분한 변동성(Variation)이 필요하므로 다양한 학습 샘플(Training Sample)로부터 이점을 얻는다. 대규모 배치(Large Batch), 메모리 뱅크(Memory Bank), 모멘텀 기반 인코더(Momentum-Based Encoder)는 유용한 정보를 제공하는 비교 샘플(Comparison Sample)에 대한 접근성을 향상시킬 수 있다. 그러나 의미적으로 관련된 관측값을 음성 샘플(Negative Sample)로 잘못 처리하면 표현 공간(Representation Space)이 왜곡될 수 있으므로 샘플링 전략(Sampling Strategy)과 데이터 증강 설계(Augmentation Design)가 중요한 고려사항이 된다.

마스킹 모델링(Masked Modeling)은 부분적으로 관측된 입력(Partially Observed Input)에서 직접 학습 목표값(Learning Target)을 구성함으로써 확장 가능한 대안(Scalable Alternative)을 제공한다. 언어 처리(Language Processing)에서는 모델이 주변 문맥(Surrounding Context)을 사용하여 마스킹된 토큰(Masked Token)을 예측하며, 시각 모델(Visual Model)은 누락된 이미지 패치(Image Patch)를 복원하거나 해당 잠재 표현(Latent Representation)을 예측한다. 적절한 마스킹 비율(Masking Ratio)과 복원 목표값(Reconstruction Target)은 피상적인 국소 패턴(Local Pattern)에 대한 의존보다 문맥적 지식(Contextual Knowledge)의 획득을 촉진한다.

대규모 신경망(Large-Scale Neural Network)을 학습시키기 위해서는 상당한 메모리 사용량(Memory Consumption)과 수치 연산(Numerical Operation)을 지원할 수 있는 계산 인프라(Computational Infrastructure)가 필요하다. 분산 학습(Distributed Training)은 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism)를 통해 여러 가속기(Accelerator)가 협력하도록 한다. 이러한 메커니즘은 계산 작업 부하(Computational Workload)와 모델 매개변수(Model Parameter)를 사용 가능한 하드웨어에 분산하여 개별 장치의 처리 용량을 초과하는 규모의 학습을 수행할 수 있도록 한다.

모델 아키텍처(Model Architecture)와 데이터세트의 규모가 확장될수록 최적화 안정성(Optimization Stability)은 더욱 중요해진다. 학습률 스케줄링(Learning Rate Scheduling), 경사 클리핑(Gradient Clipping), 정규화(Normalization), 적절한 매개변수 초기화(Parameter Initialization)는 장기간의 학습 과정에서 안정적인 수치적 동작(Numerical Behavior)을 유지하도록 지원한다. 혼합 정밀도 연산(Mixed-Precision Computation)은 메모리 요구사항(Memory Requirement)을 감소시키고 수치 연산을 가속할 수 있지만, 오버플로(Overflow)와 언더플로(Underflow)를 방지하기 위해 적절한 정밀도 관리(Precision Management)가 필요하다.

학습 규모(Training Scale)와 모델 성능(Model Performance) 사이의 관계는 경험적 스케일링 법칙(Empirical Scaling Law)을 통해 자주 연구된다. 이러한 관계는 모델 크기(Model Size), 데이터세트 크기(Dataset Size), 계산 자원 예산(Computational Budget)이 증가함에 따라 예측 손실(Predictive Loss)이나 표현 품질(Representation Quality)이 어떻게 변화하는지를 설명한다. 스케일링 법칙(Scaling Law)은 자원 할당(Resource Allocation)에 유용한 지침을 제공하지만, 그 적용 가능성은 아키텍처 가정(Architectural Assumption), 데이터 분포(Data Distribution), 학습 목표(Learning Objective), 관측된 학습 조건(Training Condition)의 범위에 의존한다.

대규모 사전학습을 평가하기 위해서는 기존 학습 손실(Training Loss)의 감소를 모니터링하는 것 이상의 과정이 필요하다. 표현 품질은 선형 탐색(Linear Probing), 다운스트림 미세조정(Downstream Fine-Tuning), 검색 벤치마크(Retrieval Benchmark), 일반화 평가(Generalization Assessment)를 통해서도 검증되어야 한다. 더 작은 사전학습 모델 및 무작위로 초기화된 신경망(Randomly Initialized Network)과의 비교는 추가적인 학습 자원(Training Resource)이 실제 학습 능력(Practical Learning Capability)에서 의미 있는 개선을 제공하는지 판단하는 데 도움이 된다.

대규모 사전학습은 데이터 암기(Memorization), 분포 불균형(Distribution Imbalance), 부정적 전이(Negative Transfer)와 관련된 문제도 발생시킨다. 방대한 데이터세트에서 학습된 모델은 바람직하지 않은 상관관계(Undesirable Correlation)를 재현하거나 지배적인 데이터 범주(Dominant Data Category)에 과도하게 영향을 받을 수 있다. 따라서 실제 일반화(Genuine Generalization)를 데이터 암기 및 벤치마크 특화 성능 개선(Benchmark-Specific Performance Improvement)과 구분하기 위해서는 체계적인 데이터 거버넌스(Data Governance), 데이터 오염 탐지(Contamination Detection), 도메인 특화 평가(Domain-Specific Evaluation)가 필요하다.

기반 모델(Foundation Model)은 단일 사전학습 아키텍처(Pretrained Architecture)가 다수의 특화된 응용 분야를 지원할 수 있다는 점에서 대규모 사전학습의 주요 실용적 성과를 나타낸다. 언어 모델(Language Model), 시각 인코더(Visual Encoder), 멀티모달 시스템(Multimodal System)은 재사용 가능한 표현을 획득하며, 이후 전체 미세조정(Full Fine-Tuning), 선형 탐색(Linear Probing), 매개변수 효율적 튜닝(Parameter-Efficient Tuning)을 통해 적응할 수 있다. 이러한 공통 기반(Shared Foundation)은 응용 분야 개발 워크플로(Application Development Workflow) 전반에서 중복되는 학습 노력을 감소시킨다.

산업 환경(Industrial Environment)에서 대규모 사전학습은 제조 시스템(Manufacturing System), 자율 로봇(Autonomous Robot), 검사 장비(Inspection Equipment), 분산 센서(Distributed Sensor)에서 축적된 운영 데이터(Operational Data)를 활용할 수 있다. 일상적인 운영 과정에서 수집되는 레이블이 없는 관측값(Unlabeled Observation)은 표현학습을 위한 가치 있는 기회를 제공한다. 도메인 특화 사전학습(Domain-Specific Pretraining)은 레이블링된 학습 사례가 제한적이고 기존 지도학습의 비용이 높은 특수 환경(Specialized Environment)에 대한 적응 능력을 향상시킬 수 있다.

대규모 사전학습의 경제적 타당성(Economic Feasibility)은 초기 계산 자원 투자(Initial Computational Investment)와 다운스트림 응용 분야 전반에 걸친 장기적인 재사용(Long-Term Reuse) 사이의 균형에 의존한다. 범용 모델(General-Purpose Model)을 학습시키는 데 상당한 인프라와 에너지 소비(Energy Consumption)가 필요할 수 있지만, 후속 적응(Subsequent Adaptation)은 대체로 훨씬 적은 자원으로 수행할 수 있다. 따라서 대규모 사전학습은 데이터 획득(Data Acquisition), 표현학습(Representation Learning), 모델 적응(Model Adaptation), 실제 배포(Practical Deployment)를 연결하는 확장 가능한 학습 생명주기(Scalable Learning Lifecycle)를 구축한다.

## 06.02 Finetuning Strategies

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

미세조정(Fine-Tuning)은 사전학습된 신경망(Pretrained Neural Network)의 학습된 매개변수(Learned Parameter)를 수정하거나 추가적인 학습 가능 구성요소(Trainable Component)를 도입하여 특정 다운스트림 작업(Downstream Task)에 적응시키는 과정이다. 무작위로 초기화된 가중치(Randomly Initialized Weight)에서 모든 관련 지식을 획득하는 대신, 미세조정은 사전학습(Pretraining) 과정에서 구축된 표현(Representation)을 활용한다. 이러한 접근 방식은 레이블링된 데이터(Labeled Data)가 제한적인 상황에서 학습 효율성(Learning Efficiency)을 향상시키고, 주석 요구사항(Annotation Requirement)을 감소시키며, 일반화 성능(Generalization Performance)을 개선할 수 있다.

적절한 미세조정 전략(Fine-Tuning Strategy)의 선택은 사전학습 도메인(Pretraining Domain)과 목표 도메인(Target Domain) 사이의 관계, 레이블링된 샘플(Labeled Sample)의 가용성, 적응 과정에 할당된 계산 자원(Computational Resource)에 의존한다. 다양한 데이터세트(Dataset)에서 사전학습된 모델은 일반적으로 전이 가능한 표현(Transferable Representation)을 제공하지만, 필요한 적응 수준(Level of Adaptation)은 입력 분포(Input Distribution), 의미적 구조(Semantic Structure), 다운스트림 예측 목표(Downstream Prediction Objective)의 차이에 따라 달라진다.

전체 미세조정(Full Fine-Tuning)은 다운스트림 학습(Downstream Training) 과정에서 사전학습 모델(Pretrained Model)의 모든 학습 가능한 매개변수를 갱신하는 포괄적인 적응 전략(Comprehensive Adaptation Strategy)이다. 기존 예측 헤드(Prediction Head)는 일반적으로 작업 특화 출력 계층(Task-Specific Output Layer)으로 교체되거나 확장되며, 경사(Gradient)는 전체 신경망에 걸쳐 전파된다. 이를 통해 일반적인 표현(General Representation)과 고수준 의미적 특징(High-Level Semantic Feature)을 모두 목표 응용 분야(Target Application)의 요구사항에 맞게 조정할 수 있다.

전체 미세조정의 주요 장점은 사전학습된 표현(Pretrained Representation)을 익숙하지 않은 작업과 특수한 데이터 분포(Specialized Data Distribution)에 적응시키는 유연성(Flexibility)이다. 충분한 레이블링된 학습 사례가 제공되는 경우 전체 신경망을 갱신함으로써 다운스트림 학습 목표(Downstream Learning Objective)에 더욱 밀접하게 정렬된 표현을 생성할 수 있다. 이러한 능력은 목표 도메인이 기존 사전학습 환경(Pretraining Environment)과 상당한 차이를 보이는 경우 특히 유용하다.

그러나 전체 미세조정은 대량의 매개변수에 대한 경사(Gradient)와 최적화기 상태(Optimizer State)를 유지해야 하므로 상당한 계산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시킨다. 대규모 사전학습 아키텍처(Large-Scale Pretrained Architecture)는 특수 가속기(Specialized Accelerator), 분산 학습(Distributed Training), 메모리 최적화 기술(Memory Optimization Technique)을 요구할 수 있다. 또한 다운스트림 데이터세트(Downstream Dataset)의 규모가 비교적 작거나 충분한 다양성이 부족한 경우 모든 매개변수를 갱신하면 과적합(Overfitting)의 위험이 증가한다.

파국적 망각(Catastrophic Forgetting)은 전체 미세조정에서 발생하는 또 다른 중요한 문제이다. 사전학습된 매개변수를 과도하게 수정하면 초기 학습 단계(Initial Learning Stage)에서 획득한 유용한 표현이 저하될 수 있다. 낮은 학습률(Learning Rate), 적절한 규제화(Regularization), 조기 종료(Early Stopping), 제어된 학습 일정(Controlled Training Schedule)은 불필요한 표현 성능 저하(Representation Degradation) 없이 모델이 작업 특화 능력(Task-Specific Capability)을 획득하도록 지원하는 동시에 전이 가능한 지식(Transferable Knowledge)을 보존하는 데 도움이 된다.

계층별 학습률 감쇠(Layer-Wise Learning Rate Decay)는 전체 미세조정 과정에서 매개변수 적응(Parameter Adaptation)의 범위를 제어하는 실용적인 메커니즘(Mechanism)을 제공한다. 초기 계층(Early Layer)에는 광범위하게 활용할 수 있는 특징을 보존하기 위해 더 낮은 학습률을 적용할 수 있으며, 후반 계층(Later Layer)과 새롭게 초기화된 예측 헤드에는 더 큰 갱신을 적용할 수 있다. 이러한 전략은 표현 보존(Representation Preservation)과 작업 특화(Task Specialization) 사이의 균형을 구축할 수 있지만, 그 효과는 아키텍처(Architecture)와 목표 도메인에 의존한다.

선형 탐색(Linear Probing)은 사전학습된 특징 추출기(Pretrained Feature Extractor)의 매개변수를 고정하는 근본적으로 다른 미세조정 전략이다. 학습 가능한 선형 예측 계층(Trainable Linear Prediction Layer)을 추출된 표현(Extracted Representation)에 연결하고, 레이블링된 다운스트림 학습 사례를 사용하여 최적화한다. 기반 표현 네트워크(Underlying Representation Network)가 변경되지 않으므로 선형 탐색은 기존 특징 공간(Feature Space)이 목표 예측 작업(Target Prediction Task)을 얼마나 효과적으로 지원하는지 측정할 수 있다.

선형 탐색의 계산적 장점(Computational Advantage)은 제한된 수의 학습 가능한 매개변수에서 비롯된다. 고정된 인코더(Frozen Encoder)를 통한 경사 전파(Gradient Propagation)가 필요하지 않으므로 일반적으로 전체 미세조정보다 적은 메모리와 계산 연산(Computational Operation)을 요구한다. 학습 과정 전체에서 입력 변환(Input Transformation)과 인코더 출력(Encoder Output)이 고정된 상태로 유지되는 경우, 사전에 계산된 특징 임베딩(Precomputed Feature Embedding)을 활용하여 실험 과정을 더욱 가속할 수 있다.

선형 탐색은 표현 품질(Representation Quality)에 대한 통제된 평가(Controlled Assessment)를 제공하기 때문에 자기지도학습(Self-Supervised Learning)의 평가 프로토콜(Evaluation Protocol)로도 널리 활용된다. 단순한 선형 분류기(Linear Classifier)를 사용하여 높은 다운스트림 성능(Downstream Performance)을 달성한다는 것은 사전학습된 특징 공간에 선형 결정 경계(Linear Decision Boundary)를 통해 활용할 수 있는 유용한 작업 관련 정보(Task-Related Information)가 포함되어 있음을 의미한다. 그러나 낮은 선형 평가 성능(Linear Evaluation Performance)이 반드시 학습된 표현의 근본적인 부적절성을 의미하는 것은 아니다.

선형 탐색의 주요 한계는 기반 특징 추출 과정(Underlying Feature Extraction Process)을 수정할 수 없다는 점이다. 사전학습된 표현이 다운스트림 작업에 필수적인 특성을 포착하지 못하는 경우 선형 예측 계층만 최적화하는 것으로는 충분하지 않을 수 있다. 특수 산업 이미지(Specialized Industrial Imagery), 일반적이지 않은 센서 측정값(Unusual Sensor Measurement), 도메인 특화 언어 표현(Domain-Specific Linguistic Expression)은 부분 미세조정(Partial Fine-Tuning)이나 전체 미세조정을 통한 더욱 심층적인 표현 적응(Representation Adaptation)을 요구할 수 있다.

부분 미세조정(Partial Fine-Tuning)은 나머지 사전학습된 매개변수를 보존하면서 특정 계층의 고정을 선택적으로 해제하는 중간 전략(Intermediate Strategy)을 제공한다. 이러한 접근 방식은 전체 미세조정의 완전한 계산 비용(Computational Cost)을 발생시키지 않으면서 작업 관련 표현(Task-Relevant Representation)을 수정할 수 있도록 한다. 점진적 고정 해제(Progressive Unfreezing)는 예측 헤드에서 시작하여 이후 선택된 심층 계층(Deeper Layer)이나 초기 신경망 계층의 매개변수 갱신을 활성화함으로써 적응 범위를 점진적으로 확장할 수 있다.

미세조정의 실제 구현(Practical Implementation)은 사전학습 모델 체크포인트(Pretrained Model Checkpoint)를 불러오고 다운스트림 작업에 적합한 예측 헤드를 구성하는 것에서 시작된다. 분류(Classification)의 경우 출력 차원(Output Dimension)은 일반적으로 목표 클래스(Target Class)의 수에 대응하며, 회귀(Regression)의 경우 예측 대상 변수(Predicted Variable)에 적합한 출력이 필요하다. 입력 전처리(Input Preprocessing)는 목표 데이터세트(Target Dataset)의 특성을 수용하는 동시에 사전학습된 아키텍처와의 호환성(Compatibility)을 유지해야 한다.

전체 미세조정 구현(Full Fine-Tuning Implementation)에서는 모델 매개변수에 대한 경사 계산(Gradient Computation)을 활성화하고 이를 최적화기 구성(Optimizer Configuration)에 포함한다. 학습 루프(Training Loop)는 순전파(Forward Propagation)를 수행하고, 작업 특화 손실(Task-Specific Loss)을 계산하며, 역전파(Backpropagation)를 실행하고, 학습 가능한 매개변수를 갱신한다. 안정적이고 재현 가능한 적응(Reproducible Adaptation)을 지원하기 위해 검증 지표(Validation Metric), 학습률 일정(Learning Rate Schedule), 체크포인트 관리(Checkpoint Management), 조기 종료 메커니즘(Early Stopping Mechanism)을 통합해야 한다.

선형 탐색의 경우 사전학습된 인코더 매개변수(Pretrained Encoder Parameter)는 경사 기반 최적화(Gradient-Based Optimization)에서 제외되며, 선형 예측 헤드(Linear Prediction Head)만 갱신된다. 인코더는 정규화 통계(Normalization Statistics)와 확률적 계층 동작(Stochastic Layer Behavior)의 의도하지 않은 변경을 방지하기 위해 일반적으로 평가 모드(Evaluation Mode)에서 동작해야 한다. 특징 추출(Feature Extraction)은 경사 추적(Gradient Tracking) 없이 수행할 수 있으며, 이를 통해 사전학습된 표현을 고정된 상태로 유지하면서 메모리 사용량(Memory Consumption)을 감소시킬 수 있다.

미세조정 전략을 신뢰성 있게 비교하기 위해서는 일관된 데이터세트 분할(Dataset Partition), 평가 지표(Evaluation Metric), 문서화된 최적화 자원 예산(Optimization Budget)이 필요하다. 전체 미세조정(Full Fine-Tuning), 부분 미세조정(Partial Fine-Tuning), 선형 탐색(Linear Probing)은 예측 정확도(Predictive Accuracy), 학습 소요 시간(Training Duration), 메모리 사용량(Memory Consumption), 일반화 성능(Generalization Performance)에 따라 평가되어야 한다. 궁극적으로 적절한 전략의 선택은 적응 유연성(Adaptation Flexibility), 표현 보존(Representation Preservation), 계산 효율성(Computational Efficiency), 다운스트림 응용 분야의 요구사항(Downstream Application Requirement) 사이에서 균형을 확보하는 과정이다.

## 06.03 Transfer Learning View

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

전이학습(Transfer Learning)은 사전학습(Pretraining) 과정에서 획득한 지식이 서로 다른 다운스트림 작업(Downstream Task)을 해결하기 위해 어떻게 재사용될 수 있는지를 이해하는 개념적 프레임워크(Conceptual Framework)를 제공한다. 모든 학습 문제를 독립적인 최적화 과정(Independent Optimization Process)으로 취급하는 대신, 전이학습은 하나의 학습 환경(Learning Environment)에서 발견된 유용한 표현(Representation), 통계적 관계(Statistical Relationship), 구조적 패턴(Structural Pattern)이 다른 환경에서도 유효할 수 있다고 가정한다.

자기지도학습(Self-Supervised Learning)의 관점에서 사전학습은 대규모의 레이블이 없는 데이터(Unlabeled Data)에서 의미 있는 정보를 추출함으로써 전이 가능한 지식(Transferable Knowledge)의 원천을 구축한다. 후속 적응 단계(Adaptation Stage)는 이러한 표현을 특화하기 위해 작업 특화 감독(Task-Specific Supervision)을 도입한다. 이러한 분리는 인공지능 시스템(Artificial Intelligence System)이 풍부한 원시 관측값(Raw Observation)을 활용하는 동시에 수동으로 주석이 지정된 다운스트림 데이터세트(Manually Annotated Downstream Dataset)에 대한 의존성을 감소시킬 수 있도록 한다.

전이학습은 원천 도메인(Source Domain)과 목표 도메인(Target Domain), 그리고 원천 작업(Source Task)과 목표 작업(Target Task)을 구분한다. 도메인(Domain)은 입력 특징 공간(Input Feature Space)과 이에 관련된 확률 분포(Probability Distribution)를 설명하는 반면, 작업(Task)은 예측 목표(Prediction Objective)를 정의한다. 원천 도메인이나 원천 작업에서 학습된 관계가 목표 학습 문제(Target Learning Problem)를 해결하기 위한 유용한 기반을 제공할 때 지식 전이(Knowledge Transfer)는 가치를 갖는다.

기존 지도 전이학습(Conventional Supervised Transfer Learning)에서는 원천 모델(Source Model)이 사전에 정의된 예측 목표와 관련된 레이블링된 학습 사례(Labeled Example)를 사용하여 학습된다. 자기지도 전이학습(Self-Supervised Transfer Learning)에서는 대조학습(Contrastive Learning), 마스킹 모델링(Masked Modeling), 예측 학습(Predictive Learning)을 통해 데이터 자체에서 감독 신호(Supervision Signal)가 생성된다. 이러한 차이는 사전학습 모델(Pretrained Model)이 수동으로 정의된 의미적 범주(Semantic Category)의 집합에 제한되지 않고 표현을 획득할 수 있도록 한다.

표현 전이(Representation Transfer)는 사전학습 모델이 다운스트림 학습(Downstream Learning)을 지원하는 핵심 메커니즘(Mechanism)이다. 신경망(Neural Network)은 원시 관측값을 기초 데이터(Underlying Data)의 의미 있는 특성을 인코딩하는 내부 특징 공간(Internal Feature Space)으로 변환한다. 이러한 표현이 여러 작업에 관련된 정보를 보존하는 경우 다운스트림 모델(Downstream Model)은 제한된 학습 사례에서 동일한 패턴을 반복적으로 발견하는 대신 이전에 학습된 구조(Previously Learned Structure)를 활용할 수 있다.

표현의 전이 가능성(Representation Transferability)은 신경망 아키텍처(Network Architecture), 계층(Layer), 학습 목표(Learning Objective)에 따라 달라진다. 초기 계층(Early Layer)은 일반적으로 광범위하게 적용할 수 있는 특성을 포착하는 반면, 심층 계층(Deeper Layer)은 더욱 특화된 의미적 관계(Specialized Semantic Relationship)를 인코딩할 수 있다. 그러나 이러한 계층 구조(Hierarchy)는 특히 현대 트랜스포머 아키텍처(Transformer Architecture)에서 보편적으로 적용되는 것은 아니다. 개별 계층에 대한 평가를 통해 특정 다운스트림 작업에 가장 적합한 표현을 식별할 수 있다.

긍정적 전이(Positive Transfer)는 원천 학습 환경(Source Learning Environment)에서 획득한 지식이 목표 환경(Target Environment)의 성능(Performance), 수렴 속도(Convergence Speed), 데이터 효율성(Data Efficiency)을 향상시킬 때 발생한다. 예를 들어, 사전학습된 시각 인코더(Pretrained Visual Encoder)는 이미지 분류(Image Classification), 객체 탐지(Object Detection), 분할(Segmentation)에 유용한 표현을 제공할 수 있다. 이러한 개선은 다운스트림 예측 목표가 기존 사전학습 목표(Pretraining Objective)와 다르더라도 학습된 특징(Learned Feature)이 여전히 유용할 수 있음을 보여준다.

부정적 전이(Negative Transfer)는 원천 지식(Source Knowledge)이 목표 환경에서의 효과적인 학습을 방해할 때 발생한다. 데이터 분포(Data Distribution), 의미적 범주(Semantic Category), 센서 특성(Sensor Characteristic), 환경 조건(Environmental Condition)의 차이로 인해 사전학습된 표현이 관련성이 낮은 패턴(Irrelevant Pattern)을 강조할 수 있다. 부정적 전이를 탐지하려면 처음부터 학습된 모델(Models Trained from Scratch)과의 비교 및 대표적인 운영 조건(Representative Operating Condition) 전반에 걸친 다운스트림 성능(Downstream Performance)의 면밀한 검토가 필요하다.

도메인 적응(Domain Adaptation)은 원천 도메인과 목표 도메인이 서로 관련된 학습 목표를 공유하면서도 상이한 통계적 분포(Statistical Distribution)를 나타내는 상황을 다룬다. 목표 도메인의 관측값(Target-Domain Observation)을 활용한 추가적인 자기지도 사전학습(Self-Supervised Pretraining)은 지도 미세조정(Supervised Fine-Tuning)이 시작되기 전에 이러한 차이를 감소시키는 데 도움이 된다. 이러한 접근 방식은 레이블이 없는 목표 도메인 데이터가 풍부하지만 신뢰할 수 있는 작업 특화 주석(Task-Specific Annotation)이 제한적인 경우 특히 유용하다.

미세조정(Fine-Tuning)은 사전학습된 표현과 다운스트림 목표를 연결하는 실용적인 적응 메커니즘(Practical Adaptation Mechanism)이다. 전체 미세조정(Full Fine-Tuning)은 전체 신경망을 수정하는 반면, 부분 미세조정(Partial Fine-Tuning)은 선택된 구성요소만 갱신하고 나머지 매개변수(Parameter)를 보존한다. 선형 탐색(Linear Probing)은 사전학습된 인코더(Pretrained Encoder)를 고정하고 경량 예측 계층(Lightweight Prediction Layer)을 최적화함으로써 전이 가능한 정보(Transferable Information)의 활용 가능성을 평가하기 위한 통제된 방법을 제공한다.

매개변수 효율적 튜닝(Parameter-Efficient Tuning)은 대규모 사전학습 아키텍처(Large-Scale Pretrained Architecture)의 기존 매개변수 대부분을 수정하지 않고 적응시킴으로써 전이학습 프레임워크(Transfer Learning Framework)를 확장한다. 저랭크 적응(Low-Rank Adaptation, LoRA)과 같은 기술은 특정 응용 분야에 맞게 모델 동작(Model Behavior)을 조정하는 비교적 작은 학습 가능 구성요소(Trainable Component)를 도입한다. 이러한 접근 방식은 여러 다운스트림 작업이 공통의 사전학습 기반(Pretrained Foundation)을 공유하면서 개별적이고 계산 효율적인 적응 매개변수(Adaptation Parameter)를 유지할 수 있도록 한다.

전이학습은 유용한 사전학습 표현이 허용 가능한 다운스트림 성능을 달성하는 데 필요한 레이블링된 학습 사례의 수를 감소시킬 수 있으므로 샘플 효율성(Sample Efficiency)과 밀접하게 관련된다. 기본적인 구조(Fundamental Structure)와 작업 특화 관계(Task-Specific Relationship)를 동시에 학습하는 대신, 목표 모델(Target Model)은 특화된 예측 요구사항(Specialized Prediction Requirement)에 집중할 수 있다. 그러나 이러한 이점의 크기는 전이된 지식(Transferred Knowledge)의 관련성(Relevance)과 품질(Quality)에 의존한다.

멀티모달 사전학습(Multimodal Pretraining)은 텍스트(Text), 이미지(Image), 오디오(Audio), 기타 정보 원천(Information Source) 사이의 관계를 구축함으로써 개별 데이터 모달리티(Data Modality)를 넘어 전이학습을 확장한다. 공유 표현 공간(Shared Representation Space)은 교차 모달 검색(Cross-Modal Retrieval), 의미적 인식(Semantic Recognition), 통합 인식(Integrated Perception)이 필요한 다운스트림 응용 분야를 지원할 수 있다. 성공적인 멀티모달 전이(Multimodal Transfer)는 목표 작업의 구체적인 정보 요구사항(Information Requirement)을 수용하면서 모달리티 사이의 의미 있는 관계를 보존하는 데 의존한다.

산업 인공지능(Industrial Artificial Intelligence)에서 전이학습은 범용 모델(General-Purpose Model)을 특수 운영 환경(Specialized Operating Environment)에 적응시키기 위한 실용적인 접근 방식을 제공한다. 대규모 시각 또는 센서 데이터세트(Visual or Sensor Dataset)에서 사전학습된 모델은 결함 검사(Defect Inspection), 예지보전(Predictive Maintenance), 로봇 인식(Robotic Perception), 자율주행(Autonomous Navigation)에 적응할 수 있다. 장비 특성(Equipment Characteristic), 환경 변동성(Environmental Variability), 운영 제약조건(Operational Constraint)을 수용하기 위해 추가적인 도메인 특화 학습(Domain-Specific Learning)이 필요할 수 있다.

전이학습의 평가는 서로 다른 적응 전략(Adaptation Strategy), 레이블링된 데이터의 양(Labeled Data Quantity), 목표 도메인 조건(Target-Domain Condition)에 대한 체계적인 비교를 요구한다. 평가 지표(Evaluation Metric)에는 예측 성능(Predictive Performance), 수렴 동작(Convergence Behavior), 계산 비용(Computational Cost), 분포 변화(Distribution Shift)에 대한 강건성(Robustness)이 포함되어야 한다. 점진적으로 증가하는 규모의 레이블링된 데이터세트를 사용하여 구성한 학습 곡선(Learning Curve)은 사전학습된 표현이 무작위로 초기화된 모델(Randomly Initialized Model)과 비교하여 샘플 효율성을 일관되게 향상시키는지 보여줄 수 있다.

궁극적으로 전이학습의 관점(Transfer Learning Perspective)은 자기지도 사전학습(Self-Supervised Pretraining), 표현학습(Representation Learning), 미세조정(Fine-Tuning), 기반 모델(Foundation Model)을 통합된 학습 생명주기(Unified Learning Lifecycle) 내에서 연결한다. 일반적인 지식(General Knowledge)은 광범위한 초기 학습(Initial Training)을 통해 획득되며, 이후 목표 지향적 적응(Targeted Adaptation)을 통해 특화된다. 이러한 프레임워크는 도메인 특화 요구사항(Domain-Specific Requirement)을 수용하면서 재사용 가능한 표현(Reusable Representation)을 보존함으로써 다양한 응용 분야에서 확장 가능하고(Scalable), 자원 효율적이며(Resource-Efficient), 적응 가능한(Adaptable) 인공지능 시스템을 지원한다.

## 06.04 Parameter Efficient Tuning

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

매개변수 효율적 튜닝(Parameter-Efficient Tuning)은 대규모 사전학습 신경망(Large Pretrained Neural Network)의 매개변수 중 일부만 갱신하면서 특정 작업에 특화하도록 설계된 적응 전략(Adaptation Strategy)이다. 전체 미세조정(Full Fine-Tuning)을 통해 전체 아키텍처를 수정하는 대신, 이러한 접근 방식은 대부분의 사전학습 가중치(Pretrained Weight)를 보존하고 경량 학습 가능 구성요소(Lightweight Trainable Component)를 도입하거나 선택한다. 주요 목표는 계산 및 저장 요구사항(Computational and Storage Requirement)을 감소시키면서 효과적인 다운스트림 적응(Downstream Adaptation)을 달성하는 것이다.

매개변수 효율적 튜닝의 필요성은 현대 사전학습 아키텍처(Pretrained Architecture)의 크기와 복잡성이 증가하는 데서 비롯된다. 수십억 개의 매개변수(Parameter)를 갱신하려면 상당한 가속기 메모리(Accelerator Memory), 계산 자원(Computational Resource), 최적화기 상태(Optimizer State)를 위한 저장 공간이 필요하다. 여러 응용 분야를 위해 전체 미세조정된 모델의 독립적인 복사본(Independent Model Copy)을 유지하면 저장 비용(Storage Cost)이 더욱 증가하므로, 대규모 환경에서 기존 적응 방식(Conventional Adaptation)의 비용은 점점 높아진다.

매개변수 효율적 미세조정(Parameter-Efficient Fine-Tuning, PEFT)은 다운스트림 최적화(Downstream Optimization)에 참여하는 매개변수의 수를 제한하는 여러 기술을 포괄한다. 이러한 기술에는 어댑터 기반 튜닝(Adapter-Based Tuning), 선택적 매개변수 갱신(Selective Parameter Update), 프롬프트 튜닝(Prompt Tuning), 접두사 튜닝(Prefix Tuning), 저랭크 적응(Low-Rank Adaptation)이 포함된다. 각각의 구현 메커니즘(Implementation Mechanism)은 서로 다르지만, 사전학습된 지식(Pretrained Knowledge)을 보존하면서 작업 특화 모델 동작(Task-Specific Model Behavior)을 구현한다는 공통적인 목표를 갖는다.

저랭크 적응(Low-Rank Adaptation, LoRA)은 유용한 가중치 수정(Weight Modification)이 종종 저차원 부분공간(Low-Dimensional Subspace) 내에서 근사될 수 있다는 가정에 기반한 널리 활용되는 매개변수 효율적 튜닝 기술이다. 대규모 사전학습 가중치 행렬(Pretrained Weight Matrix)을 직접 갱신하는 대신, LoRA는 두 개의 작은 학습 가능 행렬(Trainable Matrix)의 곱으로 가중치 수정 사항을 표현한다. 이를 통해 적응 과정(Adaptation Process)에 필요한 매개변수의 수를 상당히 감소시킬 수 있다.

LoRA의 수학적 원리(Mathematical Principle)는 적응된 가중치 행렬(Adapted Weight Matrix)을 기존의 고정된 행렬(Frozen Matrix)과 학습 가능한 저랭크 갱신(Low-Rank Update)의 합으로 표현한다. 기존 행렬의 출력 차원(Output Dimension)이 d이고 입력 차원(Input Dimension)이 k인 경우, 갱신 행렬(Update Matrix)은 각각 d×r 및 r×k 차원을 갖는 두 행렬로 분해될 수 있으며, 여기서 r은 두 기존 차원보다 훨씬 작은 값이다. 이를 통해 학습 가능한 매개변수 수(Trainable Parameter Count)를 d×k에서 r×(d+k)로 감소시킬 수 있다.

LoRA의 랭크 매개변수(Rank Parameter)는 적응 메커니즘(Adaptation Mechanism)의 표현 용량(Expressive Capacity)을 결정한다. 더 작은 랭크(Rank)는 메모리 사용량(Memory Consumption)과 저장 요구사항(Storage Requirement)을 감소시키지만, 구현 가능한 가중치 수정의 복잡성을 제한할 수 있다. 더 큰 랭크는 계산 비용(Computational Cost)을 증가시키는 동시에 더욱 높은 적응 유연성(Adaptation Flexibility)을 제공한다. 따라서 적절한 랭크 선택(Rank Selection)은 모델 아키텍처(Model Architecture), 작업 복잡성(Task Complexity), 사용 가능한 학습 데이터(Training Data), 자원 제약조건(Resource Constraint)에 의존한다.

LoRA는 일반적으로 고정된 사전학습 가중치(Frozen Pretrained Weight)에 대한 저랭크 갱신의 크기를 제어하는 스케일링 계수(Scaling Coefficient)를 포함한다. 표준 수식(Standard Formulation)에서 이러한 계수는 알파(Alpha)를 랭크(Rank)로 나눈 값인 α/r로 표현된다. 일반적으로 하나의 학습 가능 행렬은 무작위 초기화(Random Initialization)를 수행하고 다른 행렬은 영 초기화(Zero Initialization)를 수행한다. 이를 통해 적응된 신경망(Adapted Network)이 학습 초기에 기존 사전학습 모델의 동작을 동일하게 재현하도록 보장한다.

트랜스포머 아키텍처(Transformer Architecture)에서 LoRA는 어텐션 메커니즘(Attention Mechanism) 및 순방향 신경망(Feedforward Network)과 관련된 선형 변환(Linear Transformation)에 적용될 수 있다. 쿼리(Query), 키(Key), 값(Value), 출력 투영 행렬(Output Projection Matrix)은 일반적인 적응 대상(Adaptation Target)이며, 순방향 투영(Feedforward Projection) 역시 저랭크 갱신의 이점을 얻을 수 있다. 적절한 목표 모듈(Target Module)의 선택은 작업 특화 학습(Task-Specific Learning) 과정에서 수정할 수 있는 계산 경로(Computational Pathway)를 결정한다.

LoRA 학습 과정에서 기존 사전학습 매개변수(Pretrained Parameter)는 고정된 상태로 유지되며, 저랭크 행렬(Low-Rank Matrix)과 추가적인 학습 가능 구성요소에 대해서만 경사(Gradient)가 계산된다. 감소된 매개변수 수는 매개변수 경사(Parameter Gradient)와 최적화기 상태(Optimizer State)에 필요한 메모리를 감소시킨다. 그러나 기반 신경망(Underlying Network)을 통한 순전파 연산(Forward Computation)과 활성값 관련 역전파(Activation-Related Backpropagation)는 여전히 필요하므로, 계산 자원 절감(Computational Saving)이 매개변수 감소율(Parameter Reduction)에 직접적으로 비례하는 것은 아니다.

LoRA의 중요한 운영상 장점(Operational Advantage)은 단일 사전학습 모델에 대해 여러 작업 특화 어댑터(Task-Specific Adapter)를 유지할 수 있다는 점이다. 조직은 완전한 모델 복사본(Complete Model Copy)을 저장하는 대신 공유 기반 아키텍처(Shared Base Architecture)를 유지하고 응용 분야의 요구사항에 따라 소형 적응 가중치(Compact Adaptation Weight)를 불러올 수 있다. 또한 호환 가능한 저랭크 갱신(Compatible Low-Rank Update)은 기존 가중치 행렬에 병합(Merging)될 수 있으므로 추론(Inference) 과정에서 추가적인 어댑터 관련 연산(Adapter-Related Operation)을 방지할 수 있다.

어댑터 기반 튜닝(Adapter-Based Tuning)은 고정된 사전학습 신경망의 선택된 계층(Selected Layer)에 소규모 학습 가능 신경망 모듈(Trainable Neural Module)을 삽입하는 또 다른 매개변수 효율적 미세조정 접근 방식이다. 이러한 모듈은 일반적으로 표현을 저차원 공간(Lower-Dimensional Space)으로 투영한 후 기존 차원(Original Dimension)으로 다시 변환하는 병목 아키텍처(Bottleneck Architecture)를 사용한다. 병합된 LoRA 갱신(Merged LoRA Update)과 달리 독립적인 어댑터 모듈(Separate Adapter Module)은 추론 과정에서 추가적인 계산 연산(Computational Operation)을 발생시킬 수 있다.

프롬프트 튜닝(Prompt Tuning)과 접두사 튜닝(Prefix Tuning)은 기존 가중치 행렬을 광범위하게 수정하는 대신 학습 가능한 연속 표현(Trainable Continuous Representation)을 통해 사전학습 아키텍처를 적응시킨다. 프롬프트 튜닝은 일반적으로 학습 가능한 입력 임베딩(Learnable Input Embedding)을 도입하는 반면, 접두사 튜닝은 어텐션 연산(Attention Computation) 내부에 학습 가능한 문맥 벡터(Trainable Contextual Vector)를 제공한다. 이러한 방법은 사전학습 아키텍처의 기반 매개변수(Underlying Parameter)를 보존하면서 모델 동작을 특정 작업의 방향으로 유도할 수 있다.

양자화 저랭크 적응(Quantized Low-Rank Adaptation, QLoRA)은 저랭크 적응과 고정된 사전학습 가중치의 저정밀도 저장(Low-Precision Storage)을 결합하는 기술이다. 기반 모델(Base Model)은 일반적으로 4비트 양자화(Four-Bit Quantization)를 사용하여 표현되며, 학습 가능한 어댑터(Trainable Adapter)와 관련 연산은 더 높은 정밀도(Higher Precision)를 사용한다. 이러한 결합은 가속기 메모리 요구사항(Accelerator Memory Requirement)을 상당히 감소시켜 더욱 제한적인 하드웨어 구성(Hardware Configuration)에서도 대규모 언어 모델(Large Language Model, LLM)의 적응을 수행할 수 있도록 한다.

실용적인 매개변수 효율적 미세조정 구현(Practical PEFT Implementation)은 사전학습 모델을 불러오고 목표 모듈을 식별하며 선택된 적응 기술(Adaptation Technique)을 구성하는 것에서 시작된다. LoRA의 주요 구성 매개변수(Configuration Parameter)에는 랭크(Rank), 스케일링 계수(Scaling Coefficient), 드롭아웃 확률(Dropout Probability), 목표 투영 계층(Target Projection Layer)이 포함된다. 최적화기(Optimizer)에는 의도된 학습 가능 매개변수만 전달되어야 하며, 체크포인트 관리(Checkpoint Management)는 어댑터 가중치(Adapter Weight)와 해당 구성 정보(Configuration)를 관련 기반 모델 식별자(Base Model Identifier)와 함께 보존해야 한다.

매개변수 효율적 튜닝의 평가(Evaluation)는 일관된 실험 조건(Experimental Condition)에서 전체 미세조정(Full Fine-Tuning), 선형 탐색(Linear Probing), 기타 적응 전략과의 체계적인 비교(Systematic Comparison)를 요구한다. 예측 성능(Predictive Performance), 학습 가능한 매개변수 수(Trainable Parameter Count), 최대 메모리 사용량(Peak Memory Consumption), 학습 소요 시간(Training Duration), 추론 지연시간(Inference Latency)은 상호 보완적인 평가 관점(Evaluation Perspective)을 제공한다. 유사한 벤치마크 정확도(Benchmark Accuracy)가 분포 변화(Distribution Shift)에서도 동등한 일반화 성능(Generalization Performance)을 보장하지 않으므로 추가적인 강건성 검증(Robustness Testing)이 필요하다.

매개변수 효율적 튜닝은 사전학습 모델이 언어 처리(Language Processing), 컴퓨터 비전(Computer Vision), 로보틱스(Robotics), 산업 인공지능(Industrial Artificial Intelligence) 전반에서 다수의 특화된 응용 분야를 지원해야 하는 경우 특히 유용하다. 재사용 가능한 기반 지식(Reusable Foundational Knowledge)과 소형 작업 특화 적응 요소(Compact Task-Specific Adaptation)를 분리함으로써 LoRA 및 관련 PEFT 기술은 더욱 확장 가능한 모델 관리(Scalable Model Management)를 가능하게 한다. 궁극적으로 이러한 기술의 효과는 적절한 적응 용량(Adaptation Capacity), 목표 모듈(Target Module), 학습 목표(Training Objective), 배포 구성(Deployment Configuration)의 선택에 의존한다.

## 06.05 Foundation Models

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

기반 모델(Foundation Model)은 다양한 다운스트림 응용 분야(Downstream Application)를 지원할 수 있는 재사용 가능한 표현(Reusable Representation)과 능력(Capability)을 획득하기 위해 광범위한 데이터세트(Broad Dataset)에서 학습된 대규모 기계학습 모델(Large-Scale Machine Learning Model)이다. 개별 작업마다 독립적인 모델을 개발하는 대신, 기반 모델 패러다임(Foundation Model Paradigm)은 공통의 계산 및 표현 기반(Computational and Representational Basis)을 구축하고, 후속 적응(Subsequent Adaptation)을 통해 특화된 인공지능 시스템(Specialized Artificial Intelligence System)을 구성할 수 있도록 한다.

자기지도학습(Self-Supervised Learning)은 대량의 레이블이 없는 데이터(Unlabeled Data)를 의미 있는 학습 신호(Training Signal)로 변환할 수 있으므로 기반 모델 개발에서 핵심적인 역할을 수행한다. 마스킹 예측(Masked Prediction), 대조학습(Contrastive Learning), 자기회귀 모델링(Autoregressive Modeling)과 같은 학습 목표(Learning Objective)를 통해 기반 모델은 초기 학습 단계(Initial Training Stage)에서 광범위한 수동 주석(Manual Annotation)을 요구하지 않고 통계적 관계(Statistical Relationship)와 의미적 구조(Semantic Structure)를 발견한다.

기반 모델의 발전은 작업 특화 기계학습(Task-Specific Machine Learning)에서 범용 표현학습(General-Purpose Representation Learning)으로의 전환을 나타낸다. 기존 지도학습 모델(Traditional Supervised Model)은 제한적으로 정의된 예측 목표(Prediction Objective)에 맞게 최적화되는 반면, 기반 모델은 대규모 사전학습(Large-Scale Pretraining)을 통해 더욱 광범위한 능력을 획득한다. 이러한 능력은 이후 적절한 적응 메커니즘(Adaptation Mechanism)을 통해 다양한 작업(Task), 도메인(Domain), 운영 환경(Operating Environment)으로 전이될 수 있다.

기반 모델의 효과성(Effectiveness)은 사전학습 데이터세트(Pretraining Dataset)의 규모(Scale), 다양성(Diversity), 품질(Quality)에 상당 부분 의존한다. 대규모 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 센서 관측값(Sensor Observation)의 집합은 모델이 수많은 패턴과 관계를 접할 수 있도록 한다. 그러나 데이터 중복(Duplication), 통계적 편향(Statistical Bias), 부정확한 정보(Inaccurate Information), 불충분한 도메인 포괄성(Domain Coverage)은 표현 품질(Representation Quality)을 저하시킬 수 있으므로, 데이터 규모(Data Volume)의 증가만으로 능력 향상이 보장되는 것은 아니다.

모델 아키텍처(Model Architecture)는 기반 모델 개발의 또 다른 핵심 구성요소(Fundamental Component)이다. 트랜스포머 아키텍처(Transformer Architecture)는 어텐션 메커니즘(Attention Mechanism)이 다양한 입력 모달리티(Input Modality)에 걸쳐 문맥적 정보 처리(Contextual Information Processing)와 유연한 표현학습(Flexible Representation Learning)을 지원하기 때문에 널리 채택되고 있다. 합성곱 신경망(Convolutional Neural Network), 상태 공간 모델(State-Space Model), 하이브리드 아키텍처(Hybrid Architecture) 역시 계산 요구사항(Computational Requirement)과 응용 분야의 특성(Application Characteristic)에 따라 효과적인 기반을 제공할 수 있다.

대규모 사전학습은 분산 가속기(Distributed Accelerator), 고속 통신 네트워크(High-Speed Communication Network), 효율적인 데이터 처리 파이프라인(Data Processing Pipeline)을 포함하는 상당한 계산 인프라(Computational Infrastructure)를 요구한다. 모델 병렬화(Model Parallelism), 데이터 병렬화(Data Parallelism), 혼합 정밀도 학습(Mixed-Precision Training), 메모리 최적화 기술(Memory Optimization Technique)은 개별 컴퓨팅 장치(Computing Device)의 처리 용량을 초과하는 아키텍처의 학습을 가능하게 한다. 이러한 메커니즘은 계산 효율성(Computational Efficiency)과 학습 안정성(Training Stability)을 유지하는 데 필수적이다.

언어 기반 모델(Language Foundation Model)은 다음 토큰 예측(Next-Token Prediction)과 마스킹 언어 모델링(Masked Language Modeling)과 같은 학습 목표를 통해 언어적 표현(Linguistic Representation)을 획득한다. 사전학습 과정에서 이러한 모델은 텍스트 데이터(Textual Data) 내의 문법적 구조(Grammatical Structure), 문맥적 관계(Contextual Relationship), 의미적 연관성(Semantic Association), 통계적 패턴(Statistical Pattern)을 학습한다. 후속 적응을 통해 언어 생성(Language Generation), 문서 분류(Document Classification), 정보 추출(Information Extraction), 질의응답(Question Answering), 기타 언어 관련 작업(Language-Related Task)에 적용할 수 있다.

비전 기반 모델(Vision Foundation Model)은 대규모 이미지 및 비디오 사전학습(Image and Video Pretraining)을 통해 전이 가능한 시각적 표현(Transferable Visual Representation)을 획득한다. 대조학습(Contrastive Learning), 마스킹 이미지 모델링(Masked Image Modeling), 교사-학생 학습(Teacher-Student Learning)은 이러한 모델이 공간적 구조(Spatial Structure), 객체 특성(Object Characteristic), 의미적 관계(Semantic Relationship)를 포착할 수 있도록 한다. 이러한 표현은 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation), 깊이 추정(Depth Estimation), 특화된 시각 검사(Specialized Visual Inspection) 응용 분야를 지원할 수 있다.

멀티모달 기반 모델(Multimodal Foundation Model)은 통합된 계산 프레임워크(Unified Computational Framework) 내에서 여러 데이터 모달리티(Data Modality)의 정보를 통합함으로써 표현학습을 확장한다. 이미지-텍스트 정렬(Image-Text Alignment), 교차 모달 예측(Cross-Modal Prediction), 멀티모달 생성 목표(Multimodal Generative Objective)는 이러한 아키텍처가 이질적인 정보 원천(Heterogeneous Information Source) 사이의 관계를 구축할 수 있도록 한다. 이러한 능력은 시각적 질의응답(Visual Question Answering), 교차 모달 검색(Cross-Modal Retrieval), 통합 인식(Integrated Perception), 언어 기반 상호작용(Language-Guided Interaction)을 지원한다.

기반 모델의 적응(Foundation Model Adaptation)은 범용 사전학습 능력(General-Purpose Pretrained Capability)과 구체적인 다운스트림 요구사항(Downstream Requirement)을 연결한다. 전체 미세조정(Full Fine-Tuning), 부분 미세조정(Partial Fine-Tuning), 선형 탐색(Linear Probing), 매개변수 효율적 미세조정(Parameter-Efficient Fine-Tuning)은 서로 다른 수준의 표현 수정(Representation Modification)을 제공한다. 적절한 적응 전략(Adaptation Strategy)을 선택하려면 예측 성능(Predictive Performance), 사용 가능한 학습 데이터(Training Data), 계산 자원(Computational Resource), 이전에 획득한 지식의 보존(Knowledge Preservation) 사이에서 균형을 확보해야 한다.

기반 모델은 제로샷 학습(Zero-Shot Learning)과 퓨샷 학습(Few-Shot Learning) 능력을 나타낼 수도 있으며, 이를 통해 제한적인 작업 특화 학습 사례(Task-Specific Training Example)를 사용하거나 이러한 사례 없이도 특정 작업을 수행할 수 있다. 문맥 내 학습(In-Context Learning)은 일부 아키텍처가 모델 매개변수(Model Parameter)를 수정하지 않고 입력 문맥(Input Context) 내에 제공된 지시사항(Instruction)과 시연 사례(Demonstration)를 통해 예측을 적응시킬 수 있도록 한다. 그러나 이러한 능력은 모델, 작업, 입력 분포(Input Distribution)에 따라 상당한 차이를 나타낸다.

지시 튜닝(Instruction Tuning)과 선호도 기반 후속 학습(Preference-Based Post-Training)은 기반 모델의 동작을 작업 지시사항(Task Instruction) 및 바람직한 상호작용 패턴(Desired Interaction Pattern)에 정렬함으로써 모델을 더욱 개선할 수 있다. 이러한 과정은 자기지도 사전학습(Self-Supervised Pretraining)을 대체하는 것이 아니라 보완한다. 사전학습이 광범위한 표현 능력(Representational Capability)을 구축하는 반면, 후속 학습(Post-Training)은 의도된 응용 환경(Application Environment) 내에서 지시사항 준수(Instruction Following), 응답 관련성(Response Relevance), 동작 일관성(Behavioral Consistency)을 향상시킬 수 있다.

로보틱스(Robotics)와 물리적 인공지능(Physical AI)에서 기반 모델의 적용은 기존 디지털 정보 처리(Digital Information Processing)를 넘어 그 능력을 확장한다. 시각적 관측값(Visual Observation), 언어 지시사항(Language Instruction), 센서 측정값(Sensor Measurement), 로봇 궤적(Robotic Trajectory)을 활용하여 사전학습된 모델은 환경 인식(Environmental Perception), 작업 계획(Task Planning), 행동 생성(Action Generation)을 지원할 수 있다. 그러나 물리적 환경 배포(Physical Deployment)를 위해서는 시간적 일관성(Temporal Consistency), 안전성(Safety), 제어 신뢰성(Control Reliability)에 대한 추가적인 검증(Validation)이 필요하다.

기반 모델은 상속된 편향(Inherited Bias), 신뢰할 수 없는 예측(Unreliable Prediction), 개인정보 보호(Privacy), 지식재산권(Intellectual Property), 계산 지속가능성(Computational Sustainability)과 관련된 중요한 문제를 발생시킨다. 다운스트림 시스템(Downstream System)이 동일한 사전학습 기반(Pretrained Foundation)을 공유하기 때문에 초기 학습 과정에서 형성된 취약점(Weakness)은 수많은 응용 분야로 전파될 수 있다. 따라서 포괄적인 평가(Comprehensive Evaluation), 책임 있는 데이터 거버넌스(Responsible Data Governance), 불확실성 평가(Uncertainty Assessment), 지속적인 모니터링(Continuous Monitoring)은 모델 생명주기(Model Lifecycle) 전반에 걸쳐 필수적이다.

기반 모델의 평가(Foundation Model Evaluation)는 개별 다운스트림 벤치마크(Downstream Benchmark)에서의 성능을 측정하는 것 이상을 요구한다. 일반화 능력(Generalization Capability), 샘플 효율성(Sample Efficiency), 적응 비용(Adaptation Cost), 분포 변화(Distribution Shift)에 대한 강건성(Robustness), 교차 도메인 전이 가능성(Cross-Domain Transferability) 역시 검토되어야 한다. 특화 모델(Specialized Model)과의 비교는 현실적인 자원 및 배포 제약조건(Resource and Deployment Constraint)에서 공유 사전학습 기반이 의미 있는 운영상 이점(Operational Advantage)을 제공하는지 판단하는 데 도움이 된다.

궁극적으로 기반 모델은 자기지도 사전학습(Self-Supervised Pretraining), 표현학습(Representation Learning), 전이학습(Transfer Learning), 다운스트림 적응(Downstream Adaptation)을 통합하는 재사용 가능한 학습 인프라(Reusable Learning Infrastructure)를 구축한다. 기반 모델의 중요성은 단순히 모델 규모(Model Size)를 증가시키는 것이 아니라 이전에 획득한 지식(Previously Acquired Knowledge)이 여러 응용 분야를 지원할 수 있도록 하는 데 있다. 따라서 효과적인 기반 모델 개발은 데이터 품질(Data Quality), 아키텍처 설계(Architectural Design), 계산 확장성(Computational Scalability), 적응 효율성(Adaptation Efficiency), 운영 신뢰성(Operational Reliability) 사이의 조화로운 균형을 요구한다.

## 06.06 Pretraining in LLM

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 언어 모델(Large Language Model, LLM)의 사전학습(Pretraining)은 다양한 자연어 처리 작업(Natural Language Processing Task)에 필요한 기반 언어 능력(Foundational Linguistic Capability)과 표현 능력(Representational Capability)을 구축한다. 대규모 언어 모델은 주로 수동으로 주석이 지정된 학습 사례(Manually Annotated Example)에 의존하는 대신, 자기지도학습(Self-Supervised Learning)을 통해 방대한 텍스트 데이터세트(Textual Dataset)에서 통계적 패턴(Statistical Pattern)을 획득한다. 이러한 과정은 후속 작업 특화 적응(Task-Specific Adaptation)을 지원하는 재사용 가능한 표현(Reusable Representation)의 개발을 가능하게 한다.

언어 모델 사전학습(Language Model Pretraining)의 기본 원리는 텍스트 시퀀스(Textual Sequence)에서 직접 예측 목표(Prediction Target)를 구성하는 것이다. 단어(Word), 하위 단어(Subword), 기타 토큰화된 단위(Tokenized Unit)는 외부 주석(External Annotation)을 요구하지 않고 감독 신호(Supervision Signal)를 제공한다. 누락된 토큰(Missing Token)이나 후속 토큰(Subsequent Token)을 반복적으로 예측함으로써 신경망(Neural Network)은 자연어(Natural Language)에 내재된 문맥적 의존성(Contextual Dependency), 문법적 구조(Grammatical Structure), 의미적 연관성(Semantic Association), 통계적 관계(Statistical Relationship)를 학습한다.

자기회귀 언어 모델링(Autoregressive Language Modeling)은 디코더 전용 트랜스포머 아키텍처(Decoder-Only Transformer Architecture)에서 널리 채택되는 사전학습 목표(Pretraining Objective)이다. 모델은 미래 정보(Future Information)에 대한 접근을 방지하는 인과적 어텐션(Causal Attention)을 사용하여 이전에 관측된 토큰을 기반으로 다음 토큰(Next Token)을 예측한다. 학습 과정은 예측된 토큰 확률(Predicted Token Probability)과 실제 토큰(Actual Token) 사이의 불일치(Discrepancy)를 최소화함으로써 모델이 순차적 언어 표현(Sequential Language Representation)과 텍스트 생성 능력(Text Generation Capability)을 획득할 수 있도록 한다.

마스킹 언어 모델링(Masked Language Modeling, MLM)은 입력 시퀀스(Input Sequence) 내에서 선택된 토큰을 은폐하거나 손상시키는 대안적인 자기지도 학습 목표(Alternative Self-Supervised Objective)를 제공한다. 모델은 주변 문맥 정보(Surrounding Contextual Information)를 활용하여 이러한 토큰을 복원하도록 학습한다. 자기회귀 모델링(Autoregressive Modeling)과 달리 이러한 접근 방식은 사전학습 과정에서 양방향 문맥(Bidirectional Context)을 활용할 수 있으므로 언어 이해(Language Understanding)와 분류 작업(Classification Task)에 사용되는 표현을 개발하는 데 특히 적합하다.

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 손상된 입력(Corrupted Input)으로부터 원래의 텍스트 시퀀스를 복원하는 잡음 제거 목표(Denoising Objective)를 빈번하게 활용한다. 손상 메커니즘(Corruption Mechanism)에는 토큰 마스킹(Token Masking), 구간 제거(Span Removal), 시퀀스 변환(Sequence Transformation)이 포함될 수 있다. 이러한 학습 목표는 모델이 조건부 텍스트 생성(Conditional Text Generation)을 학습하는 동시에 문맥적 표현(Contextual Representation)을 개발하도록 유도하며, 번역(Translation), 요약(Summarization), 구조화된 정보 추출(Structured Information Extraction)과 같은 다운스트림 응용 분야를 지원한다.

토큰화(Tokenization)는 대규모 언어 모델 사전학습에서 필수적인 전처리 단계(Preprocessing Stage)를 구성한다. 원시 텍스트 데이터(Raw Textual Data)는 바이트 쌍 인코딩(Byte Pair Encoding, BPE), 워드피스(WordPiece), 유니그램 언어 모델링(Unigram Language Modeling)과 같은 기술을 사용하여 이산 토큰(Discrete Token)으로 변환된다. 토큰화 전략(Tokenization Strategy)은 어휘 포괄성(Vocabulary Coverage), 시퀀스 길이(Sequence Length), 다국어 표현(Multilingual Representation), 계산 효율성(Computational Efficiency)에 영향을 미치며, 특히 전문 용어(Specialized Terminology)와 다양한 문자 체계(Writing System)를 처리하는 경우 중요한 역할을 수행한다.

사전학습 데이터세트(Pretraining Dataset)의 준비는 체계적인 데이터 수집(Data Collection), 필터링(Filtering), 중복 제거(Deduplication), 정규화(Normalization), 품질 평가(Quality Assessment)를 요구한다. 학습 말뭉치(Training Corpus)에는 도서(Book), 기술 문서(Technical Documentation), 과학 출판물(Scientific Publication), 웹사이트(Website), 프로그래밍 코드(Programming Code)가 포함될 수 있다. 신중한 데이터세트 구성(Dataset Construction)은 바람직하지 않은 편향(Undesirable Bias), 반복 콘텐츠(Repetitive Content), 개인정보 보호 위험(Privacy Risk), 사전학습 데이터세트와 다운스트림 평가 벤치마크(Downstream Evaluation Benchmark) 사이의 데이터 오염(Data Contamination)을 감소시키는 데 도움이 된다.

트랜스포머 아키텍처(Transformer Architecture)는 문맥적 시퀀스(Contextual Sequence) 내에서 토큰 사이의 관계를 포착하는 어텐션 메커니즘(Attention Mechanism)을 통해 많은 대규모 언어 모델의 계산 기반(Computational Foundation)을 제공한다. 위치 정보(Positional Information)는 모델이 토큰 순서(Token Ordering)를 구분할 수 있도록 하며, 적층된 어텐션 계층(Stacked Attention Layer)과 순방향 신경망 계층(Feedforward Layer)은 표현을 점진적으로 변환한다. 아키텍처 설계 결정(Architectural Decision)은 문맥 처리 용량(Context Capacity), 계산 복잡도(Computational Complexity), 메모리 사용량(Memory Consumption), 학습 효율성(Learning Efficiency)에 영향을 미친다.

대규모 언어 모델의 최적화(Optimization)는 일반적으로 토큰 수준 교차 엔트로피 손실(Token-Level Cross-Entropy Loss), 경사 기반 최적화(Gradient-Based Optimization), 신중하게 설계된 학습률 일정(Learning Rate Schedule)에 의존한다. AdamW와 같은 최적화기(Optimizer)는 일반적으로 학습률 준비 단계(Learning Rate Warmup), 경사 클리핑(Gradient Clipping), 가중치 감쇠(Weight Decay)와 결합된다. 이러한 메커니즘은 매개변수 갱신(Parameter Update)을 제어하고 수치적 불안정성(Numerical Instability)이나 최적화 발산(Optimization Divergence)의 가능성을 감소시키는 동시에 대규모 학습(Large-Scale Training)을 안정화하는 데 도움이 된다.

대규모 언어 모델 사전학습은 방대한 데이터세트를 처리하고 대량의 모델 매개변수(Model Parameter)를 유지할 수 있는 분산 컴퓨팅 인프라(Distributed Computational Infrastructure)를 요구한다. 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 최적화기 상태 분할(Optimizer State Partitioning)은 계산 및 메모리 요구사항(Computational and Memory Requirement)을 여러 가속기(Accelerator)에 분산시킨다. 혼합 정밀도 학습(Mixed-Precision Training)과 활성값 체크포인팅(Activation Checkpointing)은 자원 활용률(Resource Utilization)을 더욱 향상시킨다.

스케일링 법칙(Scaling Law)은 모델 규모(Model Size), 학습 데이터 규모(Training Data Volume), 계산 자원 지출(Computational Expenditure), 예측 성능(Predictive Performance) 사이의 관계를 분석하기 위한 경험적 프레임워크(Empirical Framework)를 제공한다. 충분한 학습 데이터 없이 매개변수 수(Parameter Count)를 증가시키면 비효율적인 학습 결과(Inefficient Learning Outcome)가 발생할 수 있으며, 불충분한 모델 용량(Model Capacity)은 추가 데이터의 이점을 제한할 수 있다. 따라서 계산 자원 인식 사전학습(Compute-Aware Pretraining)은 모델 자원(Model Resource)과 데이터세트 자원(Dataset Resource)의 조화로운 할당(Coordinated Allocation)을 요구한다.

사전학습 과정에서 대규모 언어 모델은 언어적 규칙성(Linguistic Regularity), 사실적 연관성(Factual Association), 추론(Reasoning) 및 문제 해결(Problem Solving)과 관련된 패턴을 포착하는 내부 표현(Internal Representation)을 획득한다. 그러나 이러한 능력은 사실에 대한 이해(Factual Understanding)를 명시적으로 보장하는 방식이 아니라 통계적 최적화(Statistical Optimization)를 통해 형성된다. 따라서 사전학습 모델(Pretrained Model)은 그럴듯하지만 부정확한 정보(Plausible but Inaccurate Information)를 생성하거나, 편향(Bias)을 재현하거나, 익숙하지 않은 문맥(Unfamiliar Context)을 처리하는 데 어려움을 겪을 수 있다.

지속 사전학습(Continued Pretraining)은 기존 언어 기반 모델(Language Foundation Model)이 추가적인 지식(Additional Knowledge)을 획득하거나 특화된 데이터 분포(Specialized Data Distribution)에 적응할 수 있도록 한다. 도메인 적응형 사전학습(Domain-Adaptive Pretraining)은 의학 문헌(Medical Literature), 공학 문서(Engineering Document), 법률 자료(Legal Material), 산업 지식 기반(Industrial Knowledge Base)을 통합할 수 있다. 적절한 데이터 혼합(Data Mixture)과 제어된 최적화 일정(Controlled Optimization Schedule)은 이전에 획득한 범용 능력(General Capability)의 저하 위험을 감소시키면서 도메인 관련성(Domain Relevance)을 향상시키는 데 도움이 된다.

사전학습 이후 지도 미세조정(Supervised Fine-Tuning)과 매개변수 효율적 적응(Parameter-Efficient Adaptation)은 언어 모델을 다운스트림 작업(Downstream Task)에 맞게 특화한다. 지시 튜닝(Instruction Tuning)은 자연어 지시사항(Natural Language Instruction)에 응답하는 능력을 향상시킬 수 있으며, 선호도 기반 후속 학습(Preference-Based Post-Training)은 모델의 동작 특성(Behavioral Characteristic)을 개선할 수 있다. 이러한 단계는 광범위한 언어적 기반(Linguistic Foundation)과 표현 기반(Representational Foundation)을 구축하는 것을 주요 목적으로 하는 자기지도 사전학습(Self-Supervised Pretraining)과 구별되는 목적을 수행한다.

사전학습된 언어 모델의 평가(Pretrained Language Model Evaluation)는 예측 손실(Predictive Loss), 혼란도(Perplexity), 다운스트림 작업 성능(Downstream Task Performance), 다국어 처리 능력(Multilingual Capability), 분포 변화(Distribution Shift)에 대한 강건성(Robustness)을 검토하는 것을 요구한다. 혼란도는 토큰 예측 성능(Token Prediction Performance)을 측정하는 유용한 지표를 제공하지만, 그 자체만으로 추론 정확도(Reasoning Accuracy), 사실적 신뢰성(Factual Reliability), 실용적 유용성(Practical Usefulness)을 입증하지는 못한다. 따라서 포괄적인 평가(Comprehensive Evaluation)는 다양한 벤치마크(Benchmark)와 현실적인 응용 조건(Realistic Application Condition)을 포함해야 한다.

궁극적으로 대규모 언어 모델의 사전학습은 언어 이해(Language Understanding), 언어 생성(Language Generation), 지식 집약적 응용 분야(Knowledge-Intensive Application)를 위한 재사용 가능한 계산 기반(Reusable Computational Foundation)을 구축한다. 그 효과성(Effectiveness)은 자기지도 학습 목표(Self-Supervised Objective), 토큰화(Tokenization), 데이터세트 구성(Dataset Composition), 모델 아키텍처(Model Architecture), 분산 최적화(Distributed Optimization)의 조화로운 설계(Coordinated Design)에 의존한다. 적절한 미세조정(Fine-Tuning) 및 평가(Evaluation)와 결합된 사전학습은 다양한 도메인과 운영 환경(Operational Environment)에 걸쳐 적응할 수 있는 확장 가능한 언어 시스템(Scalable Language System)의 구현을 가능하게 한다.

## 06.07 Multimodal Pretraining

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

멀티모달 사전학습(Multimodal Pretraining)은 신경망(Neural Network)이 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 센서 관측값(Sensor Observation)을 포함하는 여러 유형의 데이터에서 전이 가능한 표현(Transferable Representation)을 획득하는 학습 패러다임(Learning Paradigm)이다. 각각의 모달리티(Modality)를 독립적인 정보 원천(Isolated Information Source)으로 처리하는 대신, 멀티모달 사전학습은 이질적인 입력(Heterogeneous Input) 사이의 의미 있는 관계를 구축함으로써 인공지능 시스템(Artificial Intelligence System)이 복잡한 환경(Complex Environment)에 대한 통합 표현(Integrated Representation)을 개발할 수 있도록 한다.

멀티모달 사전학습의 근본적인 동기는 서로 다른 정보 모달리티(Information Modality)의 상호 보완적 특성(Complementary Nature)에서 비롯된다. 이미지는 공간적 및 시각적 특성(Spatial and Visual Characteristic)을 제공하고, 언어(Language)는 의미적 및 개념적 설명(Semantic and Conceptual Description)을 전달하며, 오디오는 음향적 및 시간적 패턴(Acoustic and Temporal Pattern)을 포착한다. 이러한 정보 원천을 결합하면 모델은 단일 모달리티(Single Modality)만을 사용하여 학습할 때 획득하기 어려운 관계를 학습할 수 있다.

자기지도학습(Self-Supervised Learning)은 데이터 모달리티 사이에서 자연적으로 발생하는 관계로부터 감독 신호(Supervision Signal)를 생성함으로써 멀티모달 사전학습을 위한 효과적인 기반(Effective Foundation)을 제공한다. 이미지-캡션 쌍(Image-Caption Pair), 동기화된 오디오-비디오 기록(Synchronized Audio-Video Recording), 시간적으로 정렬된 센서 관측값(Temporally Aligned Sensor Observation)은 광범위한 작업 특화 주석(Task-Specific Annotation)을 요구하지 않고 학습 기회를 제공한다. 이러한 관계는 모델이 이질적인 데이터 원천(Heterogeneous Data Source) 전반에서 공유 의미 구조(Shared Semantic Structure)를 발견할 수 있도록 한다.

대조적 멀티모달 학습(Contrastive Multimodal Learning)은 서로 대응하는 샘플의 표현을 공유 임베딩 공간(Shared Embedding Space) 내에서 서로 가깝게 배치함으로써 관계를 구축한다. 동시에 관련성이 없는 샘플(Unrelated Sample)의 표현은 서로 분리된 상태를 유지하도록 유도된다. 이러한 접근 방식은 교차 모달 정렬(Cross-Modal Alignment)을 지원하며, 의미적으로 관련된 이미지, 텍스트 설명(Textual Description), 기타 관측값이 기존 데이터 구조(Original Data Structure)의 차이에도 불구하고 서로 연관될 수 있도록 한다.

대조적 언어-이미지 사전학습(Contrastive Language-Image Pretraining, CLIP)은 대규모 이미지-텍스트 쌍(Image-Text Pair)이 어떻게 전이 가능한 시각적 및 언어적 표현(Transferable Visual and Linguistic Representation)을 구축할 수 있는지 보여준다. 독립적인 이미지 인코더(Image Encoder)와 텍스트 인코더(Text Encoder)는 각각의 입력을 호환 가능한 임베딩 벡터(Compatible Embedding Vector)로 변환한다. 대조적 최적화(Contrastive Optimization)는 서로 대응하는 표현을 정렬함으로써 제로샷 이미지 분류(Zero-Shot Image Classification), 의미 기반 이미지 검색(Semantic Image Retrieval), 언어 기반 시각 인식(Language-Guided Visual Recognition)과 같은 응용 분야를 지원한다.

마스킹 멀티모달 모델링(Masked Multimodal Modeling)은 하나 이상의 입력 모달리티(Input Modality)에서 선택된 부분을 은폐하고, 모델이 누락된 정보(Missing Information)를 복원하도록 학습시키는 또 다른 중요한 사전학습 전략(Pretraining Strategy)을 제공한다. 마스킹된 이미지 패치(Masked Image Patch), 텍스트 토큰(Textual Token), 오디오 구간(Audio Segment)은 예측 목표(Prediction Target)로 활용될 수 있다. 교차 모달 문맥 정보(Cross-Modal Contextual Information)는 정보 복원(Reconstruction)을 지원하며, 모델이 서로 다른 정보 원천 사이의 상호 보완적 관계(Complementary Relationship)와 의존성(Dependency)을 학습하도록 유도한다.

교차 모달 예측(Cross-Modal Prediction)은 하나의 모달리티에서 획득한 정보를 활용하여 다른 모달리티와 관련된 특성이나 표현을 예측하도록 요구함으로써 멀티모달 사전학습을 확장한다. 모델은 시각적 관측값(Visual Observation)으로부터 텍스트 설명을 예측하거나 음향 신호(Acoustic Signal)로부터 시각적 표현(Visual Representation)을 추론할 수 있다. 이러한 학습 목표는 정확한 다운스트림 예측(Downstream Prediction)에 필요한 모달리티 특화 정보(Modality-Specific Information)를 보존하면서 의미적 대응 관계(Semantic Correspondence)의 학습을 촉진한다.

멀티모달 아키텍처(Multimodal Architecture)는 이질적인 입력을 호환 가능한 내부 표현(Compatible Internal Representation)으로 변환하는 독립적인 모달리티 특화 인코더(Modality-Specific Encoder)를 빈번하게 포함한다. 이러한 표현은 이후 공유 임베딩 공간(Shared Embedding Space), 교차 어텐션 메커니즘(Cross-Attention Mechanism), 통합 트랜스포머 아키텍처(Unified Transformer Architecture)를 통해 통합될 수 있다. 아키텍처 선택(Architectural Selection)은 멀티모달 학습 과정(Multimodal Learning Process) 전반에서 정보가 어떻게 교환(Exchange), 결합(Combination), 보존(Preservation)되는지를 결정한다.

모달리티 정렬(Modality Alignment)과 모달리티 융합(Modality Fusion)은 멀티모달 사전학습 내에서 서로 구별되지만 상호 보완적인 메커니즘(Complementary Mechanism)을 나타낸다. 정렬(Alignment)은 서로 다른 모달리티에서 생성된 표현 사이의 의미적 대응 관계를 구축하는 반면, 융합(Fusion)은 상호 보완적인 정보를 통합 표현(Integrated Representation)으로 결합한다. 효과적인 멀티모달 시스템(Multimodal System)은 교차 모달 검색(Cross-Modal Retrieval), 문맥적 이해(Contextual Understanding), 조화로운 예측(Coordinated Prediction)을 지원하기 위해 일반적으로 두 가지 메커니즘을 모두 요구한다.

멀티모달 사전학습 데이터세트(Multimodal Pretraining Dataset)의 준비는 데이터 대응 관계(Data Correspondence), 동기화(Synchronization), 주석 품질(Annotation Quality), 모달리티 포괄성(Modality Coverage)에 대한 세심한 고려를 요구한다. 이미지-텍스트 쌍에는 부정확한 설명(Inaccurate Description)이 포함될 수 있으며, 오디오-비디오 기록(Audio-Video Recording)과 센서 측정값(Sensor Measurement)은 시간적 불일치(Temporal Misalignment)를 나타낼 수 있다. 필터링(Filtering), 중복 제거(Deduplication), 동기화, 품질 평가(Quality Assessment)는 잘못된 학습을 유도하는 감독 신호(Misleading Supervision Signal)를 감소시키고 표현 신뢰성(Representation Reliability)을 향상시키는 데 도움이 된다.

멀티모달 사전학습은 서로 다른 모달리티가 상이한 통계적 분포(Statistical Distribution), 차원적 특성(Dimensional Characteristic), 정보 밀도(Information Density)를 나타내기 때문에 최적화 문제(Optimization Challenge)를 발생시킨다. 개별 모달리티는 전체 학습 목표(Overall Training Objective)에 불균등하게 기여할 수 있으며, 이로 인해 모델이 지배적인 정보 원천(Dominant Information Source)에 과도하게 의존할 수 있다. 균형 잡힌 손실 함수(Balanced Loss Function), 모달리티 드롭아웃(Modality Dropout), 적절한 샘플링 전략(Sampling Strategy)은 이러한 불균형(Imbalance)을 완화하는 데 도움이 된다.

대규모 멀티모달 사전학습(Large-Scale Multimodal Pretraining)은 다중 인코더(Multiple Encoder), 교차 모달 상호작용(Cross-Modal Interaction), 이질적인 입력 시퀀스(Heterogeneous Input Sequence)가 처리 복잡도(Processing Complexity)를 증가시키기 때문에 상당한 계산 자원(Computational Resource)을 요구한다. 분산 학습(Distributed Training), 혼합 정밀도 연산(Mixed-Precision Computation), 효율적인 어텐션 메커니즘(Efficient Attention Mechanism), 모달리티 특화 토큰화(Modality-Specific Tokenization)는 계산 확장성(Computational Scalability)을 향상시킬 수 있다. 자원 할당(Resource Allocation)은 개별 모달리티 처리(Individual Modality Processing)와 교차 모달 통합(Cross-Modal Integration)을 모두 고려해야 한다.

멀티모달 기반 모델(Multimodal Foundation Model)은 사전학습된 표현(Pretrained Representation)을 다양한 인식(Perception), 이해(Understanding), 생성(Generation) 작업을 지원할 수 있는 범용 아키텍처(General-Purpose Architecture)로 확장한다. 비전-언어 모델(Vision-Language Model, VLM)은 시각적 관측값과 언어 지시사항(Linguistic Instruction)을 통합하는 반면, 더욱 광범위한 멀티모달 시스템은 오디오, 비디오, 센서 정보를 포함할 수 있다. 후속 미세조정(Fine-Tuning)과 지시 튜닝(Instruction Tuning)은 이러한 능력을 특정 다운스트림 요구사항(Downstream Requirement)에 맞게 특화한다.

로보틱스(Robotics)와 물리적 인공지능(Physical AI)에서 멀티모달 사전학습은 모델이 시각적 관측값, 언어 지시사항, 공간 측정값(Spatial Measurement), 고유수용성 감각 신호(Proprioceptive Signal), 행동 궤적(Action Trajectory)을 통합할 수 있도록 한다. 이러한 표현은 환경 인식(Environmental Perception), 작업 해석(Task Interpretation), 로봇 조작(Manipulation), 자율주행(Autonomous Navigation)을 지원할 수 있다. 그러나 효과적인 물리적 환경 배포(Physical Deployment)를 위해서는 정확한 시간적 동기화(Temporal Synchronization), 공간적 정착(Spatial Grounding), 현실적인 운영 조건(Realistic Operating Condition)에서의 검증(Validation)이 필요하다.

멀티모달 사전학습 모델(Multimodal Pretrained Model)의 평가는 교차 모달 검색 정확도(Cross-Modal Retrieval Accuracy), 표현 정렬(Representation Alignment), 다운스트림 예측 성능(Downstream Predictive Performance), 개별 모달리티가 누락되거나 손상된 상황에서의 강건성(Robustness)을 검토하는 것을 요구한다. 단일 모달 기준 모델(Unimodal Baseline)과의 비교는 멀티모달 통합(Multimodal Integration)이 의미 있는 이점을 제공하는지 판단하는 데 도움이 된다. 추가적인 평가는 모달리티 의존성(Modality Dependence), 도메인 전이 가능성(Domain Transferability), 계산 효율성(Computational Efficiency), 분포 변화(Distribution Shift)에서의 일반화 성능(Generalization Performance)을 검토해야 한다.

궁극적으로 멀티모달 사전학습은 인공지능 시스템이 다양하고 상호 보완적인 정보 원천(Diverse and Complementary Information Source)에서 지식을 획득할 수 있도록 하는 통합 표현 기반(Unified Representational Foundation)을 구축한다. 그 효과성(Effectiveness)은 자기지도 학습 목표(Self-Supervised Objective), 모달리티 특화 인코더(Modality-Specific Encoder), 정렬 메커니즘(Alignment Mechanism), 융합 아키텍처(Fusion Architecture), 데이터세트 준비(Dataset Preparation) 전반에 걸친 조화로운 설계(Coordinated Design)에 의존한다. 적절한 다운스트림 적응(Downstream Adaptation)과 결합된 이러한 패러다임은 디지털 및 물리적 응용 분야(Digital and Physical Application) 전반에서 확장 가능한 멀티모달 지능(Scalable Multimodal Intelligence)을 지원한다.

## 06.08 Applications [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

사전학습(Pretraining)과 미세조정(Fine-Tuning)의 실제 응용 분야(Practical Application)는 범용 표현(General-Purpose Representation)이 어떻게 특화된 인공지능 능력(Specialized Artificial Intelligence Capability)으로 변환될 수 있는지를 보여준다. 대규모 지식 획득(Large-Scale Knowledge Acquisition)과 작업 특화 적응(Task-Specific Adaptation)을 분리함으로써 이러한 기술은 조직이 모델을 처음부터 반복적으로 학습하지 않고 효과적인 학습 시스템(Learning System)을 개발할 수 있도록 한다. 이러한 접근 방식은 레이블링된 데이터(Labeled Data)와 계산 자원(Computational Resource)이 제한적인 경우 특히 유용하다.

컴퓨터 비전(Computer Vision)에서 사전학습된 시각 인코더(Pretrained Visual Encoder)는 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation), 인스턴스 분할(Instance Segmentation)을 위한 재사용 가능한 표현(Reusable Representation)을 제공한다. 대조학습(Contrastive Learning)이나 마스킹 이미지 모델링(Masked Image Modeling)을 통해 초기 학습된 모델은 비교적 작은 레이블링된 데이터세트(Labeled Dataset)를 사용하여 적응시킬 수 있다. 목표 작업(Target Task)의 복잡성과 사전학습된 시각적 특징(Pretrained Visual Feature)의 관련성에 따라 전체 미세조정(Full Fine-Tuning)이나 선형 탐색(Linear Probing)을 선택할 수 있다.

산업 시각 검사(Industrial Visual Inspection)는 결함 제품(Defective Product)이 정상 생산 샘플(Normal Production Sample)보다 적은 경우가 많기 때문에 자기지도 사전학습(Self-Supervised Pretraining)의 중요한 응용 분야를 나타낸다. 시각 인코더(Visual Encoder)는 먼저 대규모의 레이블이 없는 제조 이미지(Unlabeled Manufacturing Image)에서 구조적 특성(Structural Characteristic)을 학습하고, 이후 결함 분류(Defect Classification)나 이상 탐지(Anomaly Detection)에 적응할 수 있다. 이러한 전략은 주석 요구사항(Annotation Requirement)을 감소시키는 동시에 관련 표면 및 구조적 이상(Surface and Structural Irregularity)에 대한 민감도(Sensitivity)를 향상시킬 수 있다.

자연어 처리(Natural Language Processing, NLP) 응용 분야는 자기회귀 예측 목표(Autoregressive Prediction Objective)나 마스킹 예측 목표(Masked Prediction Objective)를 통해 방대한 텍스트 말뭉치(Textual Corpus)에서 사전학습된 언어 모델(Language Model)의 이점을 활용한다. 이러한 모델은 문서 분류(Document Classification), 정보 추출(Information Extraction), 질의응답(Question Answering), 요약(Summarization), 기계 번역(Machine Translation)을 위해 미세조정될 수 있다. 저랭크 적응(Low-Rank Adaptation, LoRA)과 같은 매개변수 효율적 기술(Parameter-Efficient Technique)은 조직이 대규모 사전학습 아키텍처(Large Pretrained Architecture)의 독립적인 복사본을 저장하지 않고 특화된 언어 처리 능력(Specialized Language Capability)을 유지할 수 있도록 한다.

도메인 특화 언어 응용 분야(Domain-Specific Language Application)는 범용 모델(General-Purpose Model)이 전문 용어(Specialized Terminology)와 문맥적 관계(Contextual Relationship)에 대한 충분한 지식을 갖추지 못한 경우 추가적인 적응(Additional Adaptation)을 요구한다. 공학 문서(Engineering Documentation), 과학 출판물(Scientific Publication), 조직 지식 기반(Organizational Knowledge Base)을 활용한 지속 사전학습(Continued Pretraining)은 도메인 표현(Domain Representation)을 향상시킬 수 있다. 후속 지도 미세조정(Supervised Fine-Tuning)은 모델이 구체적인 정보 처리(Information Processing) 및 의사결정 지원 요구사항(Decision-Support Requirement)을 충족할 수 있도록 한다.

음성 인식(Speech Recognition)과 오디오 처리 시스템(Audio Processing System)은 대규모의 레이블이 없는 음향 기록(Unlabeled Acoustic Recording)을 활용한 자기지도 사전학습의 이점을 얻을 수 있다. 예측 오디오 모델링(Predictive Audio Modeling)과 마스킹 오디오 모델링(Masked Audio Modeling) 목표는 인코더가 음성학적 구조(Phonetic Structure), 시간적 의존성(Temporal Dependency), 음향적 특성(Acoustic Characteristic)을 포착할 수 있도록 한다. 전사된 음성 기록(Transcribed Recording)이나 레이블링된 음향 이벤트(Labeled Sound Event)를 활용한 미세조정은 음성 인식, 화자 식별(Speaker Identification), 환경음 분류(Environmental Sound Classification), 음향 모니터링(Acoustic Monitoring)을 지원한다.

의료 인공지능(Medical Artificial Intelligence)은 전문가에 의해 주석이 지정된 임상 데이터세트(Expertly Annotated Clinical Dataset)의 제한적인 가용성(Availability)을 해결하기 위해 사전학습된 표현을 활용할 수 있다. 의료 영상(Medical Image), 임상 문서(Clinical Document), 생리학적 신호(Physiological Signal)를 활용하여 사전학습된 모델은 진단 지원(Diagnostic Support), 해부학적 분할(Anatomical Segmentation), 위험 예측(Risk Prediction)에 적응할 수 있다. 그러나 임상 환경 배포(Clinical Deployment)는 엄격한 외부 검증(External Validation), 개인정보 보호(Privacy Protection), 불확실성 평가(Uncertainty Assessment), 적절한 전문가 감독(Professional Oversight)을 요구한다.

멀티모달 응용 분야(Multimodal Application)는 통합 정보 처리(Integrated Information Processing)가 필요한 작업을 지원하기 위해 사전학습된 시각적 표현(Visual Representation), 언어적 표현(Linguistic Representation), 음향적 표현(Acoustic Representation)을 결합한다. 비전-언어 모델(Vision-Language Model, VLM)은 시각적 질의응답(Visual Question Answering), 이미지 캡션 생성(Image Captioning), 교차 모달 검색(Cross-Modal Retrieval), 문서 이해(Document Understanding)에 적응할 수 있다. 이러한 모델의 효과성(Effectiveness)은 적절한 미세조정 전략을 통해 작업 특화 능력(Task-Specific Capability)을 도입하면서 모달리티 사이의 의미적 정렬(Semantic Alignment)을 보존하는 데 의존한다.

로보틱스 응용 분야(Robotics Application)는 시각적 관측값(Visual Observation), 센서 측정값(Sensor Measurement), 언어 지시사항(Language Instruction), 기록된 행동 궤적(Recorded Action Trajectory)을 활용한 사전학습의 이점을 얻을 수 있다. 전이 가능한 표현(Transferable Representation)은 객체 인식(Object Recognition), 파지 추정(Grasp Estimation), 환경 인식(Environmental Perception), 작업 해석(Task Interpretation)을 지원할 수 있다. 로봇 특화 시연 데이터(Robot-Specific Demonstration)와 운영 데이터(Operational Data)를 활용한 미세조정은 기계적 구성(Mechanical Configuration), 센서 특성(Sensor Characteristic), 물리적 상호작용 요구사항(Physical Interaction Requirement)의 차이를 수용하는 데 도움이 된다.

자율주행 시스템(Autonomous Navigation System)은 장애물 인식(Obstacle Recognition), 주행 가능 영역 추정(Traversable Region Estimation), 복잡한 환경 조건(Complex Environmental Condition)의 해석을 위해 사전학습된 인식 모델(Pretrained Perception Model)을 활용할 수 있다. 동기화된 카메라(Camera), 라이다(LiDAR), 움직임 관측값(Motion Observation)을 활용한 자기지도학습(Self-Supervised Learning)은 지도 적응(Supervised Adaptation) 이전에 공간적 및 시간적 표현(Spatial and Temporal Representation)을 구축할 수 있다. 실제 배포(Deployment)를 위해서는 변화하는 조명 조건(Illumination Condition), 기상 조건(Weather Condition), 지형 특성(Terrain Characteristic), 센서 성능 저하(Sensor Degradation)에 대한 추가적인 검증이 필요하다.

예지보전 응용 분야(Predictive Maintenance Application)는 진동 신호(Vibration Signal), 온도 측정값(Temperature Measurement), 전류(Electrical Current), 장비 운영 이력(Equipment Operating History)에서 추출된 사전학습 표현을 활용한다. 자기지도 학습 목표(Self-Supervised Objective)는 광범위한 고장 주석(Failure Annotation)을 요구하지 않고 반복적으로 나타나는 운영 패턴(Recurring Operational Pattern)을 포착할 수 있다. 문서화된 유지보수 이벤트(Documented Maintenance Event)를 활용한 미세조정은 장비 특화 조건(Equipment-Specific Condition)에서 고장 분류(Fault Classification), 이상 탐지(Anomaly Detection), 잔여 유효 수명 추정(Remaining Useful Life Estimation, RUL)을 가능하게 한다.

엣지 인공지능 응용 분야(Edge Artificial Intelligence Application)는 예측 성능(Predictive Performance)과 메모리 제약(Memory Limitation), 전력 소비(Power Consumption), 추론 지연시간(Inference Latency) 사이에서 균형을 확보하는 적응 전략(Adaptation Strategy)을 요구한다. 소형 사전학습 인코더(Compact Pretrained Encoder)는 부분 미세조정(Partial Fine-Tuning)이나 매개변수 효율적 적응(Parameter-Efficient Adaptation)을 통해 특화될 수 있으며, 이후 양자화(Quantization)나 지식 증류(Knowledge Distillation)를 사용하여 최적화될 수 있다. 이러한 기술은 임베디드 프로세서(Embedded Processor), 모바일 장치(Mobile Device), 산업용 엣지 컴퓨팅 플랫폼(Industrial Edge Computing Platform)에서의 배포를 지원한다.

실용적인 구현(Practical Implementation)은 사전학습 모델 체크포인트(Pretrained Model Checkpoint)를 선택하고, 목표 데이터세트(Target Dataset)를 준비하며, 적절한 예측 헤드(Prediction Head)를 구성하는 것에서 시작된다. 구현 과정은 고정된 특징 추출(Frozen Feature Extraction)과 전체 또는 부분 매개변수 갱신(Full or Partial Parameter Update)을 모두 지원하여 서로 다른 적응 전략을 비교할 수 있도록 해야 한다. 일관된 전처리(Consistent Preprocessing), 데이터세트 분할(Dataset Partitioning), 최적화기 구성(Optimizer Configuration), 체크포인트 관리(Checkpoint Management)는 재현 가능한 실험(Reproducible Experimentation)을 위해 필수적이다.

매개변수 효율적 적응을 구현할 때 사전학습된 백본(Pretrained Backbone)은 대부분 고정된 상태로 유지되며, 경량 학습 가능 구성요소(Lightweight Trainable Component)가 선택된 신경망 모듈(Selected Network Module)에 도입된다. LoRA 구성(LoRA Configuration)은 적응 랭크(Adaptation Rank), 스케일링 계수(Scaling Coefficient), 목표 계층(Target Layer)을 정의한다. 학습 파이프라인(Training Pipeline)은 학습 가능한 매개변수 수(Trainable Parameter Count)를 검증하고, 검증 성능(Validation Performance)을 모니터링하며, 적응 가중치(Adaptation Weight)를 해당 기반 모델 구성(Base Model Configuration)과 함께 보존해야 한다.

실제 응용 분야의 평가(Evaluation)는 무작위로 초기화된 모델(Randomly Initialized Model), 고정된 표현을 사용하는 사전학습 모델(Pretrained Model with Frozen Representation), 서로 다른 미세조정 전략을 통해 적응된 모델(Adapted Model) 사이의 비교를 요구한다. 관련 평가 지표(Evaluation Metric)에는 예측 정확도(Predictive Accuracy), 샘플 효율성(Sample Efficiency), 수렴 속도(Convergence Speed), 메모리 사용량(Memory Consumption), 추론 지연시간(Inference Latency), 분포 변화(Distribution Shift)에 대한 강건성(Robustness)이 포함된다. 응용 분야 특화 수용 기준(Application-Specific Acceptance Criteria)은 단순한 벤치마크 성능(Benchmark Performance)이 아니라 현실적인 운영 요구사항(Realistic Operating Requirement)을 반영해야 한다.

궁극적으로 사전학습 및 미세조정된 모델(Pretrained and Fine-Tuned Model)의 성공적인 배포는 데이터 관리(Data Management), 모델 적응(Model Adaptation), 평가(Evaluation), 운영 모니터링(Operational Monitoring) 전반에 걸친 통합(Integration)을 요구한다. 사전학습된 표현은 재사용 가능한 기반(Reusable Foundation)을 제공하는 반면, 미세조정은 다운스트림 목표(Downstream Objective)에 정렬된 특화 능력(Specialized Capability)을 도입한다. 체계적인 검증(Systematic Validation) 및 생명주기 관리(Lifecycle Management)와 결합된 이러한 기술은 다양한 디지털 및 물리적 환경(Digital and Physical Environment) 전반에서 확장 가능하고(Scalable), 자원 효율적이며(Resource-Efficient), 적응 가능한(Adaptable) 인공지능 솔루션(Artificial Intelligence Solution)의 구현을 가능하게 한다.
