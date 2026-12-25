**Volume 12. Self Supervised and Semi Supervised Learning**

# 07. Scaling and Modern SSL

## 07.00 Scaling Laws

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

스케일링 법칙(Scaling Laws)은 기계학습 모델(Machine Learning Model)의 성능과 학습 과정에서 사용되는 자원, 특히 모델 크기(Model Size), 데이터셋 크기(Dataset Size), 연산 능력(Computational Capacity) 사이의 경험적 관계(Empirical Relationship)를 설명한다. 자기지도학습(Self-Supervised Learning, SSL)에서는 인간의 주석 작업(Human Annotation)을 비례적으로 증가시키지 않고도 대규모 비라벨 데이터(Unlabeled Data)로부터 학습할 수 있으므로 이러한 관계가 특히 중요하다.

스케일링 법칙의 근본적인 관찰 결과는 학습 자원(Training Resources)이 증가함에 따라 모델 성능(Model Performance)이 예측 가능한 방식으로 향상되는 경우가 많다는 것이다. 특정 실험 범위에서 예측 손실(Prediction Loss)과 자원 소비(Resource Consumption) 사이의 관계는 근사적인 멱법칙(Power Law) 형태를 따른다. 이러한 규칙성(Regularity)을 통해 연구자는 비용이 많이 드는 학습 실험을 수행하기 전에 더 큰 모델과 데이터셋이 제공할 잠재적 이점을 추정할 수 있다.

일반적인 수학적 표현(Mathematical Formulation)은 기대 손실(Expected Loss)을 L(N) = L_inf + A × N\^(-α)로 나타낸다. 여기서 N은 모델 매개변수(Model Parameters)의 수를 의미하며, L_inf는 추정된 비가역적 손실(Irreducible Loss), A는 적합 상수(Fitted Constant), α는 스케일링 지수(Scaling Exponent)를 나타낸다. 스케일링 지수는 특정 학습 조건에서 모델 용량(Model Capacity)이 증가함에 따라 손실이 얼마나 빠르게 감소하는지를 결정한다.

유사한 관계를 통해 데이터셋 크기(Dataset Size)와 연산 자원(Computational Resources)의 영향도 설명할 수 있다. 통합 수식(Combined Formulation)은 L(N,D) = L_inf + A × N\^(-α) + B × D\^(-β)로 표현되며, 여기서 D는 학습 데이터(Training Data)의 양을 나타내고 β는 데이터 스케일링 지수(Data Scaling Exponent)를 의미한다. 이러한 수식은 모델 용량과 데이터 가용성(Data Availability)의 상대적 기여도를 분석하기 위한 실용적인 프레임워크(Framework)를 제공한다.

스케일링 법칙은 보편적인 수학적 보장(Universal Mathematical Guarantee)이 아니라 경험적 근사(Empirical Approximation)이다. 관련 매개변수는 모델 아키텍처(Model Architecture), 학습 목적함수(Learning Objective), 데이터 분포(Data Distribution), 최적화 방법(Optimization Method), 실험 조건(Experimental Condition)에 따라 달라진다. 특정 자기지도학습 시스템에서 확립된 스케일링 관계를 상당히 다른 조건에서 동작하는 다른 시스템에 자동으로 적용할 수는 없다.

자기지도학습은 지도 신호(Supervisory Signal)가 입력 데이터(Input Data)의 구조로부터 직접 생성되기 때문에 스케일링의 이점을 얻는다. 텍스트 시퀀스(Text Sequence)는 문맥적 예측 대상(Contextual Prediction Target)을 제공하고, 이미지는 공간적 복원 대상(Spatial Reconstruction Target)을 제공하며, 비디오 시퀀스(Video Sequence)는 시간적 관계(Temporal Relationship)를 제공한다. 이러한 관측 데이터(Observation Data)의 가용성을 증가시키면 추가적인 수동 주석(Manual Annotation) 없이도 학습 신호(Learning Signal)의 다양성을 확장할 수 있다.

대조학습(Contrastive Learning)에서 스케일링은 모델을 더욱 다양한 사례와 의미적 관계(Semantic Relationship)에 노출함으로써 표현 품질(Representation Quality)을 향상시킬 수 있다. 대규모 데이터셋은 더욱 풍부한 양성 쌍(Positive Pair)과 음성 쌍(Negative Pair)을 제공할 수 있으며, 증가된 모델 용량은 더욱 복잡한 특징(Feature)을 추출할 수 있도록 한다. 그러나 이러한 이점은 데이터 증강 전략(Augmentation Strategy), 샘플링 분포(Sampling Distribution), 대조 목적함수(Contrastive Objective)의 효과에 따라 달라진다.

마스킹 모델링(Masked Modeling)은 스케일링 법칙의 또 다른 중요한 적용 사례를 보여준다. 누락된 토큰(Token), 이미지 패치(Image Patch) 또는 기타 은폐된 관측 데이터(Concealed Observation)를 복원하도록 학습된 모델은 학습 자원이 확장됨에 따라 더욱 정교한 문맥적 표현(Contextual Representation)을 획득할 수 있다. 마스킹 비율(Masking Ratio), 복원 대상(Reconstruction Target), 인코더 아키텍처(Encoder Architecture), 디코더 복잡도(Decoder Complexity)는 이러한 스케일링 동작의 효율성과 특성에 영향을 미친다.

대규모 언어 모델(Large Language Model, LLM)은 자기지도 스케일링(Self-Supervised Scaling)의 대표적인 사례를 제공한다. 자기회귀적 다음 토큰 예측(Autoregressive Next-Token Prediction)을 통해 모델은 방대한 텍스트 데이터로부터 언어적 구조(Linguistic Structure), 문맥적 의존성(Contextual Dependency), 통계적 관계(Statistical Relationship)를 학습할 수 있다. 경험적 스케일링 법칙은 매개변수 수(Parameter Count), 학습 토큰(Training Token), 연산 예산(Computational Budget)이 증가함에 따라 언어 모델링 손실(Language Modeling Loss)이 체계적으로 감소할 수 있음을 보여주었다.

그럼에도 불구하고 사전학습 손실(Pretraining Loss)의 개선이 반드시 하위 작업 능력(Downstream Capability)의 비례적인 향상으로 이어지는 것은 아니다. 분류 정확도(Classification Accuracy), 추론 성능(Reasoning Performance), 검색 품질(Retrieval Quality), 강건성(Robustness)은 서로 다른 스케일링 패턴(Scaling Pattern)을 나타낼 수 있다. 따라서 스케일링 동작을 평가하려면 사전학습 과정에서 사용되는 최적화 목적함수(Optimization Objective)와 학습된 표현으로부터 기대되는 실질적인 능력을 구분해야 한다.

데이터 품질(Data Quality)은 효과적인 스케일링 동작을 결정하는 핵심 요소이다. 중복되거나 손상되고, 편향되거나 관련성이 낮은 관측 데이터를 통해 데이터셋 크기를 증가시키는 것은 신중하게 선별된 데이터셋(Curated Dataset)을 확장하는 것보다 훨씬 작은 성능 향상을 가져올 수 있다. 따라서 실질적인 데이터 다양성(Data Diversity), 의미적 포괄성(Semantic Coverage), 분포적 관련성(Distributional Relevance)은 명목상의 학습 샘플(Training Sample) 수보다 더욱 중요할 수 있다.

연산 스케일링(Computational Scaling)은 고정된 연산 예산(Fixed Computational Budget)을 모델 매개변수와 학습 데이터 사이에 가장 효과적으로 배분하는 방법을 찾는 연산 최적 학습(Compute-Optimal Training)의 개념을 도입한다. 불충분한 데이터로 학습된 지나치게 큰 모델은 학습 부족(Undertraining) 상태에 머무를 수 있으며, 방대한 데이터에 노출된 작은 모델은 자체 표현 용량(Representational Capacity)에 의해 발생하는 한계에 직면할 수 있다.

멱법칙 스케일링(Power-Law Scaling)과 관련된 수확 체감(Diminishing Returns)은 중요한 공학적 및 경제적 고려 사항을 발생시킨다. 모델이 더욱 낮은 손실 수준에 접근함에 따라 동일한 절대적 성능 개선(Absolute Improvement)을 달성하기 위해서는 일반적으로 더욱 많은 자원이 필요하다. 따라서 조직은 추가적인 학습 비용(Training Expenditure)이 정확도(Accuracy), 일반화(Generalization), 신뢰성(Reliability), 하위 작업의 운영 가치(Downstream Operational Value) 측면에서 충분한 향상을 제공하는지 평가해야 한다.

실용적인 스케일링 실험(Scaling Experiment)은 일반적으로 서로 다른 자원 구성(Resource Configuration)에서 여러 모델을 학습하고 검증 성능(Validation Performance)을 측정하는 과정을 포함한다. 연구자는 관측된 결과에 수학적 곡선(Mathematical Curve)을 적합시키고 스케일링 계수(Scaling Coefficient)를 추정한다. 신뢰할 수 있는 외삽(Extrapolation)을 위해서는 일관된 평가 절차(Evaluation Procedure), 비교 가능한 최적화 설정(Optimization Setting), 충분한 실험 범위(Experimental Coverage), 예측 불확실성(Prediction Uncertainty)에 대한 명시적인 고려가 필요하다.

스케일링 법칙은 공유된 사전학습 표현(Shared Pretrained Representation)을 통해 여러 하위 응용 분야(Downstream Application)를 지원하는 현대적인 기반 모델(Foundation Model)을 개발하기 위한 토대도 제공한다. 이러한 법칙의 실용적 가치는 단순히 모델 크기를 극대화하는 것을 넘어 효율적인 학습 구성(Training Configuration)을 식별하고, 자원 배분(Resource Allocation)을 개선하며, 현실적인 성능 기대치(Performance Expectation)를 설정하는 데까지 확장된다. 성공적인 스케일링은 궁극적으로 데이터 품질, 모델 용량, 연산 효율성(Computational Efficiency), 측정 가능한 일반화 성능(Measurable Generalization) 사이의 균형을 요구한다.

## 07.01 Data vs Model vs Compute

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터(Data), 모델 용량(Model Capacity), 연산 자원(Computational Resources) 사이의 관계는 자기지도학습(Self-Supervised Learning, SSL) 시스템을 확장하는 데 있어 근본적인 고려 사항이다. 이러한 세 가지 차원은 모델이 비라벨 데이터(Unlabeled Data)로부터 의미 있는 표현(Representation)을 얼마나 효과적으로 획득할 수 있는지를 공동으로 결정한다. 성공적인 학습을 위해서는 데이터셋 크기(Dataset Size), 매개변수 수(Parameter Count), 연산 능력(Computational Power)을 독립적으로 극대화하기보다는 조화로운 자원 배분(Resource Allocation)이 필요하다.

데이터는 자기지도학습에서 학습 신호(Learning Signal)의 주요 원천이다. 외부에서 제공되는 라벨(Label)에 의존하는 기존의 지도학습(Supervised Learning)과 달리, 자기지도학습은 관측 데이터(Observation Data)의 내재적 구조(Inherent Structure)로부터 지도 대상(Supervisory Target)을 생성한다. 데이터셋 크기를 증가시키면 모델이 더욱 광범위한 통계적 패턴(Statistical Pattern), 의미적 관계(Semantic Relationship), 문맥적 의존성(Contextual Dependency), 다양한 변동 특성(Variation)에 노출되어 표현 품질(Representation Quality)과 일반화(Generalization)를 향상시킬 수 있다.

데이터 스케일링(Data Scaling)의 효과는 데이터의 양(Quantity)과 품질(Quality) 모두에 의존한다. 수십억 개의 중복되거나 구조적으로 부적절한 샘플(Sample)을 포함하는 데이터셋은 규모가 작더라도 신중하게 선별된 데이터셋(Curated Dataset)보다 적은 유용한 정보를 제공할 수 있다. 데이터 다양성(Data Diversity), 분포적 포괄성(Distributional Coverage), 의미적 풍부성(Semantic Richness), 하위 작업(Downstream Task)과의 관련성은 자기지도 사전학습(Self-Supervised Pretraining) 과정에서 모델이 추출할 수 있는 의미 있는 정보의 양에 영향을 미친다.

모델 용량(Model Capacity)은 신경망(Neural Network)이 학습 데이터(Training Data) 내부의 복잡한 관계를 포착하고 표현할 수 있는 능력을 결정한다. 매개변수 수(Parameter Count), 네트워크 깊이(Network Depth), 은닉 차원(Hidden Dimension), 어텐션 메커니즘(Attention Mechanism)을 확장하면 표현 능력(Representational Capability)을 향상시킬 수 있다. 충분한 학습 자원(Training Resources)이 제공된다면 대규모 모델은 소규모 아키텍처가 충분히 포착할 수 없는 계층적 추상화(Hierarchical Abstraction)와 미묘한 의존성(Subtle Dependency)을 발견할 수 있다.

그러나 학습 데이터를 비례적으로 확장하지 않고 모델 용량만 증가시키면 비효율적인 학습(Inefficient Learning)이 발생할 수 있다. 불충분한 관측 데이터에 노출된 대규모 모델은 자체 표현 잠재력(Representational Potential)을 충분히 활용하지 못하고 제한적인 통계적 패턴에 과도하게 의존할 수 있다. 반대로 방대한 데이터셋으로 학습된 소규모 모델은 지속적으로 추가 정보에 노출되더라도 더 이상의 성능 향상을 제한하는 용량 한계(Capacity Limitation)에 직면할 수 있다.

연산 자원(Computational Resources)은 가용 데이터(Available Data)와 모델 용량이 학습된 표현(Learned Representation)으로 얼마나 효과적으로 변환될 수 있는지를 결정한다. 학습 연산(Training Computation)에는 순전파(Forward Propagation), 역전파(Backward Propagation), 기울기 동기화(Gradient Synchronization), 매개변수 갱신(Parameter Update)이 포함된다. 연산 예산(Computational Budget)은 학습 반복 횟수(Training Iteration), 배치 크기(Batch Size), 시퀀스 길이(Sequence Length), 모델 차원(Model Dimension), 전체 학습 과정에서 처리되는 관측 데이터의 총량을 제한한다.

많은 밀집 신경망 아키텍처(Dense Neural Architecture)에서 학습 연산량(Training Computation)은 C = k × N × D로 근사적으로 표현할 수 있다. 여기서 C는 연산 비용(Computational Cost)을 나타내고, N은 모델 매개변수의 수를 의미하며, D는 학습 토큰(Training Token) 또는 이에 상응하는 처리 단위(Processed Unit)의 수를 나타내고, k는 아키텍처 의존적 계수(Architecture-Dependent Coefficient)를 의미한다. 이러한 근사식(Approximation)은 모델 크기 또는 학습 데이터 처리량의 증가가 연산 요구사항(Computational Requirement)에 어떻게 직접적인 영향을 미치는지를 보여준다.

연산 최적 학습(Compute-Optimal Training)은 고정된 연산 예산(Fixed Computational Budget)에서 모델 크기와 학습 데이터의 가장 효과적인 조합을 식별하는 것을 목표로 한다. 이러한 접근법은 대부분의 자원을 매개변수 확장(Parameter Expansion)에 할당하기보다는 모델 용량과 학습 과정에서 처리되는 정보량 사이의 균형을 유지한다. 최적 자원 배분(Optimal Resource Allocation)은 경험적 스케일링 지수(Empirical Scaling Exponent), 아키텍처 특성(Architectural Characteristic), 학습 목적함수(Learning Objective), 데이터셋의 통계적 특성(Statistical Property)에 따라 달라진다.

데이터 제한 학습(Data-Limited Training)은 모델 용량과 연산 자원에 비해 유용한 정보를 포함하는 가용 관측 데이터가 불충분할 때 발생한다. 동일한 샘플을 반복적으로 처리하는 것은 초기에는 최적화(Optimization)를 개선할 수 있지만, 궁극적으로 수확 체감(Diminishing Returns)을 초래할 수 있다. 데이터 증강(Data Augmentation), 데이터셋 다양화(Dataset Diversification), 중복 제거(Deduplication), 도메인 확장(Domain Expansion)은 모델이 활용할 수 있는 학습 신호의 실질적인 다양성을 증가시켜 이러한 한계를 완화하는 데 도움을 줄 수 있다.

모델 제한 학습(Model-Limited Training)은 표현 용량(Representational Capacity)이 학습 성능(Learning Performance)의 주요 제약 조건이 될 때 발생한다. 풍부한 데이터와 충분한 연산 자원이 제공되더라도 상대적으로 작은 아키텍처는 복잡한 의미적 구조(Semantic Structure) 또는 장거리 의존성(Long-Range Dependency)을 포착하는 데 어려움을 겪을 수 있다. 모델 용량을 증가시키거나 아키텍처 효율성(Architectural Efficiency)을 개선하면 이러한 병목 현상(Bottleneck)을 완화할 수 있지만, 이러한 변경 사항은 추가적인 학습 비용(Training Cost)과 추론 비용(Inference Cost)을 고려하여 평가해야 한다.

연산 제한 학습(Compute-Limited Training)은 연산 자원의 부족으로 인해 모델이 충분한 데이터를 처리하거나 적절한 최적화를 완료하지 못할 때 발생한다. 가용 연산 예산이 지나치게 적은 매개변수 갱신 횟수만을 지원하는 경우 대규모 아키텍처는 학습 부족(Undertraining) 상태에 머무를 수 있다. 혼합 정밀도 학습(Mixed-Precision Training), 효율적인 어텐션 메커니즘(Efficient Attention Mechanism), 분산 연산(Distributed Computation), 최적화된 데이터 파이프라인(Optimized Data Pipeline)은 자원 활용률(Resource Utilization)을 향상시키고 실현 가능한 학습 구성(Training Configuration)의 범위를 확장할 수 있다.

서로 다른 자기지도학습 목적함수(Self-Supervised Learning Objective)는 데이터, 모델 용량, 연산 자원 사이에서 서로 다른 관계를 나타낸다. 대조학습(Contrastive Learning)은 다양한 샘플과 효과적인 음성 쌍 구성(Negative-Pair Construction)의 이점을 얻을 수 있는 반면, 마스킹 모델링(Masked Modeling)은 문맥적 복원(Contextual Reconstruction)과 효율적인 정보 복구(Information Recovery)를 강조한다. 자기회귀 학습(Autoregressive Learning)은 시퀀스 길이, 토큰 분포(Token Distribution), 순차적 예측(Sequential Prediction)의 연산 특성에 대한 추가적인 의존성을 발생시킨다.

적절한 자원 균형(Resource Balance)은 하위 작업의 배포 요구사항(Downstream Deployment Requirement)도 고려해야 한다. 높은 연산 비용이 요구되는 사전학습 모델(Pretrained Model)은 우수한 표현 품질을 달성할 수 있지만, 지연 시간에 민감한 환경(Latency-Sensitive Environment)이나 자원이 제한된 환경(Resource-Constrained Environment)에는 적합하지 않을 수 있다. 지식 증류(Knowledge Distillation), 양자화(Quantization), 가지치기(Pruning), 매개변수 효율적 적응(Parameter-Efficient Adaptation)은 대규모 사전학습(Large-Scale Pretraining)의 이점을 더욱 작고 실용적인 운영 모델(Operational Model)로 이전하는 데 도움을 줄 수 있다.

데이터, 모델, 연산 자원 사이의 상충 관계(Trade-Off)에 대한 실험적 분석(Experimental Analysis)은 일관된 평가 조건(Evaluation Condition)에서 자원 구성을 체계적으로 변화시키는 과정을 요구한다. 연구자는 검증 손실(Validation Loss), 하위 작업 정확도(Downstream Accuracy), 표현 품질(Representation Quality), 학습 처리량(Training Throughput), 메모리 소비량(Memory Consumption), 에너지 소비량(Energy Expenditure)을 비교해야 한다. 이러한 측정은 병목 현상을 식별하고, 한계 성능 개선량(Marginal Performance Improvement)을 추정하며, 실용적인 자원 배분 전략(Resource Allocation Strategy)을 수립하는 데 도움을 준다.

궁극적으로 효과적인 자기지도학습은 유용한 정보를 포함하는 데이터(Informative Data), 충분한 모델 용량(Sufficient Model Capacity), 가용 연산 자원(Available Computation)의 조화로운 스케일링(Coordinated Scaling)에 의존한다. 각각의 자원이 다른 자원의 한계와 상호작용하기 때문에 단일 차원을 극대화하는 것이 최적 성능(Optimal Performance)을 보장하지는 않는다. 균형 잡힌 스케일링 전략(Balanced Scaling Strategy)은 조직이 학습 비용, 인프라 요구사항(Infrastructure Requirement), 배포 복잡도(Deployment Complexity)를 제어하면서 전이 가능한 표현(Transferable Representation)을 개발할 수 있도록 한다.

## 07.02 Large Model SSL

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 모델 자기지도학습(Large-Model Self-Supervised Learning, SSL)은 데이터로부터 직접 생성된 지도 신호(Supervisory Signal)를 활용하여 상당한 표현 용량(Representational Capacity)을 가진 신경망(Neural Network)을 학습시키는 것을 의미한다. 대규모 아키텍처(Large Architecture)와 방대한 비라벨 데이터셋(Unlabeled Dataset)을 결합함으로써 이러한 시스템은 다양한 하위 작업(Downstream Task)을 지원하는 범용 표현(General-Purpose Representation)을 획득할 수 있다. 이러한 접근법은 현대 인공지능(Artificial Intelligence)과 기반 모델(Foundation Model) 개발의 주요 기술적 토대를 제공한다.

대규모 모델 자기지도학습의 동기는 기존 지도학습(Conventional Supervised Learning)과 소규모 신경망 아키텍처(Small Neural Architecture)의 한계에서 비롯된다. 수동으로 주석이 지정된 데이터셋(Manually Annotated Dataset)은 구축 비용이 높으며, 사전에 정의된 범주(Predefined Category) 또는 응용 도메인(Application Domain)으로 제한되는 경우가 많다. 대규모 자기지도 모델(Large Self-Supervised Model)은 방대한 데이터셋 내부에서 자연적으로 발생하는 관계를 활용하여 인간의 주석 작업(Human Annotation)을 비례적으로 증가시키지 않고도 더욱 광범위한 지식을 획득할 수 있다.

트랜스포머 아키텍처(Transformer Architecture)는 어텐션 메커니즘(Attention Mechanism)을 통해 입력 시퀀스(Input Sequence) 전반의 복잡한 문맥적 의존성(Contextual Dependency)을 포착할 수 있기 때문에 대규모 모델 자기지도학습에서 특히 중요해졌다. 네트워크 깊이(Network Depth), 은닉 차원(Hidden Dimension), 어텐션 용량(Attention Capacity)을 증가시키면 이러한 아키텍처는 더욱 정교한 관계를 표현할 수 있다. 트랜스포머는 또한 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 다중모달 관측 데이터(Multimodal Observation)를 처리하기 위한 유연한 아키텍처 기반(Architectural Foundation)을 제공한다.

대규모 언어 모델(Large Language Model, LLM)은 자기회귀 예측(Autoregressive Prediction)과 마스킹 언어 모델링(Masked Language Modeling)을 통해 대규모 자기지도학습(Large-Scale Self-Supervised Learning)의 효과를 보여준다. 사전학습(Pretraining) 과정에서 이러한 모델은 문맥 정보(Contextual Information)로부터 후속 토큰(Subsequent Token) 또는 은폐된 토큰(Concealed Token)을 예측하도록 학습한다. 방대한 텍스트 데이터에 노출됨으로써 언어적 구조(Linguistic Structure), 의미적 연관성(Semantic Association), 사실적 패턴(Factual Pattern), 다양한 언어 관련 작업(Language-Related Task)을 지원하는 표현을 획득할 수 있다.

컴퓨터 비전(Computer Vision)에서 대규모 모델 자기지도학습은 전이 가능한 시각적 표현(Transferable Visual Representation)을 획득하기 위해 대조학습(Contrastive Learning), 마스킹 이미지 모델링(Masked Image Modeling), 자기 증류(Self-Distillation)를 활용한다. 대규모 비전 인코더(Large Vision Encoder)는 질감(Texture), 형태(Shape), 객체(Object), 공간적 관계(Spatial Relationship)와 관련된 계층적 특징(Hierarchical Feature)을 학습할 수 있다. 이러한 표현은 이후 상대적으로 제한된 작업별 지도 신호(Task-Specific Supervision)를 통해 이미지 분류(Image Classification), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation), 시각적 검색(Visual Retrieval)을 지원할 수 있다.

대규모 대조학습(Large-Scale Contrastive Learning)은 다양한 의미적 관계(Semantic Relationship)와 시각적 또는 언어적 변동 특성(Visual or Linguistic Variation)을 포함하는 방대한 데이터셋으로부터 이점을 얻는다. 대규모 인코더(Large Encoder)는 서로 다른 표현 사이의 의미 있는 유사성(Meaningful Similarity)을 유지하면서 관련 관측 데이터 사이의 미묘한 차이를 포착할 수 있다. 효과적인 스케일링(Scaling)을 위해서는 신중하게 설계된 데이터 증강 정책(Augmentation Policy), 샘플링 전략(Sampling Strategy), 투영 네트워크(Projection Network), 바람직하지 않은 표현 붕괴(Representation Collapse)를 방지하는 메커니즘이 필요하다.

마스킹 모델링(Masked Modeling)은 네트워크가 입력 데이터의 은폐된 부분을 복원하도록 요구함으로써 대규모 모델 자기지도학습을 위한 또 다른 효과적인 접근법을 제공한다. 대규모 인코더는 관측 가능한 데이터 전반의 정보를 통합하는 문맥적 표현(Contextual Representation)을 학습하며, 예측 모듈(Prediction Module) 또는 복원 모듈(Reconstruction Module)은 누락된 콘텐츠(Missing Content)를 추정한다. 특정 아키텍처에서 가시적인 입력 토큰(Visible Input Token)만을 처리하는 방식은 효과적인 표현 학습(Representation Learning)을 유지하면서 연산 요구사항(Computational Requirement)을 감소시킬 수 있다.

다중모달 자기지도학습(Multimodal Self-Supervised Learning)은 텍스트, 이미지, 음성(Speech), 비디오, 센서 관측 데이터(Sensor Observation)를 포함하는 여러 정보 원천(Information Source)으로 대규모 모델 학습을 확장한다. 모델은 의미적으로 관련된 입력을 정렬하거나 서로 다른 모달리티(Modality) 사이의 정보를 예측함으로써 공유 임베딩 공간(Shared Embedding Space)을 학습할 수 있다. 이러한 표현은 교차 모달 검색(Cross-Modal Retrieval), 다중모달 이해(Multimodal Understanding), 시각적 질의응답(Visual Question Answering), 이질적인 환경 정보(Heterogeneous Environmental Information)를 통합하는 인지 시스템(Perception System)을 지원한다.

대규모 자기지도 모델을 학습시키기 위해서는 상당한 연산 인프라(Computational Infrastructure)와 신중한 자원 관리(Resource Management)가 필요하다. 모델 매개변수(Model Parameter), 기울기(Gradient), 최적화기 상태(Optimizer State), 중간 활성화 값(Intermediate Activation)은 개별 가속기(Accelerator)의 메모리 용량(Memory Capacity)을 초과할 수 있다. 분산 학습(Distributed Training), 매개변수 샤딩(Parameter Sharding), 활성화 체크포인팅(Activation Checkpointing), 혼합 정밀도 연산(Mixed-Precision Computation)은 메모리와 연산 비용(Computational Cost)을 관리하면서 더욱 큰 아키텍처가 여러 그래픽 처리 장치(GPU) 또는 특수 가속기(Specialized Accelerator)에서 동작할 수 있도록 한다.

모델 크기(Model Size)와 학습 기간(Training Duration)이 증가함에 따라 최적화 안정성(Optimization Stability)은 더욱 중요해진다. 학습률 스케줄(Learning Rate Schedule), 정규화 기법(Normalization Technique), 기울기 클리핑(Gradient Clipping), 적절한 초기화(Initialization), 최적화기 선택(Optimizer Selection)은 수렴 동작(Convergence Behavior)에 영향을 미친다. 불안정한 기울기(Unstable Gradient), 수치적 오버플로(Numerical Overflow), 부적절하게 구성된 학습 목적함수(Learning Objective)는 비용이 많이 드는 학습 실행을 저해할 수 있으므로 지속적인 모니터링(Continuous Monitoring)과 신뢰할 수 있는 체크포인트 복구(Checkpoint Recovery)는 필수적인 공학적 요구사항이 된다.

대규모 모델은 방대하고 유용한 정보를 포함하는 학습 분포(Training Distribution)에 의존하기 때문에 데이터 공학(Data Engineering) 역시 중요하다. 데이터셋 필터링(Dataset Filtering), 중복 제거(Deduplication), 품질 평가(Quality Assessment), 모달리티 균형 조정(Modality Balancing), 데이터 오염 탐지(Contamination Detection)는 학습 효율성(Learning Efficiency)과 평가 신뢰성(Evaluation Reliability)을 향상시키는 데 도움을 준다. 충분한 데이터 품질(Data Quality)과 다양성(Diversity)을 유지하지 않고 매개변수 수(Parameter Count)를 증가시키면 일반화(Generalization)가 제한되거나 바람직하지 않은 편향(Bias)이 강화되고, 학습 관측 데이터에 대한 과도한 암기(Memorization)가 발생할 수 있다.

대규모 모델 자기지도학습의 효과는 사전학습 손실(Pretraining Loss)의 개선을 넘어 평가되어야 한다. 선형 탐침(Linear Probing), 전체 미세조정(Full Fine-Tuning), 소수 샘플 적응(Few-Shot Adaptation), 검색 벤치마크(Retrieval Benchmark), 강건성 테스트(Robustness Testing)는 표현 품질(Representation Quality)에 대한 상호 보완적인 측정 방법을 제공한다. 여러 하위 도메인(Downstream Domain)에 걸친 평가는 증가된 모델 용량(Model Capacity)이 기존 자기지도 목적함수(Self-Supervised Objective)에 국한된 개선이 아니라 실제로 전이 가능한 지식(Transferable Knowledge)을 생성하는지를 판단하는 데 도움을 준다.

대규모 사전학습 모델(Large Pretrained Model)은 지식 증류(Knowledge Distillation)와 표현 전이(Representation Transfer)를 통해 소규모 아키텍처의 교사 모델(Teacher Model)로도 활용될 수 있다. 소규모 학생 모델(Student Model)은 교사 모델이 생성한 선택적 예측값(Prediction), 임베딩(Embedding), 중간 특징(Intermediate Feature)을 재현하도록 학습한다. 이러한 접근법은 조직이 비용이 많이 드는 사전학습 투자(Pretraining Investment)를 재활용하면서 임베디드 장치(Embedded Device), 엣지 컴퓨팅(Edge Computing), 지연 시간에 민감한 산업 응용 분야(Latency-Sensitive Industrial Application)에 적합한 연산 효율적 모델(Computationally Efficient Model)을 개발할 수 있도록 한다.

이러한 장점에도 불구하고 대규모 자기지도 모델은 상당한 경제적, 환경적, 운영적 과제(Economic, Environmental, and Operational Challenge)를 발생시킨다. 학습 비용(Training Cost), 에너지 소비량(Energy Consumption), 인프라 유지관리(Infrastructure Maintenance), 추론 지연 시간(Inference Latency), 모델 저장 요구사항(Model Storage Requirement)은 규모가 증가함에 따라 확대된다. 또한 대규모 모델이 사실적 정확성(Factual Accuracy), 공정성(Fairness), 강건성(Robustness), 안전성(Safety)을 자동으로 보장하는 것은 아니므로 전체 운영 수명주기(Operational Lifecycle)에 걸쳐 체계적인 평가(Systematic Evaluation)와 적절한 거버넌스(Governance)가 필요하다.

궁극적으로 대규모 모델 자기지도학습은 제한적으로 특화된 학습 시스템(Specialized Learning System)에서 재사용 가능한 표현 인프라(Reusable Representation Infrastructure)로의 전환을 의미한다. 이러한 접근법의 효과는 아키텍처 용량(Architectural Capacity), 유용한 정보를 포함하는 데이터(Informative Data), 연산 효율성(Computational Efficiency), 최적화 안정성(Optimization Stability), 하위 작업 적응성(Downstream Adaptability) 사이의 균형에 의존한다. 조화로운 스케일링(Coordinated Scaling)과 책임 있는 공학적 설계(Responsible Engineering)를 통해 대규모 자기지도 모델은 다목적이며 전이 가능한 인공지능 시스템(Versatile and Transferable Artificial Intelligence System)을 개발하기 위한 기반을 제공한다.

## 07.03 Distributed Training

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

분산 학습(Distributed Training)은 신경망 학습(Neural Network Training)의 작업 부하(Workload)를 여러 처리 장치(Processing Device), 컴퓨팅 노드(Computing Node), 상호 연결된 클러스터(Interconnected Cluster)에 분할하는 연산 접근법(Computational Approach)이다. 자기지도학습(Self-Supervised Learning, SSL)에서 분산 학습은 특히 중요하다. 대규모 모델(Large Model)과 방대한 비라벨 데이터셋(Unlabeled Dataset)은 개별 장치의 연산 및 메모리 용량(Computational and Memory Capacity)을 초과하는 경우가 많으므로 여러 가속기(Accelerator)에 걸친 조화로운 실행(Coordinated Execution)이 필요하다.

데이터 병렬화(Data Parallelism)는 가장 널리 사용되는 분산 학습 전략(Distributed Training Strategy) 중 하나이다. 각 처리 장치는 모델 복제본(Model Replica)을 유지하면서 학습 데이터(Training Data)의 서로 다른 부분집합(Subset)을 처리한다. 순전파(Forward Propagation)와 역전파(Backward Propagation) 이후 참여 장치 전체에서 기울기(Gradient)를 동기화하여 일관된 매개변수 갱신(Parameter Update)을 유지한다. 이러한 접근법은 전체 학습 과정에서 공유 모델 상태(Shared Model State)를 유지하면서 학습 처리량(Training Throughput)을 증가시킨다.

기울기 동기화(Gradient Synchronization)는 동기식 데이터 병렬 학습(Synchronous Data-Parallel Training)의 기본적인 연산이다. 전체 축소 연산(All-Reduce)과 같은 집단 통신 연산(Collective Communication Operation)은 개별 작업자(Worker)가 계산한 기울기를 집계하고 그 결과값을 참여 장치 전체에 분배한다. 효율적인 동기화(Synchronization)는 통신 오버헤드(Communication Overhead)를 최소화하며, 기반 통신 인프라(Communication Infrastructure)가 충분한 대역폭(Bandwidth)을 제공한다는 조건에서 모델 복제본이 일관된 갱신값을 수신하도록 보장한다.

모델 병렬화(Model Parallelism)는 전체 모델이 단일 가속기의 메모리 용량에 수용될 수 없을 때 신경망의 서로 다른 구성요소(Component)를 여러 처리 장치에 분산하는 방식이다. 개별 장치는 할당된 계층(Layer) 또는 연산 작업(Computational Operation)을 실행하면서 중간 활성화 값(Intermediate Activation)과 기울기를 교환한다. 이러한 전략은 더욱 큰 아키텍처(Architecture)의 학습을 가능하게 하지만, 추가적인 통신 의존성(Communication Dependency)과 실행 스케줄링 요구사항(Execution Scheduling Requirement)을 발생시킨다.

텐서 병렬화(Tensor Parallelism)는 개별 텐서(Tensor)와 수학적 연산(Mathematical Operation)을 여러 가속기에 분할함으로써 모델 병렬화를 확장한다. 대규모 가중치 행렬(Weight Matrix), 어텐션 연산(Attention Computation), 순방향 변환(Feedforward Transformation)은 더욱 작은 연산 단위(Computational Segment)로 분할될 수 있다. 이러한 접근법은 대규모 트랜스포머 아키텍처(Large Transformer Architecture)에서 특히 유용하지만, 그 효과는 장치 사이의 고대역폭(High Bandwidth), 저지연(Low Latency) 상호 연결(Interconnection)에 크게 의존한다.

파이프라인 병렬화(Pipeline Parallelism)는 신경망을 서로 다른 처리 장치에 할당되는 순차적 단계(Sequential Stage)로 분할한다. 학습 배치(Training Batch)는 이러한 단계를 조화롭게 이동하는 마이크로배치(Microbatch)로 세분화된다. 여러 단계에 걸쳐 순전파 연산(Forward Computation)과 역전파 연산(Backward Computation)을 중첩함으로써 파이프라인 병렬화는 가속기 활용률(Accelerator Utilization)을 향상시킨다. 다만 파이프라인 버블(Pipeline Bubble), 작업 부하 불균형(Workload Imbalance), 활성화 값 저장 요구사항(Activation Storage Requirement)을 신중하게 관리해야 한다.

매개변수 샤딩(Parameter Sharding)은 대규모 자기지도학습(Large-Scale Self-Supervised Training) 과정에서 메모리 소비량(Memory Consumption)을 감소시키기 위한 또 다른 중요한 전략을 제공한다. 모든 장치에서 모델 매개변수(Model Parameter), 기울기, 최적화기 상태(Optimizer State)의 완전한 복사본을 유지하는 대신 이러한 구성요소를 참여 작업자 전체에 분산한다. 완전 샤딩 데이터 병렬화(Fully Sharded Data Parallel, FSDP)와 제로 중복 최적화기(Zero Redundancy Optimizer, ZeRO)와 같은 프레임워크는 제한된 가속기 메모리 예산(Accelerator Memory Budget) 내에서 더욱 큰 모델을 학습할 수 있도록 한다.

분산 대조학습(Distributed Contrastive Learning)은 표현 비교(Representation Comparison)가 서로 다른 작업자에 의해 처리된 샘플(Sample)을 포함할 수 있기 때문에 추가적인 요구사항을 발생시킨다. 장치 간 특징 수집(Cross-Device Feature Gathering)을 통해 모델은 더욱 큰 음성 샘플 집합(Negative Sample Set)을 구성하고 분산 배치(Distributed Batch) 전반의 관계를 평가할 수 있다. 그러나 대조 목적함수(Contrastive Objective)를 설계할 때는 통신 비용(Communication Cost), 거짓 음성 샘플(False Negative), 기울기 전파(Gradient Propagation), 분산 임베딩(Distributed Embedding) 사이의 일관성을 고려해야 한다.

마스킹 모델링(Masked Modeling)은 복원 대상(Reconstruction Target) 또는 예측 대상(Prediction Target)이 개별 샘플에 대해 독립적으로 생성될 수 있는 경우가 많기 때문에 서로 다른 분산 학습 특성(Distributed Training Characteristic)을 나타낸다. 이는 기존 대조학습(Conventional Contrastive Learning)과 비교하여 장치 간 특징 비교(Cross-Device Feature Comparison)의 필요성을 감소시킨다. 따라서 효율적인 토큰 마스킹(Token Masking), 균형 잡힌 시퀀스 처리(Balanced Sequence Processing), 분산 데이터 로딩(Distributed Data Loading)은 효과적인 문맥적 표현 학습(Contextual Representation Learning)을 유지하면서 학습 처리량을 향상시킬 수 있다.

대규모 배치 학습(Large-Batch Training)은 여러 장치가 동시에 샘플을 처리하기 때문에 분산 자기지도학습(Distributed Self-Supervised Learning)과 함께 사용되는 경우가 많다. 전역 배치 크기(Global Batch Size)를 증가시키면 하드웨어 활용률(Hardware Utilization)을 향상시키고 각 최적화 단계(Optimization Step)에서 더욱 다양한 관측 데이터(Observation Data)를 제공할 수 있다. 그러나 지나치게 큰 배치는 기울기 통계(Gradient Statistics)와 수렴 동작(Convergence Behavior)을 변화시킬 수 있으므로 학습률(Learning Rate), 웜업 스케줄(Warmup Schedule), 최적화기 설정(Optimizer Setting), 학습 기간(Training Duration)을 조정해야 한다.

분산 데이터 파이프라인(Distributed Data Pipeline)은 대규모 학습 과정 전반에서 높은 가속기 활용률을 유지하는 데 필수적이다. 데이터셋 샤딩(Dataset Sharding), 병렬 전처리(Parallel Preprocessing), 비동기 로딩(Asynchronous Loading), 사전 인출(Prefetching), 분산 저장 시스템(Distributed Storage System)은 입력 병목 현상(Input Bottleneck)을 방지하는 데 도움을 준다. 적절한 샘플링 전략(Sampling Strategy)은 작업자가 충분히 다양한 관측 데이터를 수신하도록 보장하는 동시에 분산 데이터 파티션(Distributed Data Partition) 사이의 의도하지 않은 중복(Unintended Duplication), 비일관적인 데이터 증강(Inconsistent Augmentation), 과도한 불균형(Excessive Imbalance)을 방지해야 한다.

통신 인프라(Communication Infrastructure)는 분산 학습 시스템(Distributed Learning System)의 확장성(Scalability)에 큰 영향을 미친다. NVLink, 인피니밴드(InfiniBand), 고속 이더넷(High-Speed Ethernet)과 같은 기술은 기울기, 매개변수, 중간 활성화 값을 전송하는 데 서로 다른 대역폭과 지연 시간(Latency) 특성을 제공한다. 통신 인식 스케줄링(Communication-Aware Scheduling), 기울기 버킷화(Gradient Bucketing), 통신과 연산의 중첩(Overlapping Communication with Computation)은 동기화 지연(Synchronization Delay)을 감소시키고 전체 분산 학습 효율성(Distributed Training Efficiency)을 향상시킬 수 있다.

분산 학습이 더욱 큰 클러스터와 긴 실행 기간(Execution Period)으로 확장됨에 따라 결함 허용성(Fault Tolerance)은 더욱 중요해진다. 하드웨어 장애(Hardware Failure), 네트워크 중단(Network Interruption), 수치적 불안정성(Numerical Instability), 작업자 종료(Worker Termination)는 비용이 많이 드는 학습 과정을 중단시킬 수 있다. 분산 체크포인팅(Distributed Checkpointing), 자동 복구(Automatic Recovery), 최적화기 상태, 난수 생성기(Random Number Generator), 데이터 샘플링 위치(Data Sampling Position)의 일관된 복원은 학습 연속성(Training Continuity)과 실험 재현성(Experimental Reproducibility)을 유지하는 데 도움을 준다.

현대적인 분산 학습 프레임워크(Distributed Learning Framework)는 개발자가 모든 연산 작업을 수동으로 조정하지 않고도 병렬 학습 전략(Parallel Training Strategy)을 구현할 수 있도록 추상화(Abstraction)를 제공한다. PyTorch Distributed, TensorFlow Distributed Strategies, JAX 분산 실행(JAX Distributed Execution), DeepSpeed, Megatron-LM은 서로 다른 병렬화(Parallelism)와 메모리 최적화(Memory Optimization)의 조합을 지원한다. 프레임워크 선택(Framework Selection)은 아키텍처, 하드웨어 토폴로지(Hardware Topology), 확장성 요구사항(Scalability Requirement), 공학적 복잡도(Engineering Complexity)에 따라 달라진다.

분산 학습 성능(Distributed Training Performance)은 연산 효율성(Computational Efficiency)과 학습 효과(Learning Effectiveness) 모두를 통해 평가되어야 한다. 중요한 측정 항목에는 학습 처리량, 가속기 활용률, 통신 오버헤드, 메모리 소비량, 스케일링 효율성(Scaling Efficiency), 목표 검증 손실(Target Validation Loss)에 도달하는 데 필요한 시간이 포함된다. 더욱 빠른 분산 실행(Distributed Execution)이 표현 품질(Representation Quality), 일반화(Generalization), 적응 능력(Adaptation Capability)의 향상을 자동으로 보장하지는 않으므로 하위 작업 평가(Downstream Evaluation)는 여전히 필요하다.

궁극적으로 분산 학습은 현대적인 자기지도학습을 개별 하드웨어의 한계(Hardware Limitation)를 넘어 확장하는 데 필요한 연산 기반(Computational Foundation)을 제공한다. 효과적인 구현(Implementation)은 적절한 병렬화 전략(Parallelism Strategy), 효율적인 통신(Efficient Communication), 신뢰할 수 있는 데이터 파이프라인(Reliable Data Pipeline), 안정적인 최적화(Stable Optimization), 결함 허용 인프라(Fault-Tolerant Infrastructure)를 결합한다. 이러한 구성요소를 조화롭게 운영함으로써 조직은 실질적인 자원 제약(Resource Constraint) 내에서 더욱 큰 모델을 학습하고, 유용한 정보를 포함하는 더 많은 데이터(Informative Data)를 처리하며, 전이 가능한 표현(Transferable Representation)을 개발할 수 있다.

## 07.04 Efficiency Techniques [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

자기지도학습(Self-Supervised Learning, SSL)의 효율화 기법(Efficiency Technique)은 표현 품질(Representation Quality)을 유지하면서 학습 비용(Training Cost)을 감소시키도록 설계된 연산적, 아키텍처적, 알고리즘적 전략(Computational, Architectural, and Algorithmic Strategy)을 포괄한다. 모델 크기(Model Size)와 비라벨 데이터셋(Unlabeled Dataset)이 지속적으로 확장됨에 따라 효율적인 자원 활용(Resource Utilization)은 실용적인 구현(Practical Implementation)에 필수적이다. 이러한 기법은 연산 복잡도(Computational Complexity), 메모리 소비량(Memory Consumption), 통신 오버헤드(Communication Overhead), 에너지 소비량(Energy Expenditure), 학습 기간(Training Duration)을 개선하는 데 초점을 맞춘다.

혼합 정밀도 학습(Mixed-Precision Training)은 신경망 최적화(Neural Network Optimization) 과정에서 서로 다른 정밀도 수준(Precision Level)의 수치 형식(Numerical Format)을 결합하는 널리 사용되는 기법이다. 행렬 곱셈(Matrix Multiplication)과 같은 연산은 FP16 또는 BF16을 사용하여 수행할 수 있으며, 수치적으로 민감한 연산(Numerically Sensitive Computation)과 일부 최적화기 상태(Optimizer State)는 FP32 정밀도를 유지할 수 있다. 이러한 접근법은 안정적인 최적화(Stable Optimization)를 지원하면서 호환 가능한 하드웨어(Hardware)에서 메모리 소비량을 감소시키고 연산 처리량(Computational Throughput)을 증가시킨다.

기울기 누적(Gradient Accumulation)은 모든 샘플(Sample)을 동시에 처리하지 않고도 모델이 더욱 큰 유효 배치 크기(Effective Batch Size)를 확보할 수 있도록 한다. 여러 개의 작은 마이크로배치(Microbatch)로부터 계산된 기울기(Gradient)는 매개변수 갱신(Parameter Update)을 수행하기 전에 누적된다. 이러한 기법은 가속기 메모리(Accelerator Memory)가 물리적 배치 크기(Physical Batch Size)를 제한하는 경우에 특히 유용하다. 다만 전체 연산 작업 부하(Computational Workload)를 본질적으로 감소시키는 것은 아니며, 추가적인 실행 오버헤드(Execution Overhead)가 발생할 수 있다.

활성화 체크포인팅(Activation Checkpointing)은 순전파(Forward Propagation) 과정에서 선택된 중간 활성화 값(Intermediate Activation)만을 저장함으로써 메모리 요구사항(Memory Requirement)을 감소시킨다. 저장되지 않은 활성화 값은 전체 학습 과정에서 유지되는 대신 역전파(Backward Propagation) 과정에서 재계산(Recomputation)된다. 이러한 전략은 추가적인 연산을 수행하는 대신 메모리 소비량을 감소시켜 더욱 큰 아키텍처(Architecture), 더욱 긴 입력 시퀀스(Input Sequence), 증가된 배치 크기(Batch Size)가 제한된 가속기 메모리 예산(Accelerator Memory Budget) 내에서 동작할 수 있도록 한다.

효율적인 어텐션 메커니즘(Efficient Attention Mechanism)은 기존 트랜스포머 어텐션(Conventional Transformer Attention)과 관련된 연산 및 메모리 비용(Computational and Memory Cost)을 개선한다. 플래시어텐션(FlashAttention)과 같은 기법은 하드웨어 인식 연산(Hardware-Aware Computation)을 통해 메모리 전송(Memory Transfer)을 감소시키며, 희소 어텐션(Sparse Attention)과 선형 어텐션(Linear Attention) 변형 기법은 어텐션 패턴(Attention Pattern) 또는 연산 수식(Computational Formulation)을 변경한다. 이러한 접근법은 긴 텍스트 시퀀스(Text Sequence), 고해상도 이미지(High-Resolution Image), 방대한 다중모달 관측 데이터(Multimodal Observation)에 대한 학습 효율성(Training Efficiency)을 향상시킬 수 있다.

마스킹 모델링(Masked Modeling)은 입력 데이터의 선택된 부분만을 처리함으로써 연산 효율성(Computational Efficiency)을 향상시킬 수 있는 내재적인 기회를 제공한다. 마스킹 오토인코더(Masked Autoencoder, MAE)는 은폐된 이미지 패치(Concealed Image Patch)를 인코더 연산(Encoder Computation)에서 제외하고 상대적으로 경량화된 디코더(Lightweight Decoder)를 사용하여 누락된 정보를 복원할 수 있다. 이러한 비대칭 아키텍처(Asymmetric Architecture)는 문맥적 표현 학습(Contextual Representation Learning)을 촉진하면서 인코더 작업 부하(Encoder Workload)를 감소시키지만, 최적의 마스킹 비율(Masking Ratio)은 데이터셋과 학습 목적함수(Learning Objective)에 따라 달라진다.

효율적인 대조학습 기법(Efficient Contrastive Learning Technique)은 양성 표현(Positive Representation)과 음성 표현(Negative Representation)을 구성하고 비교하는 데 필요한 연산 요구사항(Computational Requirement)을 감소시키는 것을 목표로 한다. 모멘텀 인코더(Momentum Encoder), 특징 큐(Feature Queue), 메모리 뱅크(Memory Bank)는 지나치게 큰 물리적 배치를 요구하지 않고도 방대한 음성 샘플 집합(Negative Sample Collection)을 제공할 수 있다. 음성 샘플 비사용 접근법(Negative-Free Approach)과 자기 증류(Self-Distillation) 방법은 명시적인 음성 비교(Explicit Negative Comparison)에 대한 의존성을 감소시키는 대안적 목적함수(Alternative Objective)를 제공하지만, 표현 붕괴(Representation Collapse)를 방지하기 위한 메커니즘이 필요하다.

데이터 효율성(Data Efficiency)은 가용 관측 데이터(Available Observation)로부터 획득할 수 있는 유용한 학습 신호(Learning Signal)를 극대화하는 데 초점을 맞춘다. 데이터셋 중복 제거(Dataset Deduplication), 품질 필터링(Quality Filtering), 정보 기반 샘플링(Informative Sampling), 균형 잡힌 데이터 분포(Balanced Data Distribution)는 중복되거나 품질이 낮은 사례와 관련된 불필요한 연산을 감소시킬 수 있다. 신중하게 설계된 데이터 증강 전략(Augmentation Strategy)은 수집된 원시 데이터(Raw Data)의 양을 비례적으로 증가시키지 않고도 의미 있는 변동 특성(Meaningful Variation)을 도입하여 표현 학습(Representation Learning)을 더욱 향상시킨다.

점진적 학습 전략(Progressive Training Strategy)은 모델 최적화(Model Optimization)의 서로 다른 단계에 걸쳐 연산 요구량(Computational Demand)을 조정한다. 학습은 더욱 짧은 시퀀스(Shorter Sequence), 저해상도 이미지(Lower-Resolution Image), 소규모 아키텍처 구성(Smaller Architectural Configuration)으로 시작한 후 점진적으로 더 높은 연산 요구사항을 가진 설정을 도입할 수 있다. 이러한 접근법은 초기 단계 연산 비용(Early-Stage Computational Cost)을 감소시킬 수 있지만, 학습된 표현(Learned Representation)을 보존하고 최종 학습 목적함수(Final Training Objective)와의 일관성을 유지하도록 전환 과정(Transition Process)을 신중하게 설계해야 한다.

분산 효율화 기법(Distributed Efficiency Technique)은 통신 지연(Communication Delay)과 메모리 중복(Memory Redundancy)을 감소시킴으로써 여러 가속기의 활용률(Utilization)을 향상시킨다. 기울기 버킷화(Gradient Bucketing), 통신과 연산의 중첩(Communication-Computation Overlap), 매개변수 샤딩(Parameter Sharding), 토폴로지 인식 스케줄링(Topology-Aware Scheduling)은 동기화 오버헤드(Synchronization Overhead)를 최소화하는 데 도움을 준다. 모델 아키텍처와 하드웨어 특성(Hardware Characteristic)에 따라 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism)를 결합하면 분산 연산 자원(Distributed Computational Resources)을 더욱 효과적으로 배분할 수 있다.

지식 증류(Knowledge Distillation)는 대규모 교사 모델(Teacher Model)로부터 소규모 학생 모델(Student Model)로 표현 또는 예측값(Prediction)을 이전함으로써 운영 효율성(Operational Efficiency)을 향상시킨다. 자기지도학습에서 학생 네트워크(Student Network)는 광범위한 수동 주석(Manual Annotation)을 요구하지 않고도 교사 임베딩(Teacher Embedding), 확률 분포(Probability Distribution), 중간 특징(Intermediate Feature)을 재현하도록 학습할 수 있다. 이러한 접근법은 유용한 사전학습 능력(Pretrained Capability)을 보존하면서 추론 지연 시간(Inference Latency), 메모리 요구사항, 배포 비용(Deployment Cost)을 감소시킬 수 있다.

매개변수 효율적 미세조정(Parameter-Efficient Fine-Tuning, PEFT)은 사전학습된 자기지도 모델(Pretrained Self-Supervised Model)을 하위 응용 분야(Downstream Application)에 적응시키는 과정에서 요구되는 연산 및 저장 요구사항(Computational and Storage Requirement)을 감소시킨다. 저순위 적응(Low-Rank Adaptation, LoRA), 어댑터(Adapter), 선택적 매개변수 동결(Selective Parameter Freezing)과 같은 기법은 제한된 학습 가능 매개변수(Trainable Parameter)의 부분집합만을 갱신한다. 이러한 방법을 통해 조직은 여러 작업(Task) 또는 운영 도메인(Operational Domain)에 대한 독립적이고 소규모의 적응 구성(Compact Adaptation)을 유지하면서 대규모 사전학습 표현(Large Pretrained Representation)을 재사용할 수 있다.

모델 압축 기법(Model Compression Technique)은 양자화(Quantization), 가지치기(Pruning), 아키텍처 단순화(Architectural Simplification)를 통해 배포 효율성(Deployment Efficiency)을 더욱 향상시킨다. 양자화는 모델 가중치(Model Weight) 또는 활성화 값(Activation)의 수치 정밀도(Numerical Precision)를 감소시키는 반면, 가지치기는 상대적으로 중요도가 낮은 매개변수 또는 연산 구조(Computational Structure)를 제거한다. 이러한 기법은 주로 추론 효율성(Inference Efficiency)을 목표로 하지만, 실제 운영 배포(Operational Deployment)에 앞서 표현 품질, 하위 작업 정확도(Downstream Accuracy), 하드웨어 호환성(Hardware Compatibility)에 미치는 영향을 평가해야 한다.

PyTorch와 같은 프레임워크(Framework)를 활용한 실용적인 구현은 자동 혼합 정밀도(Automatic Mixed Precision), 기울기 누적, 활성화 체크포인팅, 최적화된 데이터 로딩(Optimized Data Loading)을 통합 학습 워크플로(Unified Training Workflow) 내에서 결합할 수 있다. 프로파일링 도구(Profiling Tool)는 메모리 병목 현상(Memory Bottleneck), 비효율적인 연산자(Inefficient Operator), 통신 지연, 가속기 유휴 시간(Accelerator Idle Period)을 식별하는 데 도움을 준다. 최적화 기법을 점진적으로 적용하면 엔지니어는 각 기법의 개별적인 기여도(Individual Contribution)를 측정하고 수치적 문제(Numerical Problem) 또는 수렴 관련 문제(Convergence-Related Problem)를 탐지할 수 있다.

효율성 평가(Efficiency Evaluation)는 단순한 학습 속도(Training Speed) 이상의 요소를 고려해야 한다. 관련 측정 항목에는 초당 처리 샘플 수(Samples Processed per Second), 최대 메모리 소비량(Peak Memory Consumption), 에너지 사용량(Energy Usage), 연산 비용(Computational Cost), 목표 검증 손실(Target Validation Loss)에 도달하는 데 필요한 시간, 하위 작업 표현 품질(Downstream Representation Quality)이 포함된다. 높은 처리량(Throughput)이 반드시 더욱 빠른 수렴(Faster Convergence)이나 향상된 일반화(Better Generalization)로 이어지는 것은 아니므로 비교 과정에서는 일관된 하드웨어 조건(Hardware Condition)과 평가 프로토콜(Evaluation Protocol)을 사용해야 한다.

궁극적으로 효율화 기법은 대규모 자기지도학습(Large-Scale Self-Supervised Learning)을 더욱 접근 가능하고 지속 가능한 공학 분야(Sustainable Engineering Discipline)로 발전시킨다. 이러한 기법의 효과는 특정 시스템의 주요 연산 병목(Computational Bottleneck), 메모리 병목(Memory Bottleneck), 데이터 병목(Data Bottleneck), 통신 병목(Communication Bottleneck)을 해결하는 상호 보완적 방법(Complementary Method)을 선택하는 데 의존한다. 균형 잡힌 효율화 전략(Balanced Efficiency Strategy)은 인프라 비용(Infrastructure Cost)을 제어하고 모델 품질(Model Quality)을 유지하며 다양한 컴퓨팅 환경(Computing Environment)에서 실용적인 배포(Practical Deployment)를 지원하는 동시에 확장 가능한 표현 학습(Scalable Representation Learning)을 가능하게 한다.

## 07.05 SSL in Foundation Models

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

자기지도학습(Self-Supervised Learning, SSL)은 다양한 하위 응용 분야(Downstream Application)를 지원하도록 설계된 대규모 신경망(Large-Scale Neural Network)인 기반 모델(Foundation Model)의 근본적인 학습 패러다임(Training Paradigm)을 제공한다. 기반 모델은 수동으로 주석이 지정된 데이터셋(Manually Annotated Dataset)에 전적으로 의존하는 대신 방대한 데이터 집합(Data Collection)의 구조로부터 지도 신호(Supervisory Signal)를 도출한다. 이러한 접근법은 여러 작업(Task)과 도메인(Domain)에 걸쳐 적응할 수 있는 범용 표현(General-Purpose Representation)의 획득을 가능하게 한다.

기반 모델은 광범위한 사전학습(Broad Pretraining)과 후속 적응(Subsequent Adaptation)을 강조한다는 점에서 기존의 작업 특화 모델(Conventional Task-Specific Model)과 차이가 있다. 자기지도 목적함수(Self-Supervised Objective)는 이러한 모델이 구체적인 하위 작업 요구사항(Downstream Requirement)을 접하기 전에 통계적 관계(Statistical Relationship), 의미적 구조(Semantic Structure), 문맥적 의존성(Contextual Dependency)을 포착하도록 유도한다. 그 결과 획득된 사전학습 표현(Pretrained Representation)은 분류(Classification), 예측(Prediction), 생성(Generation), 추론(Reasoning), 의사결정(Decision-Making)을 위한 재사용 가능한 연산 기반(Reusable Computational Foundation)을 제공한다.

대규모 언어 모델(Large Language Model, LLM)은 자기지도학습을 통해 개발된 기반 모델의 대표적인 사례이다. 자기회귀 언어 모델링(Autoregressive Language Modeling)은 선행 문맥 정보(Preceding Contextual Information)로부터 후속 토큰(Subsequent Token)을 예측하도록 신경망을 학습시키는 반면, 마스킹 언어 모델링(Masked Language Modeling)은 주변 관측 데이터(Surrounding Observation)로부터 은폐된 토큰(Concealed Token)을 예측한다. 이러한 목적함수는 언어 모델(Language Model)이 방대한 텍스트 데이터셋(Textual Dataset)으로부터 언어적 구조(Linguistic Structure), 의미적 관계(Semantic Relationship), 문맥적 표현(Contextual Representation)을 획득할 수 있도록 한다.

비전 기반 모델(Vision Foundation Model)은 대규모 이미지 집합(Image Collection)으로부터 전이 가능한 표현(Transferable Representation)을 학습하기 위해 자기지도 목적함수를 활용한다. 마스킹 이미지 모델링(Masked Image Modeling), 대조학습(Contrastive Learning), 자기 증류(Self-Distillation)는 시각적 인코더(Visual Encoder)가 광범위한 수동 주석(Manual Annotation) 없이 구조적 정보(Structural Information), 의미적 정보(Semantic Information), 공간적 정보(Spatial Information)를 포착하도록 유도한다. 마스킹 오토인코더(Masked Autoencoder, MAE)와 DINOv2 같은 모델은 자기지도 시각적 사전학습(Self-Supervised Visual Pretraining)이 분류, 분할(Segmentation), 검색(Retrieval), 기타 인지 작업(Perception Task)을 어떻게 지원할 수 있는지를 보여준다.

다중모달 기반 모델(Multimodal Foundation Model)은 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 센서 관측 데이터(Sensor Observation)를 포함하는 이질적인 정보 원천(Heterogeneous Information Source)으로 표현 학습(Representation Learning)을 확장한다. 교차 모달 정렬(Cross-Modal Alignment)과 예측 학습(Predictive Learning)은 이러한 모델이 공유 표현 공간(Shared Representation Space) 내에서 상호 보완적인 정보(Complementary Information)를 연관시킬 수 있도록 한다. 이미지와 설명문 집합(Image-Caption Collection)과 같이 자연적으로 쌍을 이루는 데이터(Naturally Paired Data)는 모든 학습 사례(Training Example)에 대해 기존의 작업별 주석(Task-Specific Annotation)을 요구하지 않고도 지도 신호를 제공할 수 있다.

생성형 기반 모델(Generative Foundation Model)은 복잡한 데이터 분포(Data Distribution) 내부의 근본적인 패턴(Underlying Pattern)을 학습하기 위해 예측 기반 목적함수(Predictive Objective)와 복원 기반 목적함수(Reconstruction-Based Objective)를 활용한다. 자기회귀 생성(Autoregressive Generation), 마스킹 복원(Masked Reconstruction), 잡음 제거 목적함수(Denoising Objective)는 학습 관측 데이터(Training Observation)로부터 구조적 관계(Structural Relationship)를 추출하기 위한 서로 다른 메커니즘(Mechanism)을 제공한다. 이러한 학습된 표현(Learned Representation)은 텍스트, 이미지, 오디오, 비디오 및 기타 콘텐츠의 생성을 지원하지만, 생성된 출력(Generated Output)이 반드시 사실적 정확성(Factual Accuracy)을 보장하는 것은 아니다.

자기지도학습은 로보틱스(Robotics)와 물리적 인공지능(Physical Artificial Intelligence)을 위한 기반 모델 개발에도 기여한다. 방대한 로봇 궤적(Robot Trajectory), 환경 관측 데이터(Environmental Observation), 센서 측정값(Sensor Measurement), 상호작용 시퀀스(Interaction Sequence)는 공간적 표현(Spatial Representation), 시간적 표현(Temporal Representation), 행동적 표현(Behavioral Representation)을 학습할 수 있는 기회를 제공한다. 미래 관측 데이터 예측(Future Observation Prediction), 누락된 센서 정보 복원(Missing Sensor Information Reconstruction), 행동 조건부 상태 전이 모델링(Action-Conditioned Transition Modeling)은 인지(Perception), 계획(Planning), 제어(Control)를 지원할 수 있다.

기반 모델의 확장성(Scalability)은 모델 용량(Model Capacity), 데이터셋 크기(Dataset Size), 연산 자원(Computational Resource)의 조화로운 증가에 의존한다. 자기지도 목적함수는 수동 라벨링 요구사항(Manual Labeling Requirement)을 비례적으로 증가시키지 않고도 방대한 데이터 집합을 활용할 수 있도록 한다. 그러나 효과적인 스케일링(Effective Scaling)을 위해서는 불필요한 자원 소비(Resource Expenditure)와 성능 향상 폭의 감소(Diminishing Performance Improvement)를 방지할 수 있도록 데이터 품질(Data Quality), 아키텍처 설계(Architectural Design), 최적화 안정성(Optimization Stability), 연산 효율성(Computational Efficiency)을 신중하게 고려해야 한다.

데이터 공학(Data Engineering)은 자기지도 기반 모델(Self-Supervised Foundation Model)의 능력(Capability)과 한계(Limitation)를 결정하는 데 중요한 역할을 한다. 데이터셋 필터링(Dataset Filtering), 중복 제거(Deduplication), 데이터 오염 탐지(Contamination Detection), 도메인 균형 조정(Domain Balancing), 품질 평가(Quality Assessment)는 사전학습 과정에서 획득되는 표현에 영향을 미친다. 부적절한 데이터 거버넌스(Data Governance)는 모델이 상당한 연산 용량(Computational Capacity)과 표현 용량(Representational Capacity)을 갖추고 있더라도 체계적 편향(Systematic Bias), 개인정보 보호 위험(Privacy Risk), 과도한 암기(Excessive Memorization), 신뢰할 수 없는 평가 결과(Unreliable Evaluation Result)를 초래할 수 있다.

전이학습(Transfer Learning)은 자기지도 사전학습(Self-Supervised Pretraining)과 실용적인 기반 모델 응용 분야(Foundation Model Application)를 연결한다. 사전학습된 인코더(Pretrained Encoder)와 생성형 아키텍처(Generative Architecture)는 선형 탐침(Linear Probing), 전체 미세조정(Full Fine-Tuning), 매개변수 효율적 미세조정(Parameter-Efficient Fine-Tuning, PEFT), 작업별 예측 모듈(Task-Specific Prediction Module)을 통해 적응할 수 있다. 이러한 적응 전략(Adaptation Strategy)은 하위 작업 개발(Downstream Development)에 필요한 라벨 데이터(Labeled Data)와 연산 자원의 양을 감소시키는 동시에 조직이 이전에 획득한 표현을 재사용할 수 있도록 한다.

제로샷 학습(Zero-Shot Learning)과 소수 샘플 학습(Few-Shot Learning)은 광범위한 사전학습을 통해 개발된 일부 기반 모델의 적응성(Adaptability)을 보여준다. 제로샷 학습은 작업별 매개변수 갱신(Task-Specific Parameter Update) 없이 모델이 이전에 접하지 않은 작업(Unseen Task)을 수행할 수 있도록 하는 반면, 소수 샘플 학습은 제한된 수의 사례(Limited Example)를 활용하여 예측 또는 적응(Adaptation)을 유도한다. 이러한 능력은 사전학습 목적함수(Pretraining Objective), 데이터셋 다양성(Dataset Diversity), 아키텍처 특성(Architectural Characteristic), 학습된 표현과 목표 작업(Target Task) 사이의 정렬(Alignment)에 의존한다.

명령어 튜닝(Instruction Tuning), 선호도 최적화(Preference Optimization), 강화학습(Reinforcement Learning)은 기반 모델의 사용성(Usability)과 행동 정렬(Behavioral Alignment)을 향상시킴으로써 자기지도 사전학습을 보완할 수 있다. 이러한 후속 학습 단계(Subsequent Training Stage)는 기존 자기지도 목적함수와는 다른 추가적인 지도 신호(Additional Supervisory Signal)를 도입한다. 사전학습(Pretraining)과 후속 학습(Post-Training)을 구분하는 것은 범용 표현(General Representation)이 응용 지향적 모델 능력(Application-Oriented Model Capability)으로 어떻게 발전하는지를 이해하는 데 중요하다.

자기지도 기반 모델을 평가하기 위해서는 여러 작업, 도메인, 운영 조건(Operating Condition)에 걸친 종합적인 평가(Comprehensive Assessment)가 필요하다. 사전학습 손실(Pretraining Loss)만으로는 학습된 표현의 신뢰성(Reliability)이나 범용 적용 가능성(General Applicability)을 확립할 수 없다. 하위 작업 벤치마크(Downstream Benchmark), 분포 변화 테스트(Distribution Shift Testing), 강건성 평가(Robustness Evaluation), 보정 측정(Calibration Measurement), 안전성 평가(Safety Assessment)는 모델 성능(Model Performance), 적응성, 운영상 한계(Operational Limitation)에 관한 상호 보완적인 근거(Complementary Evidence)를 제공한다.

기반 모델은 학습 비용(Training Cost), 에너지 소비량(Energy Consumption), 데이터 소유권(Data Ownership), 지식재산권(Intellectual Property), 개인정보 보호(Privacy), 배포 요구사항(Deployment Requirement)과 관련된 상당한 공학적 과제(Engineering Challenge)와 거버넌스 과제(Governance Challenge)를 발생시킨다. 자기지도학습은 수동 주석에 대한 의존성을 감소시키지만 이러한 책임(Responsibility)을 제거하는 것은 아니다. 따라서 효과적인 기반 모델 개발(Foundation Model Development)을 위해서는 투명한 데이터 관리(Transparent Data Management), 재현 가능한 학습 절차(Reproducible Training Procedure), 체계적인 평가(Systematic Evaluation), 지속적인 운영 모니터링(Continuous Operational Monitoring)이 필요하다.

궁극적으로 자기지도학습은 언어(Language), 비전(Vision), 다중모달 지능(Multimodal Intelligence), 로보틱스, 과학 컴퓨팅(Scientific Computing)에 걸쳐 기반 모델을 위한 재사용 가능한 표현 인프라(Reusable Representation Infrastructure)를 확립한다. 이러한 학습 패러다임의 효과는 유용한 정보를 포함하는 데이터(Informative Data), 확장 가능한 아키텍처(Scalable Architecture), 효율적인 최적화(Efficient Optimization), 신뢰할 수 있는 적응 메커니즘(Reliable Adaptation Mechanism)을 통합하는 데 의존한다. 기반 모델은 대규모 사전학습(Large-Scale Pretraining)을 다양한 인공지능 응용 분야(Artificial Intelligence Application)를 위한 전이 가능한 능력(Transferable Capability)으로 전환함으로써 이러한 패러다임을 확장한다.
