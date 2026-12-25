**Volume 12. Self Supervised and Semi Supervised Learning**

# 04. Semi Supervised Learning

## 04.00 Why Semi Supervised

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

준지도 학습(Semi-Supervised Learning)은 제한된 양의 레이블 데이터(Labeled Data)와 상대적으로 훨씬 많은 양의 비레이블 데이터(Unlabeled Data)를 결합하여 예측 성능(Predictive Performance)과 일반화(Generalization) 능력을 향상시키는 기계학습(Machine Learning) 패러다임이다. 이는 충분한 고품질 레이블 학습 샘플을 확보하기 어렵다는 인공지능(Artificial Intelligence)의 근본적인 문제를 해결한다. 비레이블 관측 데이터를 폐기하는 대신, 데이터에 내재된 통계적 정보(Statistical Information)와 구조적 정보(Structural Information)를 학습 과정에 통합한다.

전통적인 지도 학습(Supervised Learning)은 관측값과 목표 변수(Target Variable) 사이의 관계를 설정하기 위해 명시적으로 주석이 지정된 입력-출력 쌍(Input-Output Pair)에 의존한다. 이러한 접근 방식은 우수한 성능을 달성할 수 있지만, 그 효과는 일반적으로 사용 가능한 주석(Annotation)의 양, 품질 및 다양성에 따라 달라진다. 특히 주석 작업에 전문 지식, 전문가의 판단 또는 광범위한 수동 검사가 필요한 경우, 원시 데이터(Raw Data)를 수집하는 비용보다 레이블을 지정하는 비용이 훨씬 높다.

비지도 학습(Unsupervised Learning)은 명시적인 인간의 지도 없이 패턴(Pattern), 군집(Cluster), 잠재 구조(Latent Structure)를 발견하는 대안적인 접근 방식을 제공한다. 그러나 발견된 표현(Representation)이 특정 하위 작업(Downstream Task)에서 요구하는 의미적 범주(Semantic Category)와 반드시 일치하는 것은 아니다. 준지도 학습은 레이블이 지정된 샘플을 활용하여 작업별 의미를 설정하는 동시에 비레이블 관측 데이터를 활용하여 입력 공간(Input Space)의 광범위한 분포를 특성화함으로써 이러한 간극을 해소한다.

준지도 학습의 근본적인 동기는 비레이블 데이터가 소규모 레이블 데이터셋(Labeled Dataset)만으로는 식별하기 어려운 의미 있는 관계를 드러낼 수 있다는 점이다. 입력 분포(Input Distribution)의 구조가 목표 클래스(Target Class)와 관련되어 있다면, 이러한 관계는 학습 과정에 추가적인 제약 조건(Constraint)을 제공한다. 결과적으로 모델은 모든 학습 관측값에 명시적인 주석을 요구하지 않고도 더욱 적절한 결정 경계(Decision Boundary)를 형성할 수 있다.

준지도 학습이 효과적으로 작동하는 이유는 여러 이론적 가정(Theoretical Assumption)을 통해 설명할 수 있다. 평활성 가정(Smoothness Assumption)은 의미 있는 특징 공간(Feature Space)에서 서로 가까운 관측값들이 일반적으로 유사한 예측 결과를 생성해야 한다는 것을 의미한다. 군집 가정(Cluster Assumption)은 동일한 고밀도 군집에 속하는 관측값들이 동일한 클래스 레이블을 공유할 가능성이 높다는 것을 의미한다. 다양체 가정(Manifold Assumption)은 고차원 관측값이 관련 의미 정보를 포함하는 저차원 구조(Low-Dimensional Structure) 근처에 분포하는 경우가 많다는 것을 제안한다.

이러한 가정은 분류 경계(Classification Boundary)가 상대적으로 적은 관측값을 포함하는 영역을 통과하도록 유도하는 저밀도 분리(Low-Density Separation) 원리를 뒷받침한다. 충분하지 않은 레이블 데이터로 학습된 지도 학습 모델은 데이터가 밀집된 영역을 통과하도록 결정 경계를 설정할 수 있다. 비레이블 관측 데이터를 통합하면 이러한 영역을 식별하고, 데이터의 근본적인 조직 구조를 더욱 효과적으로 반영하는 결정 경계를 형성하도록 모델을 유도할 수 있다.

준지도 학습은 일반적으로 지도 학습 목적함수(Supervised Objective)와 비지도 학습 목적함수(Unsupervised Objective)를 통합된 최적화 프레임워크(Optimization Framework) 내에서 결합한다. 지도 학습 목적함수는 모델의 예측값과 검증된 레이블 사이의 불일치를 측정하며, 비지도 학습 목적함수는 비레이블 관측 데이터에 대한 바람직한 모델 동작을 유도한다. 가중치 계수(Weighting Coefficient)는 이러한 목적함수의 상대적인 영향력을 제어하여 신뢰할 수 있는 인간의 지도 정보와 비레이블 데이터에서 추출된 정보 사이의 균형을 유지하도록 한다.

일관성 정규화(Consistency Regularization)는 비레이블 관측 데이터를 활용하는 중요한 메커니즘이다. 이는 입력 데이터가 의미적 특성을 보존하는 변환(Transformation)을 거치더라도 모델이 유사한 예측 결과를 생성하도록 유도한다. 예를 들어, 이미지 분류기(Image Classifier)는 이미지의 밝기, 방향 또는 크기가 적절한 범위에서 변경되더라도 동일한 예측 결과를 유지해야 한다. 이러한 접근 방식은 예측 안정성(Prediction Stability)을 향상시키고 입력 분포의 불필요한 변화에 대한 민감도를 감소시킬 수 있다.

엔트로피 최소화(Entropy Minimization)는 비레이블 관측 데이터에 대해 높은 신뢰도를 가진 예측을 유도하는 또 다른 메커니즘이다. 모델이 여러 경쟁 클래스에 유사한 확률을 할당하면 예측 엔트로피(Predictive Entropy)는 상대적으로 높아진다. 이러한 불확실성(Uncertainty)을 감소시키면 더욱 명확한 클래스 분리(Class Separation)를 유도하고 저밀도 결정 경계(Low-Density Decision Boundary)의 형성을 지원할 수 있다. 그러나 과도한 엔트로피 최소화는 잘못된 예측을 강화할 수 있으므로 적절한 정규화(Regularization)와 신뢰도 관리(Confidence Management)가 필수적이다.

현대적인 준지도 학습 알고리즘(Semi-Supervised Learning Algorithm)은 학습 효과를 향상시키기 위해 상호 보완적인 학습 메커니즘을 결합한다. 믹스매치(MixMatch)는 일관성 정규화, 추정 레이블(Estimated Label), 엔트로피 감소(Entropy Reduction), 데이터 보간(Data Interpolation)을 하나의 통합된 프레임워크로 구성한다. 픽스매치(FixMatch)는 신뢰도 기반 의사 레이블링(Confidence-Based Pseudo-Labeling)과 약한 증강(Weak Augmentation) 및 강한 증강(Strong Augmentation)이 적용된 입력 사이의 일관성 정규화를 결합한다. 두 접근 방식은 학습 신호가 적절하게 제어될 경우 비레이블 관측 데이터가 유용한 지도 정보를 제공할 수 있음을 보여준다.

준지도 학습은 자기지도 학습(Self-Supervised Learning)과 밀접하게 관련되어 있지만, 두 학습 방식의 주요 목적은 서로 다르다. 자기지도 학습은 유용한 표현을 획득하기 위해 원시 데이터의 구조에서 직접 지도 신호(Supervisory Signal)를 생성한다. 준지도 학습은 정의된 예측 작업(Predictive Task)의 성능을 향상시키기 위해 레이블 관측 데이터와 비레이블 관측 데이터를 명시적으로 통합한다. 이러한 두 패러다임은 자기지도 사전학습(Self-Supervised Pretraining) 이후 준지도 작업 적응(Semi-Supervised Task Adaptation)을 수행하는 방식으로 상호 보완될 수 있다.

준지도 학습의 경제적 이점(Economic Advantage)은 특히 산업 환경(Industrial Environment)에서 중요하다. 제조 검사 시스템(Manufacturing Inspection System), 의료 영상 플랫폼(Medical Imaging Platform), 자율주행 차량(Autonomous Vehicle), 로봇 인식 시스템(Robotic Perception System)은 지속적으로 대량의 원시 관측 데이터를 생성한다. 모든 관측 데이터에 수동으로 주석을 지정하는 것은 현실적으로 어려운 경우가 많다. 준지도 학습은 조직이 이러한 데이터 자원에서 추가적인 학습 가치를 추출하는 동시에 중요한 샘플에 주석 작업 예산(Annotation Budget)을 집중할 수 있도록 한다.

그럼에도 불구하고 비레이블 데이터가 모델 성능을 자동으로 향상시키는 것은 아니다. 분포 변화(Distribution Shift), 클래스 불균형(Class Imbalance), 분포 외 관측 데이터(Out-of-Distribution Observation), 부정확한 의사 레이블(Pseudo-Label)은 잘못된 학습 신호를 유발할 수 있다. 모델이 자체적으로 생성한 잘못된 예측을 반복적으로 강화하면 확증 편향(Confirmation Bias)이 발생할 수 있다. 따라서 신뢰할 수 있는 준지도 학습 시스템을 구축하려면 신중한 데이터 선택(Data Selection), 신뢰도 보정(Confidence Calibration), 데이터 증강 설계(Augmentation Design), 목적함수 균형 조정(Objective Balancing), 검증된 레이블을 활용한 독립적 검증(Independent Validation)이 필요하다.

궁극적으로 준지도 학습은 전적으로 주석에 의존하는 개발 방식에서 더욱 데이터 효율적인 인공지능(Data-Efficient Artificial Intelligence)으로의 전환을 의미한다. 그 효과는 레이블 데이터와 비레이블 데이터의 분포 사이의 관계, 생성된 지도 신호의 신뢰성(Reliability), 근본적인 학습 가정(Learning Assumption)의 적합성에 따라 달라진다. 제한된 인간의 지식(Human Knowledge)과 풍부한 관측 데이터(Observational Data)를 통합함으로써 준지도 학습은 확장 가능하고 적응력 있는 인공지능 시스템(Scalable and Adaptable AI System)을 구축하기 위한 실용적인 기반을 확립한다.

## 04.01 Labeled vs Unlabeled Data

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

레이블 데이터(Labeled Data)와 비레이블 데이터(Unlabeled Data)는 준지도 학습(Semi-Supervised Learning)에서 사용되는 두 가지 근본적인 정보 범주를 나타낸다. 레이블 데이터는 명시적으로 정의된 목표값(Target Value)과 연결된 입력 관측값을 포함하는 반면, 비레이블 데이터는 대응하는 목표 주석(Target Annotation)이 없는 관측값으로 구성된다. 이러한 두 데이터 범주의 상호 보완적인 역할을 이해하는 것은 제한된 지도 정보와 풍부한 원시 정보를 효과적으로 활용하는 학습 시스템을 설계하는 데 필수적이다.

레이블 데이터는 기계학습 모델(Machine Learning Model)이 입력 특징(Input Feature)과 원하는 출력(Desired Output) 사이의 관계를 설정할 수 있도록 직접적인 지도 신호(Supervisory Signal)를 제공한다. 분류 작업(Classification Task)에서 레이블은 의미적 범주(Semantic Category)를 식별하며, 회귀 작업(Regression Task)에서는 연속적인 수치 값을 지정한다. 더욱 복잡한 응용 분야에서 레이블은 모델의 예상 동작을 정의하는 경계 상자(Bounding Box), 분할 마스크(Segmentation Mask), 시간적 주석(Temporal Annotation) 또는 구조화된 설명(Structured Description)을 포함할 수 있다.

비레이블 데이터는 대응하는 목표 변수(Target Variable)에 대한 명시적인 정보가 없는 관측값을 포함한다. 대표적인 예로는 주석이 없는 이미지, 원시 텍스트 문서(Raw Text Document), 오디오 녹음(Audio Recording), 센서 측정값(Sensor Measurement), 연속적인 비디오 스트림(Video Stream)이 있다. 이러한 관측값은 올바른 예측 결과를 직접 지정하지 않지만, 의미 있는 표현(Representation)과 더욱 효과적인 결정 경계(Decision Boundary)의 형성을 지원할 수 있는 통계적 관계(Statistical Relationship), 구조적 패턴(Structural Pattern), 의미적 규칙성(Semantic Regularity)을 포함한다.

레이블 데이터와 비레이블 데이터의 가용성(Availability)은 실제 환경에 따라 상당한 차이를 보인다. 현대의 디지털 시스템(Digital System)은 카메라, 센서, 통신 네트워크(Communication Network), 운영 데이터베이스(Operational Database)를 통해 지속적으로 방대한 양의 원시 관측 데이터를 생성한다. 그러나 이러한 관측 데이터를 정확하게 레이블이 지정된 데이터셋으로 변환하려면 추가적인 자원이 필요하다. 결과적으로 많은 실용적인 기계학습 프로젝트에서는 사용 가능한 원시 데이터와 검증된 주석 사이에 상당한 불균형(Imbalance)이 발생한다.

레이블 데이터의 비용은 목표 작업(Target Task)의 복잡성과 주석 작업에 필요한 전문성에 따라 달라진다. 기본적인 이미지 분류(Image Classification)는 상대적으로 저렴한 수동 레이블링(Manual Labeling)으로 수행할 수 있지만, 의료 진단(Medical Diagnosis), 산업 결함 식별(Industrial Defect Identification), 자율주행 인식(Autonomous Driving Perception)은 전문 지식이나 상세한 공간적 주석(Spatial Annotation)을 요구한다. 준지도 학습은 수동으로 레이블이 지정된 관측 데이터에 대한 전적인 의존도를 감소시킴으로써 이러한 경제적 제약(Economic Constraint)을 해결한다.

수학적 관점(Mathematical Perspective)에서 레이블 데이터는 입력 변수(Input Variable)와 목표 변수의 결합 확률분포(Joint Distribution)에서 추출된 샘플을 나타내는 반면, 비레이블 데이터는 입력 변수의 주변 확률분포(Marginal Distribution)에서 추출된 샘플을 제공한다. 레이블 데이터셋은 입력과 출력 사이의 관계를 추정하는 데 사용된다. 비레이블 데이터셋은 입력 분포(Input Distribution)의 조직 구조, 밀도(Density), 변동성(Variability), 기하학적 구조(Geometric Structure)에 대한 추가적인 정보를 제공한다.

비레이블 데이터의 유용성(Usefulness)은 입력 분포의 구조가 예측 작업(Predictive Task)과 관련된 정보를 포함하는지에 따라 달라진다. 동일한 의미적 범주에 속하는 관측값들이 일관된 군집(Cluster)이나 다양체(Manifold)를 형성하는 경우, 비레이블 샘플은 이러한 데이터의 근본적인 조직 구조를 식별하는 데 도움을 줄 수 있다. 그러나 입력 분포가 목표 범주(Target Category)와 관련이 없다면, 추가적인 비레이블 관측 데이터는 제한적인 이점만 제공하거나 오히려 예측 성능(Predictive Performance)을 저하시킬 수 있다.

준지도 학습은 상호 보완적인 최적화 목적함수(Optimization Objective)를 통해 레이블 관측 데이터와 비레이블 관측 데이터를 통합한다. 지도 손실(Supervised Loss)은 검증된 목표 레이블에 대한 예측 오차(Prediction Error)를 측정하는 반면, 비지도 손실(Unsupervised Loss)은 주석이 없는 관측 데이터에 대한 적절한 모델 동작을 유도한다. 이러한 목적함수는 분리되거나 결합된 미니배치(Mini-Batch) 내에서 평가될 수 있으며, 가중치 계수(Weighting Coefficient)는 학습 과정에서 각 데이터 범주의 상대적인 기여도를 제어한다.

레이블 관측 데이터와 비레이블 관측 데이터 사이의 비율(Ratio)은 중요한 설계 고려 사항(Design Consideration)이다. 수천 개의 비레이블 샘플과 수백 개의 레이블 샘플만 포함하는 데이터셋이라도 레이블 부분집합(Labeled Subset)이 목표 클래스를 충분히 대표한다면 효과적인 준지도 학습을 지원할 수 있다. 그러나 비레이블 데이터의 양을 증가시키는 것만으로는 누락된 범주, 부정확한 주석 또는 중요한 운영 조건(Operating Condition)에 대한 불충분한 데이터 포괄 범위(Data Coverage)를 반드시 보완할 수 있는 것은 아니다.

데이터 품질(Data Quality)은 관측값에 명시적인 레이블이 포함되어 있는지와 관계없이 필수적이다. 레이블 데이터셋에는 주석 오류(Annotation Error), 일관되지 않은 레이블링 기준(Labeling Standard), 모호한 범주(Ambiguous Category), 체계적인 인간 편향(Systematic Human Bias)이 존재할 수 있다. 비레이블 데이터셋에는 손상된 관측값(Corrupted Observation), 중복 샘플(Duplicate Sample), 관련 없는 정보, 분포 외 샘플(Out-of-Distribution Sample)이 포함될 수 있다. 따라서 효과적인 준지도 학습을 위해서는 체계적인 데이터 정제(Data Cleaning), 필터링(Filtering), 검증(Validation), 분포 분석(Distribution Analysis)이 필요하다.

레이블 데이터셋과 비레이블 데이터셋 사이의 분포 정렬(Distribution Alignment)은 특히 중요하다. 두 데이터셋이 유사한 환경에서 생성되고 상호 호환되는 의미적 범주를 나타내는 경우, 비레이블 관측 데이터는 검증된 레이블이 제공하는 정보를 강화할 수 있다. 반면 상당한 분포 변화(Distribution Shift)가 존재하면 모델은 잘못된 관계를 학습할 수 있다. 도메인 적응(Domain Adaptation), 샘플 선택(Sample Selection), 불확실성 추정(Uncertainty Estimation), 분포 인식 가중치 부여(Distribution-Aware Weighting)는 이러한 문제를 완화하는 데 도움을 줄 수 있다.

일관성 정규화(Consistency Regularization)와 엔트로피 최소화(Entropy Minimization)는 비레이블 관측 데이터가 명시적인 목표 주석 없이도 학습에 기여할 수 있는 방법을 보여준다. 일관성 정규화는 의미적으로 동등한 변환(Semantically Equivalent Transformation)에 대해 안정적인 예측을 유도하는 반면, 엔트로피 최소화는 비레이블 샘플에 대해 높은 신뢰도를 가진 예측을 촉진한다. 이러한 메커니즘은 강건성(Robustness)을 향상시키고 의미 있는 클래스 분리(Class Separation)를 유도할 수 있는 추가적인 제약 조건을 도입함으로써 지도 학습을 보완한다.

의사 레이블링(Pseudo-Labeling)은 레이블 데이터셋과 비레이블 데이터셋을 연결하는 또 다른 메커니즘을 제공한다. 검증된 주석을 사용하여 초기 학습된 모델은 이전에 레이블이 지정되지 않은 관측 데이터에 대해 추정 레이블(Estimated Label)을 생성한다. 이후 선택된 예측 결과는 추가적인 지도 신호로 학습 과정에 통합된다. 부정확한 의사 레이블이 체계적인 예측 오류(Systematic Prediction Error)를 점진적으로 강화하는 것을 방지하기 위해 신뢰도 임계값(Confidence Threshold), 불확실성 추정, 독립적 검증(Independent Validation)이 필요하다.

믹스매치(MixMatch)와 픽스매치(FixMatch)와 같은 현대적인 준지도 학습 알고리즘은 레이블 데이터와 비레이블 데이터가 통합된 학습 파이프라인(Training Pipeline) 내에서 어떻게 결합될 수 있는지를 보여준다. 믹스매치는 추정 레이블, 데이터 증강(Data Augmentation), 엔트로피 감소(Entropy Reduction), 보간(Interpolation)을 결합한다. 반면 픽스매치는 약하게 증강된 관측 데이터(Weakly Augmented Observation)에서 생성된 높은 신뢰도의 예측 결과를 사용하여 강하게 증강된 관측 데이터(Strongly Augmented Observation)를 지도한다. 두 접근 방식은 비레이블 데이터에서 신뢰할 수 있는 학습 신호를 추출하는 것의 중요성을 강조한다.

비레이블 데이터의 기여도를 평가하려면 일관된 레이블 검증 데이터셋(Validation Dataset)과 테스트 데이터셋(Test Dataset)을 사용하는 통제 실험(Controlled Experiment)이 필요하다. 레이블 관측 데이터만을 사용하여 학습된 지도 학습 기준 모델(Supervised Baseline)은 준지도 학습을 통해 달성된 성능 향상을 측정하기 위한 기준을 제공한다. 궁극적인 목적은 단순히 학습 데이터의 양을 최대화하는 것이 아니라, 신뢰할 수 있는 지도 정보와 관련성 높은 관측 정보를 결합하여 정확하고 강건하며 데이터 효율적인 학습(Data-Efficient Learning)을 달성하는 것이다.

## 04.02 Consistency Regularization

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

일관성 정규화(Consistency Regularization)는 동일한 입력 관측값(Input Observation)의 서로 다른 변형에 대해 모델이 유사한 예측 결과를 생성하도록 유도하는 준지도 학습(Semi-Supervised Learning)의 핵심 기법이다. 기본 원리는 관측값의 의미적 특성(Semantic Meaning)을 보존하는 변환(Transformation)이 해당 예측 결과를 크게 변화시키지 않아야 한다는 것이다. 이러한 원리를 통해 비레이블 데이터(Unlabeled Data)는 명시적인 인간의 주석 없이도 학습 과정에 의미 있는 제약 조건(Constraint)을 제공할 수 있다.

일관성 정규화의 이론적 기반(Theoretical Foundation)은 기계학습(Machine Learning)의 평활성 가정(Smoothness Assumption)과 밀접하게 관련되어 있다. 이러한 가정은 의미 있는 특징 공간(Feature Space)에서 서로 가까운 위치에 존재하는 관측값들이 일반적으로 유사한 출력을 생성해야 한다는 것을 의미한다. 입력 분포(Input Distribution)의 국소적 이웃 영역(Local Neighborhood) 내에서 예측 안정성(Prediction Stability)을 강제함으로써 일관성 정규화는 모델 동작의 급격한 변화를 억제하고 더욱 신뢰할 수 있는 결정 경계(Decision Boundary)의 형성을 지원한다.

전통적인 지도 학습(Supervised Learning)은 주로 레이블 학습 샘플(Labeled Training Sample)에 대한 예측 정확도(Prediction Accuracy)를 최적화한다. 레이블 관측 데이터가 제한적인 경우, 모델은 사용 가능한 주석을 충족하지만 이전에 관측되지 않은 샘플에 대해서는 효과적으로 일반화(Generalization)하지 못하는 결정 경계를 형성할 수 있다. 일관성 정규화는 비레이블 관측 데이터에 추가적인 제약 조건을 부과하여 입력 데이터의 의미 있는 변화에도 모델이 일관된 예측을 유지하도록 유도함으로써 이러한 한계를 해결한다.

일관성 정규화의 수학적 정식화(Mathematical Formulation)는 일반적으로 지도 분류 손실(Supervised Classification Loss)과 비지도 일관성 손실(Unsupervised Consistency Loss)을 결합한다. 지도 학습 구성 요소는 예측값과 검증된 레이블 사이의 불일치를 측정하는 반면, 일관성 구성 요소는 교란이 적용된 비레이블 관측 데이터(Perturbed Unlabeled Observation)에서 생성된 예측값 사이의 차이를 측정한다. 가중치 계수(Weighting Coefficient)는 최적화 과정에서 일관성 목적함수(Consistency Objective)의 상대적인 영향력을 결정한다.

데이터 증강(Data Augmentation)은 일관성 정규화를 구현하기 위해 가장 널리 사용되는 메커니즘 중 하나이다. 컴퓨터 비전(Computer Vision)에서는 이미지 자르기(Cropping), 수평 반전(Horizontal Flipping), 적절한 회전(Moderate Rotation), 밝기 조정(Brightness Adjustment)과 같은 변환을 통해 동일한 이미지의 대체 뷰(Alternative View)를 생성한다. 이러한 변환이 관련 클래스의 정체성(Class Identity)을 보존하는 경우, 모델은 증강된 뷰 전체에서 일관된 예측을 생성하도록 유도되며, 이를 통해 불필요한 시각적 변화에 대한 저항성을 향상시킬 수 있다.

일관성 정규화는 입력 관측값을 직접 수정하는 대신 모델 내부에 교란(Perturbation)을 적용할 수도 있다. 드롭아웃(Dropout), 확률적 신경망 연산(Stochastic Network Operation), 제어된 특징 교란(Controlled Feature Perturbation)은 동일한 입력을 처리하기 위한 서로 다른 계산 경로(Computational Pathway)를 생성한다. 이러한 계산 경로에서 생성된 예측 결과 사이의 일치성을 유도하면 내부 변동(Internal Fluctuation)에 대한 민감도(Sensitivity)가 감소하며, 다양한 계산 조건에서 학습된 표현(Learned Representation)의 안정성을 향상시킬 수 있다.

일관성 손실함수(Consistency Loss Function)의 선택은 예측 결과의 일치성(Prediction Agreement)을 측정하는 방법을 결정한다. 평균제곱오차(Mean Squared Error)는 예측 확률분포(Predicted Probability Distribution) 사이의 수치적 차이를 비교하며, 쿨백-라이블러 발산(Kullback-Leibler Divergence)은 확률분포 사이의 불일치를 측정한다. 하나의 예측 결과가 고정된 지도 목표(Fixed Supervisory Target)로 사용되는 경우 교차 엔트로피(Cross-Entropy)도 활용할 수 있다. 적절한 손실함수의 선택은 예측 형식(Prediction Format), 최적화 동작(Optimization Behavior), 생성된 목표값의 신뢰성에 따라 달라진다.

교사-학생 아키텍처(Teacher-Student Architecture)는 안정적인 일관성 목표값(Consistency Target)을 생성하기 위한 효과적인 프레임워크를 제공한다. 학생 모델(Student Model)은 기울기 기반 최적화(Gradient-Based Optimization)를 통해 학습하는 반면, 교사 모델(Teacher Model)은 비레이블 관측 데이터에 대한 참조 예측값(Reference Prediction)을 생성한다. 평균 교사(Mean Teacher) 접근 방식에서는 학생 모델 매개변수의 지수 이동 평균(Exponential Moving Average)을 사용하여 교사 모델의 매개변수를 갱신하며, 이를 통해 단기적인 예측 변동을 감소시키고 더욱 안정적인 지도 신호(Supervisory Signal)를 제공할 수 있다.

가상 적대적 학습(Virtual Adversarial Training)은 예측 분포(Predicted Distribution)에 상당한 변화를 유발하는 작은 입력 교란(Input Perturbation)을 식별함으로써 일관성 정규화를 확장한다. 이 방법은 무작위로 선택된 변환에만 의존하는 대신 모델의 국소적 민감도(Local Model Sensitivity)와 관련된 교란을 추정한다. 이후 모델은 이러한 변화에 저항하도록 최적화되며, 이를 통해 출력이 특히 불안정한 방향에서 더욱 평활한 예측 동작(Smooth Prediction Behavior)을 유도한다.

현대적인 준지도 학습 알고리즘(Semi-Supervised Learning Algorithm)은 일관성 정규화와 신뢰도 기반 의사 레이블링(Confidence-Based Pseudo-Labeling)을 결합하는 경우가 많다. 픽스매치(FixMatch)는 약하게 증강된 관측 데이터(Weakly Augmented Observation)에서 목표 예측값(Target Prediction)을 생성하고, 예측 신뢰도가 설정된 신뢰도 임계값(Confidence Threshold)을 초과하면 동일한 입력의 강하게 증강된 버전(Strongly Augmented Version)을 지도하는 데 활용한다. 이러한 메커니즘은 예측 안정성과 선택적 지도(Selective Supervision)를 통합하여 학습 과정에서 불확실한 목표값의 영향력을 감소시킨다.

일관성 정규화의 효과는 교란의 선택과 강도(Perturbation Intensity)에 크게 의존한다. 지나치게 약한 변환은 충분한 학습 제약 조건을 제공하지 못할 수 있으며, 지나치게 강한 변환은 관측값의 의미적 정체성(Semantic Identity)을 변경할 수 있다. 따라서 적절한 데이터 증강 정책(Augmentation Policy)은 응용 분야(Application Domain)의 특성, 예측 작업에서 요구되는 불변성(Invariance), 정확한 분류에 필요한 정보를 반영해야 한다.

학습 안정성(Training Stability)은 지도 학습 목적함수와 일관성 목적함수의 상대적인 가중치 설정에도 의존한다. 학습 초기에는 모델이 충분히 의미 있는 표현을 획득하지 못했기 때문에 비레이블 관측 데이터에 대한 예측 결과의 신뢰성이 낮을 수 있다. 일관성 가중치(Consistency Weight)를 점진적으로 증가시키거나 불확실한 예측 결과를 필터링하면 부정확한 목표값을 강화할 위험을 감소시킬 수 있다. 이러한 전략은 검증된 지도 정보(Verified Supervision)와 추론된 학습 신호(Inferred Learning Signal) 사이에서 더욱 신뢰할 수 있는 균형을 형성하도록 지원한다.

일관성 정규화는 이미지 분류(Image Classification)를 넘어 자연어 처리(Natural Language Processing), 음성 인식(Speech Recognition), 시계열 분석(Time-Series Analysis), 로봇 인식(Robotic Perception)을 포함한 다양한 분야에 적용된다. 텍스트 변환(Text Transformation)은 관련 의미적 의도(Semantic Intent)를 보존해야 하며, 오디오 교란(Audio Perturbation)은 작업별 음향 정보(Acoustic Information)를 유지해야 한다. 로봇 시스템에서는 근본적인 목표 정보가 변경되지 않는 조건에서 센서 잡음(Sensor Noise), 조명(Illumination), 관측 시점(Viewpoint)의 변화가 더욱 강건한 인식(Robust Perception)을 지원할 수 있다.

다양한 장점에도 불구하고 일관성 정규화가 예측의 정확성(Prediction Correctness)을 보장하는 것은 아니다. 특히 초기 지도 정보가 충분하지 않거나 비레이블 데이터에 익숙하지 않은 범주가 포함된 경우, 모델은 여러 변환에 걸쳐 일관되게 잘못된 예측을 생성할 수 있다. 확증 편향(Confirmation Bias), 분포 변화(Distribution Shift), 부적절한 데이터 증강 정책은 체계적인 오류(Systematic Error)를 강화할 수 있다. 따라서 신뢰도 보정(Confidence Calibration), 대표성 있는 레이블 샘플(Representative Labeled Sample), 독립적 평가(Independent Evaluation)는 여전히 필수적인 안전장치이다.

일관성 정규화의 효과는 동일한 레이블 데이터셋과 독립적인 검증 조건(Independent Validation Condition)을 사용하여 지도 학습 기준 모델(Supervised Baseline)과 통제된 비교 실험을 수행함으로써 평가해야 한다. 예측 정확도, 강건성(Robustness), 보정(Calibration), 데이터 증강에 대한 민감도(Sensitivity to Augmentation)는 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 궁극적으로 일관성 정규화는 비레이블 관측 데이터를 구조적 학습 제약 조건(Structural Learning Constraint)으로 변환하여 더욱 안정적이고 일반화 능력이 우수하며 데이터 효율적인 준지도 학습 시스템(Data-Efficient Semi-Supervised Learning System)의 구축을 지원한다.

## 04.03 Entropy Minimization

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

엔트로피 최소화(Entropy Minimization)는 모델이 비레이블 관측 데이터(Unlabeled Observation)에 대해 높은 신뢰도를 가진 예측을 생성하도록 유도하는 준지도 학습(Semi-Supervised Learning)의 중요한 기법이다. 근본적인 목적은 예측 확률분포(Predicted Probability Distribution) 내의 불확실성(Uncertainty)을 감소시켜 비레이블 데이터(Unlabeled Data)가 학습 과정에 추가적인 제약 조건(Constraint)을 제공할 수 있도록 하는 것이다. 신뢰할 수 있는 레이블 지도 정보와 결합하면 클래스 분리(Class Separation), 결정 경계 배치(Decision Boundary Placement), 예측 일반화(Predictive Generalization)를 향상시킬 수 있다.

엔트로피(Entropy)는 정보 이론(Information Theory)에서 유래한 개념으로, 확률분포(Probability Distribution) 내의 불확실성을 수학적으로 측정하는 척도를 제공한다. 분류 작업(Classification Task)에서 모델이 여러 경쟁 클래스에 유사한 확률을 할당하면 예측 엔트로피(Predictive Entropy)가 높아진다. 반대로 확률분포가 특정 클래스에 집중되면 엔트로피가 낮아진다. 엔트로피 최소화는 모델이 모호한 예측(Ambiguous Prediction)에서 더욱 명확한 클래스 할당(Class Assignment)으로 전환하도록 유도한다.

분류 모델(Classification Model)의 예측 엔트로피는 각 클래스의 예측 확률에 해당 확률의 로그(Logarithm)를 곱한 값들을 모두 합산한 후 음수 부호를 적용하여 계산한다. 모든 클래스에 걸쳐 균등한 확률분포(Uniform Probability Distribution)가 형성되면 최대 엔트로피(Maximum Entropy)가 발생하는 반면, 확률분포가 하나의 클래스에 완전히 집중되면 엔트로피는 0이 된다. 이러한 수학적 특성(Mathematical Property)을 통해 엔트로피는 비레이블 학습 샘플에서 생성된 예측값에 직접 적용할 수 있는 미분 가능한 최적화 목적함수(Differentiable Optimization Objective)로 활용된다.

엔트로피 최소화의 이론적 동기(Theoretical Motivation)는 군집 가정(Cluster Assumption) 및 저밀도 분리(Low-Density Separation) 원리와 밀접하게 관련되어 있다. 동일한 의미적 범주(Semantic Category)에 속하는 관측값들이 특징 공간(Feature Space) 내에서 일관된 영역을 형성한다면, 해당 영역 내의 예측 결과는 일반적으로 높은 신뢰도를 가져야 한다. 예측 엔트로피를 최소화하면 결정 경계(Decision Boundary)가 데이터가 밀집된 영역을 통과하는 것을 억제하고, 의미 있는 데이터 군집(Data Cluster) 사이에 배치되도록 유도할 수 있다.

전통적인 지도 학습(Supervised Learning)에서 교차 엔트로피 손실(Cross-Entropy Loss)은 예측값이 명시적으로 제공된 목표 레이블(Target Label)과 일치하도록 유도한다. 그러나 비레이블 관측 데이터에는 검증된 목표값(Verified Target)이 포함되어 있지 않으므로 직접적인 지도 학습 최적화(Supervised Optimization)가 불가능하다. 엔트로피 최소화는 예측 확률분포에만 작용함으로써 이러한 한계를 해결한다. 어떤 클래스가 올바른 의미적 범주를 나타내는지 명시적으로 알지 못하더라도 높은 예측 신뢰도(Prediction Confidence)를 유도할 수 있다.

엔트로피 기반 준지도 학습(Entropy-Based Semi-Supervised Learning)의 전체 학습 목적함수(Training Objective)는 일반적으로 지도 분류 손실(Supervised Classification Loss)과 비지도 엔트로피 손실(Unsupervised Entropy Loss)을 결합한다. 지도 학습 구성 요소는 작업별 의미적 관계(Task-Specific Semantic Relationship)를 설정하는 반면, 엔트로피 구성 요소는 비레이블 관측 데이터에 대해 높은 신뢰도의 예측을 유도한다. 가중치 계수(Weighting Coefficient)는 이러한 목적함수의 상대적인 중요도를 결정하고, 검증된 지도 정보와 추론된 구조적 정보(Inferred Structural Information) 사이의 균형에 영향을 미친다.

엔트로피 최소화의 효과는 초기 모델(Initial Model)의 품질과 레이블 학습 샘플(Labeled Training Sample)의 대표성(Representativeness)에 따라 달라진다. 모델이 이미 의미 있는 클래스 구분(Class Distinction)을 획득했다면 비레이블 관측 데이터의 불확실성을 감소시키는 과정에서 이러한 구분을 더욱 강화할 수 있다. 그러나 초기 예측이 부정확한 경우 엔트로피 최소화는 잘못된 범주에 대한 신뢰도를 증가시켜 예측 성능(Predictive Performance)을 향상시키는 대신 체계적인 오류(Systematic Error)를 강화할 수 있다.

엔트로피 최소화와 일관성 정규화(Consistency Regularization)는 비레이블 데이터를 활용하기 위한 상호 보완적인 메커니즘을 제공한다. 일관성 정규화는 의미적으로 동등한 변환(Semantically Equivalent Transformation)에 대해 안정적인 예측을 유도하는 반면, 엔트로피 최소화는 이러한 예측이 더욱 명확해지도록 유도한다. 데이터 분포(Data Distribution)에 대한 근본적인 가정이 충분히 유효하다면, 이러한 메커니즘을 결합하여 안정성과 높은 신뢰도를 동시에 갖춘 예측 결과를 생성할 수 있다.

온도 스케일링(Temperature Scaling)과 예측 첨예화(Prediction Sharpening)는 예측 확률분포의 집중도(Concentration)를 제어하는 데 사용되는 관련 기법이다. 예측 첨예화는 일반적으로 1보다 작은 온도 매개변수(Temperature Parameter)를 적용하여 부드러운 확률분포(Soft Probability Distribution)를 더욱 집중된 목표 분포로 변환한다. 첨예화가 엔트로피 최소화를 직접적으로 대체하는 것은 아니지만, 생성된 지도 신호(Supervisory Signal)의 모호성을 감소시키고 더욱 명확한 클래스 할당을 유도함으로써 유사한 학습 목적을 지원할 수 있다.

현대적인 준지도 학습 알고리즘(Semi-Supervised Learning Algorithm)은 다양한 메커니즘을 통해 엔트로피 감소(Entropy Reduction)를 통합한다. 믹스매치(MixMatch)는 증강된 비레이블 관측 데이터(Augmented Unlabeled Observation)에서 생성된 추정 레이블 분포(Estimated Label Distribution)를 레이블 샘플과 결합하기 전에 명시적으로 첨예화한다. 반면 픽스매치(FixMatch)는 충분히 높은 신뢰도를 가진 예측을 선택하고 이를 경성 의사 레이블(Hard Pseudo-Label)로 변환한다. 두 방법 모두 명확한 예측을 유도하지만, 최적화 절차(Optimization Procedure)와 불확실성 처리 방식은 직접적인 엔트로피 최소화와 차이가 있다.

엔트로피 최소화의 중요한 한계는 퇴화 해(Degenerate Solution)와 클래스 붕괴(Class Collapse)가 발생할 가능성이 있다는 것이다. 엔트로피 목적함수(Entropy Objective)는 의미적 정확성(Semantic Correctness)을 독립적으로 검증하지 않으므로, 모델이 모든 비레이블 관측 데이터를 동일한 클래스에 할당하면서도 극도로 낮은 엔트로피를 달성할 수 있다. 지도 학습 목적함수(Supervised Objective), 대표성 있는 레이블 샘플, 분포 정렬(Distribution Alignment), 적절한 클래스 균형 조정 메커니즘(Class-Balancing Mechanism)은 이러한 해를 방지하고 의미 있는 예측 다양성(Prediction Diversity)을 유지하는 데 도움을 준다.

클래스 불균형(Class Imbalance)과 분포 변화(Distribution Shift)는 엔트로피 기반 학습(Entropy-Based Learning)에 추가적인 문제를 발생시킨다. 다수 클래스(Majority Class)가 학습 데이터 분포를 지배하는 경우, 엔트로피 최소화는 해당 클래스의 예측을 강화하는 동시에 소수 범주(Minority Category)에 대한 인식 능력을 감소시킬 수 있다. 익숙하지 않은 클래스에 속하는 비레이블 관측 데이터에도 정당한 근거 없이 높은 신뢰도의 클래스 할당이 이루어질 수 있다. 신뢰도 보정(Confidence Calibration), 분포 외 탐지(Out-of-Distribution Detection), 분포 인식 가중치 부여(Distribution-Aware Weighting)는 이러한 바람직하지 않은 영향을 완화하는 데 도움을 줄 수 있다.

엔트로피 최소화의 가중치 설정(Weighting)과 스케줄링(Scheduling)은 학습 안정성(Training Stability)에 상당한 영향을 미친다. 최적화 초기에 강한 엔트로피 페널티(Entropy Penalty)를 적용하면 유용한 표현(Representation)이 형성되기 전에 신뢰할 수 없는 예측을 성급하게 강화할 수 있다. 엔트로피 손실 가중치(Entropy Loss Weight)를 점진적으로 증가시키면 지도 학습이 초기 클래스 구분을 형성할 수 있다. 선택적 엔트로피 최소화(Selective Entropy Minimization)는 예측 결과가 지나치게 불확실하거나 신뢰하기 어려운 관측 데이터를 제외할 수도 있다.

엔트로피 최소화는 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 음성 인식(Speech Recognition), 산업 검사(Industrial Inspection), 로봇 인식(Robotic Perception)에 적용될 수 있다. 이러한 분야의 비레이블 관측 데이터는 수동으로 주석을 지정하는 데 높은 비용이 필요한 의미 있는 패턴을 포함하는 경우가 많다. 그럼에도 불구하고 예측 신뢰도를 정확성이 보장된 것으로 해석해서는 안 된다. 특히 과도한 신뢰도를 가진 오류(Overconfident Error)가 심각한 운영상 결과를 초래할 수 있는 안전 필수 환경(Safety-Critical Environment)에서는 더욱 주의해야 한다.

엔트로피 최소화를 평가하려면 단순히 예측 불확실성(Predictive Uncertainty)의 감소를 측정하는 것 이상의 분석이 필요하다. 지도 학습 기준 모델(Supervised Baseline)과의 통제된 비교 실험에서는 분류 정확도(Classification Accuracy), 소수 클래스 성능(Minority-Class Performance), 보정(Calibration), 강건성(Robustness), 분포 변화에 대한 일반화 능력을 검토해야 한다. 궁극적으로 엔트로피 최소화는 비레이블 관측 데이터를 최적화 제약 조건(Optimization Constraint)으로 변환하는 실용적인 메커니즘을 제공하지만, 그 성공 여부는 예측 신뢰도와 의미적 정확성, 신뢰할 수 있는 지도 정보 사이의 균형을 유지하는 데 달려 있다.

## 04.04 MixMatch

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

믹스매치(MixMatch)는 일관성 정규화(Consistency Regularization), 엔트로피 감소(Entropy Reduction), 레이블 추정(Label Guessing), 데이터 보간(Data Interpolation)을 하나의 통합된 학습 프레임워크(Training Framework)로 결합하는 준지도 학습(Semi-Supervised Learning) 알고리즘이다. 2019년에 소개된 이 알고리즘은 제한된 수의 레이블 관측 데이터만 사용할 수 있는 상황에서 분류 성능(Classification Performance)을 향상시키기 위해 설계되었다. 근본적인 목적은 검증된 레이블이 제공하는 의미적 지도 정보(Semantic Guidance)를 유지하면서 비레이블 데이터(Unlabeled Data)로부터 신뢰할 수 있는 지도 정보를 추출하는 것이다.

믹스매치의 개발 동기(Motivation)는 개별적인 준지도 학습 기법의 한계에서 비롯된다. 일관성 정규화는 안정적인 예측을 유도하지만 반드시 높은 신뢰도를 보장하지는 않으며, 엔트로피 최소화(Entropy Minimization)는 높은 신뢰도를 유도하지만 독립적으로 정확성을 보장하지는 않는다. 믹스매치는 이러한 상호 보완적인 메커니즘을 보간 기반 정규화(Interpolation-Based Regularization)와 결합하여 단일 최적화 과정(Optimization Process) 내에서 예측 안정성(Prediction Stability), 클래스 분리(Class Separation), 일반화(Generalization) 능력을 향상시킨다.

믹스매치의 학습 절차(Training Procedure)는 레이블 데이터셋(Labeled Dataset)과 비레이블 데이터셋(Unlabeled Dataset)에서 미니배치(Mini-Batch)를 샘플링하는 것으로 시작한다. 레이블 관측 데이터는 검증된 목표 분포(Verified Target Distribution)와 연결되며, 분류 작업(Classification Task)에서는 일반적으로 원-핫 인코딩 벡터(One-Hot Encoded Vector)로 표현된다. 비레이블 관측 데이터에는 명시적인 목표값이 없으므로 추정된 지도 신호(Estimated Supervisory Signal)가 필요하다. 알고리즘은 모델 최적화를 위해 두 데이터 범주를 결합하기 전에 데이터 증강과 목표값 구성(Target Construction)을 수행한다.

데이터 증강(Data Augmentation)은 믹스매치 프레임워크에서 핵심적인 역할을 수행한다. 각 레이블 관측 데이터에는 의미적 범주(Semantic Category)를 보존하는 무작위 변환(Random Transformation)이 적용되며, 각 비레이블 관측 데이터에는 여러 차례 변환을 적용하여 대체 뷰(Alternative View)를 생성한다. 모델은 이러한 증강된 뷰를 독립적으로 처리하여 여러 예측 확률분포(Predicted Probability Distribution)를 생성한다. 이러한 예측 결과는 동일한 근본적 관측 데이터에 서로 다른 변환을 적용했을 때 발생하는 모델 동작의 변화를 반영한다.

레이블 추정(Label Guessing)은 믹스매치가 비레이블 관측 데이터에 대한 추정 목표값(Estimated Target)을 생성하는 메커니즘이다. 여러 증강된 뷰에서 획득한 예측 확률분포를 평균화(Averaging)하여 통합된 예측값(Consolidated Prediction)을 생성한다. 평균화는 개별 변환에 대한 민감도(Sensitivity)를 감소시키고 일부 예측 변동(Prediction Fluctuation)을 억제할 수 있다. 결과적으로 생성된 확률분포는 원본 비레이블 관측 데이터와 관련된 의미적 범주에 대한 초기 추정값(Initial Estimate)을 제공한다.

이후 평균화된 확률분포의 엔트로피(Entropy)를 감소시키기 위해 예측 첨예화(Prediction Sharpening)를 적용한다. 1보다 작은 온도 매개변수(Temperature Parameter)는 지배적인 클래스(Dominant Class)의 상대적인 확률을 증가시키는 동시에 가능성이 낮은 클래스의 확률을 감소시킨다. 결과적으로 첨예화된 분포(Sharpened Distribution)는 반드시 경성 클래스 할당(Hard Class Assignment)으로 변환되는 것이 아니라 연성 목표값(Soft Target)으로 유지된다. 이러한 연산은 대체 클래스의 확률 정보를 보존하면서 더욱 명확한 예측을 유도한다.

첨예화된 목표 분포(Sharpened Target Distribution)는 해당 비레이블 관측 데이터의 각 증강 버전(Augmented Version)에 할당된다. 이러한 공유 목표값(Shared Target)은 동일한 입력에 적용된 여러 변환 사이에서 일관성 제약 조건(Consistency Constraint)을 형성한다. 믹스매치는 공통의 추정 분포를 향해 예측값을 최적화함으로써 모델이 증강된 뷰 사이에서 의미적 일치성(Semantic Agreement)을 유지하도록 유도한다. 이러한 메커니즘의 효과는 변환의 의미적 유효성(Semantic Validity)과 추정 목표값의 정확성에 따라 달라진다.

믹스업(MixUp)은 믹스매치 알고리즘의 또 다른 핵심 구성 요소이다. 이는 입력 샘플 쌍과 대응하는 목표 분포 사이에 가중 선형 보간(Weighted Linear Interpolation)을 수행하여 합성 학습 관측 데이터(Synthetic Training Observation)를 생성한다. 보간 계수(Interpolation Coefficient)는 베타 분포(Beta Distribution)에서 샘플링되며, 기존 믹스매치 절차는 주 샘플(Primary Sample)의 기여도가 더 높도록 구성된다. 이러한 과정은 관측 데이터 사이에서 더욱 평활한 모델 동작(Smooth Model Behavior)을 유도하고 개별 학습 샘플에 대한 과도한 의존도를 감소시킨다.

레이블 관측 데이터에만 적용되는 전통적인 믹스업과 달리, 믹스매치는 증강된 레이블 샘플과 비레이블 샘플을 결합한 데이터 집합을 사용하여 보간을 수행한다. 검증된 레이블(Verified Label)과 추정된 연성 목표값(Estimated Soft Target)은 동일한 보간 과정에 참여한다. 이러한 통합을 통해 두 데이터 범주의 정보가 학습된 결정 경계(Decision Boundary)에 영향을 미칠 수 있으며, 학습 공간(Training Space) 내에서 보간된 관측 데이터 사이에 근사적으로 선형적인 예측 동작(Linear Prediction Behavior)을 유도한다.

믹스매치의 최적화 목적함수(Optimization Objective)는 지도 손실(Supervised Loss)과 비지도 손실(Unsupervised Loss)로 구성된다. 지도 학습 구성 요소는 일반적으로 교차 엔트로피(Cross-Entropy)를 사용하여 예측값과 보간된 레이블 목표값(Interpolated Labeled Target)을 비교한다. 비지도 학습 구성 요소는 평균제곱오차(Mean Squared Error)를 사용하여 예측 확률분포와 보간된 추정 목표값(Interpolated Estimated Target) 사이의 차이를 측정한다. 가중치 계수(Weighting Coefficient)는 지도 분류 목적함수에 대한 비지도 목적함수의 상대적인 기여도를 제어한다.

비지도 손실 가중치(Unsupervised Loss Weight)는 일반적으로 학습 초기 단계에서 점진적으로 증가한다. 이러한 스케줄링 전략(Scheduling Strategy)은 모델이 추정 목표값에 크게 의존하기 전에 레이블 관측 데이터로부터 기본적인 의미적 구분(Semantic Distinction)을 획득할 수 있도록 한다. 최적화 초기에 생성된 예측 결과는 부정확할 수 있으므로 비지도 목적함수에 즉시 높은 가중치를 할당하면 잘못된 클래스 할당을 강화하고 전체적인 학습 안정성(Training Stability)을 저하시킬 수 있다.

증강된 뷰의 개수, 첨예화 온도(Sharpening Temperature), 베타 분포 매개변수(Beta Distribution Parameter), 비지도 손실 가중치, 데이터 증강 정책(Augmentation Policy)을 포함한 여러 하이퍼파라미터(Hyperparameter)가 믹스매치의 성능에 영향을 미친다. 뷰의 개수를 증가시키면 목표값 안정성(Target Stability)을 향상시킬 수 있지만 추가적인 연산이 필요하다. 낮은 온도는 더욱 집중된 목표 분포를 생성하며, 보간 매개변수(Interpolation Parameter)는 샘플 혼합(Sample Mixing)의 정도를 결정한다. 이러한 설정은 데이터셋의 특성과 사용 가능한 지도 정보에 따라 선택해야 한다.

믹스매치는 레이블 샘플이 부족하지만 비레이블 이미지가 풍부한 이미지 분류(Image Classification) 환경에서 특히 효과적이다. 기본 원리는 음성 인식(Speech Recognition), 시계열 분류(Time-Series Classification), 산업 검사(Industrial Inspection)를 포함한 다른 분야에도 적용할 수 있다. 그러나 원시 관측 데이터 사이의 직접적인 보간이 모든 데이터 양식(Data Modality)에 동일하게 적합한 것은 아니므로, 성공적인 적응을 위해서는 적절한 의미 보존 변환(Semantic-Preserving Transformation)과 의미 있는 보간 전략(Interpolation Strategy)이 필요하다.

다양한 장점에도 불구하고 믹스매치는 여러 증강된 뷰에 대한 예측과 추가적인 보간 연산으로 인해 계산 오버헤드(Computational Overhead)를 발생시킨다. 또한 비레이블 데이터에 익숙하지 않은 범주, 심각한 클래스 불균형(Class Imbalance), 상당한 분포 변화(Distribution Shift)가 포함되면 추정 목표값의 신뢰성이 저하될 수 있다. 신뢰도 임계값 기반 접근 방식(Confidence-Thresholding Approach)과 달리 기존 믹스매치 알고리즘은 고정된 신뢰도 임계값(Confidence Threshold)을 사용하여 불확실한 목표값을 명시적으로 제외하지 않으므로 목표값의 품질과 목적함수 균형 조정(Objective Balancing)이 특히 중요하다.

믹스매치를 평가하려면 동일한 주석 작업 예산(Annotation Budget) 조건에서 지도 학습 기준 모델(Supervised Baseline) 및 대안적인 준지도 학습 알고리즘과 통제된 비교 실험을 수행해야 한다. 분류 정확도(Classification Accuracy), 보정(Calibration), 강건성(Robustness), 계산 효율성(Computational Efficiency), 하이퍼파라미터 민감도(Hyperparameter Sensitivity)는 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 궁극적으로 믹스매치는 일관성 정규화, 엔트로피 감소, 연성 목표값 추정(Soft Target Estimation), 보간이 하나의 통합된 프레임워크 내에서 상호 협력하여 더욱 효과적이고 데이터 효율적인 준지도 학습(Data-Efficient Semi-Supervised Learning)을 달성할 수 있음을 보여준다.

## 04.05 FixMatch

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

픽스매치(FixMatch)는 일관성 정규화(Consistency Regularization)와 신뢰도 기반 의사 레이블링(Confidence-Based Pseudo-Labeling)을 비교적 단순한 학습 프레임워크(Training Framework) 내에서 결합하는 준지도 학습(Semi-Supervised Learning) 알고리즘이다. 2020년에 소개된 이 알고리즘은 제한된 레이블 데이터(Labeled Data)와 풍부한 비레이블 관측 데이터(Unlabeled Observation)를 활용하여 높은 분류 성능(Classification Performance)을 달성하도록 설계되었다. 핵심 원리는 약하게 증강된 입력(Weakly Augmented Input)에서 생성된 높은 신뢰도의 예측을 동일한 관측 데이터의 강하게 증강된 버전에 대한 지도 목표값(Supervisory Target)으로 사용하는 것이다.

픽스매치의 개발 동기(Motivation)는 여러 정규화 메커니즘(Regularization Mechanism)을 결합하는 기존 준지도 학습 알고리즘의 복잡성에서 비롯된다. 예측 평균화(Prediction Averaging), 첨예화(Sharpening), 샘플 보간(Sample Interpolation)을 통합하는 믹스매치(MixMatch)와 달리, 픽스매치는 주로 증강 일관성(Augmentation Consistency)과 선택적 의사 레이블 생성(Selective Pseudo-Label Generation)에 의존한다. 이러한 단순화된 접근 방식은 비레이블 데이터에서 의미 있는 지도 정보를 추출하는 능력을 유지하면서 알고리즘 복잡성(Algorithmic Complexity)을 감소시킨다.

픽스매치의 학습 절차(Training Procedure)는 레이블 데이터셋(Labeled Dataset)과 비레이블 데이터셋(Unlabeled Dataset)에서 미니배치(Mini-Batch)를 샘플링하는 것으로 시작한다. 레이블 관측 데이터는 검증된 의미적 목표값(Verified Semantic Target)을 제공하고 기본적인 분류 목적함수(Classification Objective)를 설정한다. 비레이블 관측 데이터는 서로 다른 두 가지 증강 경로(Augmentation Pathway)를 통해 처리되어 약하게 변환된 입력과 강하게 변환된 입력을 생성한다. 이러한 경로를 통해 모델은 추가적인 수동 주석(Manual Annotation) 없이 지도 목표값을 구성하고 예측 불변성(Prediction Invariance)을 학습할 수 있다.

약한 증강(Weak Augmentation)은 입력 관측 데이터의 핵심적인 의미적 특성(Semantic Characteristic)을 보존하는 비교적 약한 변환을 의미한다. 이미지 분류(Image Classification)에서 일반적으로 사용되는 연산에는 수평 반전(Horizontal Flipping), 무작위 자르기(Random Cropping), 평행 이동(Translation) 등이 포함된다. 모델은 약하게 증강된 관측 데이터를 처리하여 예측 확률분포(Predicted Probability Distribution)를 생성한다. 이러한 확률분포는 비레이블 관측 데이터가 비지도 학습 목적함수(Unsupervised Training Objective)에 기여할 수 있는지를 결정하는 데 사용되는 초기 정보를 제공한다.

의사 레이블 생성(Pseudo-Label Generation)은 가장 높은 예측 확률을 가진 클래스를 선택하여 예측 확률분포를 이산적 클래스 할당(Discrete Class Assignment)으로 변환한다. 선택된 클래스는 원-핫 인코딩 목표값(One-Hot Encoded Target)으로 표현되며, 기존 분류 레이블(Classification Label)과 유사한 역할을 수행한다. 그러나 검증된 인간의 주석(Human Annotation)과 달리 이러한 의사 레이블(Pseudo-Label)은 모델 자체에서 생성되므로 현재 모델이 보유한 지식의 한계를 반영하는 오류가 포함될 수 있다.

신뢰도 임계값 처리(Confidence Thresholding)는 생성된 의사 레이블이 비지도 학습 과정(Unsupervised Learning Process)에 참여해야 하는지를 결정한다. 픽스매치는 최대 예측 클래스 확률(Maximum Predicted Class Probability)을 사전에 정의된 임계값(Predefined Threshold)과 비교하며, 기존 구현(Original Implementation)에서는 일반적으로 0.95로 설정된다. 이러한 임계값 이상에 해당하는 예측은 수용되며, 신뢰도가 낮은 예측은 현재 학습 반복(Training Iteration)의 비지도 손실 계산(Unsupervised Loss Calculation)에서 제외된다.

강한 증강(Strong Augmentation)은 근본적인 의미적 범주(Semantic Category)를 보존하면서 약한 증강보다 더욱 큰 변화를 유발하는 변환을 적용한다. 랜드어그먼트(RandAugment), 제어 이론 기반 증강(CTAugment), 컷아웃(Cutout)과 같은 기법은 이미지 외형(Image Appearance)에 상당한 변화를 생성할 수 있다. 모델은 이러한 강하게 증강된 관측 데이터를 처리하고, 대응하는 약하게 증강된 관측 데이터에서 생성되어 수용된 의사 레이블을 재현하도록 학습한다. 이를 통해 의미 있는 일관성 제약 조건(Consistency Constraint)이 형성된다.

픽스매치의 일관성 메커니즘(Consistency Mechanism)은 두 연성 확률분포(Soft Probability Distribution) 사이의 불일치를 직접 최소화하는 접근 방식과 차이가 있다. 대신 약하게 증강된 입력의 예측 결과는 경성 의사 레이블(Hard Pseudo-Label)을 제공하며, 교차 엔트로피 손실(Cross-Entropy Loss)을 통해 강하게 증강된 입력을 지도한다. 기울기(Gradient)는 의사 레이블 생성 경로를 통해 역전파(Backpropagation)되지 않으므로 추정된 목표값(Estimated Target)은 해당 최적화 단계(Optimization Step)에서 고정된 지도 신호(Fixed Supervisory Signal)로 기능한다.

픽스매치의 전체 최적화 목적함수(Overall Optimization Objective)는 지도 교차 엔트로피 손실(Supervised Cross-Entropy Loss)과 비지도 교차 엔트로피 손실(Unsupervised Cross-Entropy Loss)을 결합한다. 지도 학습 구성 요소는 예측값과 검증된 레이블 사이의 불일치를 측정하는 반면, 비지도 학습 구성 요소는 강하게 증강된 입력의 예측값과 수용된 의사 레이블(Accepted Pseudo-Label) 사이의 불일치를 측정한다. 가중치 계수(Weighting Coefficient)는 전체 학습 손실(Total Training Loss)에 대한 비지도 목적함수의 상대적인 기여도를 제어한다.

비레이블 샘플과 레이블 샘플 사이의 비율은 픽스매치의 또 다른 중요한 하이퍼파라미터(Hyperparameter)이다. 각 학습 반복에서는 일반적으로 사용 가능한 데이터를 효율적으로 활용하기 위해 레이블 관측 데이터보다 더 많은 비레이블 관측 데이터를 처리한다. 비지도 손실(Unsupervised Loss)은 거부된 예측(Rejected Prediction)을 포함한 전체 비레이블 샘플의 개수로 정규화(Normalization)된다. 따라서 모델이 충분히 높은 신뢰도의 의사 레이블을 더 많이 생성함에 따라 비지도 손실의 실질적인 기여도도 자연스럽게 증가한다.

픽스매치는 신뢰도 임계값 처리 메커니즘을 통해 암묵적 학습 교육과정(Implicit Learning Curriculum)을 형성한다. 학습 초기에는 모델이 아직 신뢰할 수 있는 표현(Reliable Representation)을 개발하지 못했기 때문에 수용 기준(Acceptance Criterion)을 충족하는 비레이블 관측 데이터의 수가 상대적으로 적을 수 있다. 지도 학습(Supervised Learning)을 통해 예측 품질(Prediction Quality)이 향상됨에 따라 더 많은 관측 데이터가 의사 레이블링의 대상이 된다. 이러한 점진적 확장(Progressive Expansion)을 통해 모델은 더욱 다양해지는 지도 정보를 활용할 수 있다.

신뢰도 임계값(Confidence Threshold)은 의사 레이블 품질(Pseudo-Label Quality)과 데이터 활용도(Data Utilization) 사이의 균형에 상당한 영향을 미친다. 지나치게 높은 임계값은 유용한 관측 데이터를 제외하고 비레이블 데이터의 기여도를 제한할 수 있는 반면, 지나치게 낮은 임계값은 다수의 잘못된 지도 목표값을 도입할 수 있다. 의사 레이블 수용률(Pseudo-Label Acceptance Rate), 클래스 분포(Class Distribution), 검증 성능(Validation Performance)을 모니터링하면 선택된 임계값이 적절한 균형을 제공하는지를 판단하는 데 도움이 된다.

높은 효과성에도 불구하고 픽스매치는 확증 편향(Confirmation Bias), 클래스 불균형(Class Imbalance), 분포 변화(Distribution Shift)에 여전히 취약하다. 높은 신뢰도를 가진 잘못된 예측은 반복적인 최적화(Repeated Optimization)를 통해 강화될 수 있으며, 소수 클래스(Minority Class)는 다수 클래스(Majority Class)보다 수용되는 의사 레이블을 적게 생성할 수 있다. 분포 정렬(Distribution Alignment), 적응형 신뢰도 임계값(Adaptive Confidence Threshold), 클래스 인식 샘플링(Class-Aware Sampling), 향상된 보정(Improved Calibration)은 확장된 구현(Extended Implementation)에서 이러한 한계를 완화하는 데 도움을 줄 수 있다.

픽스매치는 이미지 분류(Image Classification), 산업 결함 탐지(Industrial Defect Detection), 의료 영상 분석(Medical Image Analysis), 원격 탐사(Remote Sensing), 로봇 인식(Robotic Perception) 분야에서 실용적으로 활용될 수 있다. 이러한 환경에서는 풍부한 비레이블 관측 데이터를 확보할 수 있지만 주석 작업 자원(Annotation Resource)은 제한적인 경우가 많다. 성공적인 적용(Deployment)을 위해서는 작업 관련 정보(Task-Relevant Information)를 보존하는 분야별 데이터 증강 정책(Domain-Specific Augmentation Policy)이 필요하며, 특히 미세한 시각적 특성(Subtle Visual Characteristic)이 올바른 의미적 범주를 결정하는 경우에는 더욱 중요하다.

픽스매치를 평가하려면 동일한 주석 작업 예산(Annotation Budget) 조건에서 지도 학습 기준 모델(Supervised Baseline) 및 대안적인 준지도 학습 알고리즘과 통제된 비교 실험(Controlled Comparison)을 수행해야 한다. 분류 정확도(Classification Accuracy), 의사 레이블 정밀도(Pseudo-Label Precision), 수용률(Acceptance Rate), 보정(Calibration), 계산 효율성(Computational Efficiency)은 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 궁극적으로 픽스매치는 신뢰도 기반 지도 학습(Confidence-Based Supervision)과 증강 일관성이 어떻게 제한된 레이블 데이터로부터 효과적인 학습을 지원할 수 있는지를 보여준다.

## 04.06 SemiSupervised in Real Data

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

실제 데이터 환경(Real-World Data Environment)에서의 준지도 학습(Semi-Supervised Learning)은 제한된 레이블 관측 데이터(Labeled Observation)와 대규모 비레이블 샘플(Unlabeled Sample)을 결합하여 신뢰할 수 있는 예측 모델(Predictive Model)을 개발하는 과정이다. 통제된 벤치마크 데이터셋(Benchmark Dataset)과 달리 실제 운영 데이터셋(Operational Dataset)은 잡음(Noise), 누락 정보(Missing Information), 일관되지 않은 주석(Inconsistent Annotation), 이질적인 분포(Heterogeneous Distribution)를 포함하는 경우가 많다. 따라서 성공적인 구현을 위해서는 학습 알고리즘(Learning Algorithm)과 데이터 관리 전략(Data Management Strategy)을 모두 신중하게 고려해야 한다.

레이블 데이터(Labeled Data)와 비레이블 데이터(Unlabeled Data)의 가용성(Availability)은 응용 분야(Application Domain)에 따라 상당한 차이가 있다. 산업 시설(Industrial Facility)은 센서 측정값(Sensor Measurement), 검사 이미지(Inspection Image), 운영 기록(Operational Record)을 지속적으로 수집할 수 있지만, 검증된 주석(Verified Annotation)을 획득하려면 전문적인 인간의 지식과 경험이 필요한 경우가 많다. 준지도 학습은 비용과 시간이 많이 소요되는 수동 주석 작업(Manual Annotation Process)에 대한 의존도를 감소시키면서 이러한 방대한 데이터 자원(Data Resource)을 활용하기 위한 실용적인 메커니즘을 제공한다.

실제 레이블 데이터셋(Real-World Labeled Dataset)은 주석 오류(Annotation Error), 일관되지 않은 분류 기준(Classification Criterion), 운영 조건(Operational Condition)에 대한 불완전한 표현을 포함하는 경우가 많다. 이러한 한계는 비레이블 관측 데이터에 대해 생성되는 의사 레이블(Pseudo-Label)의 품질에 부정적인 영향을 미칠 수 있다. 신뢰할 수 있는 초기 지도 정보(Initial Supervision)를 구축하기 위해서는 일관된 주석 지침(Annotation Guideline)을 수립하고, 전문가 검토(Expert Review)를 수행하며, 대표성 있는 레이블 부분집합(Representative Labeled Subset)을 유지하는 것이 필수적이다.

비레이블 데이터는 단순히 그 양이 풍부하다는 이유만으로 신뢰할 수 있는 학습 자원(Learning Resource)으로 간주해서는 안 된다. 실제 운영 데이터셋에는 손상된 측정값(Corrupted Measurement), 중복 관측 데이터(Duplicated Observation), 관련성이 없는 샘플(Irrelevant Sample), 이전에 알려지지 않은 범주(Unknown Category)가 포함될 수 있다. 데이터 정제(Data Cleaning), 중복 제거(Deduplication), 품질 평가(Quality Assessment), 분포 외 탐지(Out-of-Distribution Detection)는 잘못된 지도 신호(Supervisory Signal)를 유발하거나 모델 일반화(Model Generalization)에 부정적인 영향을 미칠 수 있는 관측 데이터를 식별하는 데 도움을 준다.

분포 불일치(Distribution Mismatch)는 실제 운영 환경에 준지도 학습을 적용할 때 발생하는 주요 문제 중 하나이다. 레이블 관측 데이터는 통제된 실험(Controlled Experiment)에서 획득될 수 있는 반면, 비레이블 관측 데이터는 지속적으로 변화하는 환경 및 운영 조건에서 수집된다. 조명(Illumination), 장비 구성(Equipment Configuration), 센서 특성(Sensor Characteristic), 사용자 행동(User Behavior)의 차이는 기존 준지도 학습 알고리즘의 근본적인 가정(Underlying Assumption)을 위반할 수 있다.

클래스 불균형(Class Imbalance)은 실제 데이터셋에서 일반적으로 나타나는 또 다른 특성이다. 정상 운영 조건(Normal Operating Condition)은 산업 관측 데이터의 대부분을 차지하는 반면, 장비 고장(Equipment Failure), 제조 결함(Manufacturing Defect), 비정상 이벤트(Abnormal Event)는 상대적으로 드물게 발생한다. 신뢰도 기반 의사 레이블링(Confidence-Based Pseudo-Labeling)은 다수 클래스(Majority Class)의 예측을 강화하고 중요한 소수 범주(Minority Category)를 간과할 수 있다. 클래스 인식 샘플링(Class-Aware Sampling), 적응형 임계값(Adaptive Threshold), 분포 인식 최적화(Distribution-Aware Optimization)는 이러한 한계를 해결하는 데 도움을 줄 수 있다.

데이터 증강 정책(Data Augmentation Policy)은 대상 응용 분야(Target Application)의 물리적 특성(Physical Characteristic)과 의미적 특성(Semantic Characteristic)을 반영해야 한다. 일반적인 이미지 분류(Image Classification)에서 일반화 성능을 향상시키는 변환이 산업 검사(Industrial Inspection) 또는 의료 영상(Medical Imaging)에서는 핵심 정보를 제거할 수 있다. 마찬가지로 부적절한 시간적 변환(Temporal Transformation)은 센서 측정값에 포함된 의미 있는 관계를 왜곡할 수 있다. 분야별 데이터 증강(Domain-Specific Augmentation)은 현실적인 운영 변동성(Operational Variability)을 도입하면서 작업 관련 정보(Task-Relevant Information)를 보존해야 한다.

준지도 학습 알고리즘의 선택은 데이터 특성(Data Characteristic), 주석 가용성(Annotation Availability), 계산 자원(Computational Resource), 운영 요구사항(Operational Requirement)에 따라 달라진다. 일관성 정규화(Consistency Regularization)는 의미 있는 변환을 정의할 수 있는 경우에 유용하며, 엔트로피 최소화(Entropy Minimization)는 신뢰할 수 있는 초기 클래스 구분(Initial Class Distinction)을 필요로 한다. 믹스매치(MixMatch)는 여러 상호 보완적인 메커니즘을 결합하는 반면, 픽스매치(FixMatch)는 신뢰도 기반으로 필터링된 의사 레이블(Confidence-Filtered Pseudo-Label)과 증강 일관성(Augmentation Consistency)을 기반으로 더욱 단순한 프레임워크를 제공한다.

의사 레이블 품질(Pseudo-Label Quality)은 전체 학습 과정에서 지속적으로 모니터링해야 한다. 높은 예측 신뢰도(Prediction Confidence)가 반드시 의미적 정확성(Semantic Correctness)을 나타내는 것은 아니며, 특히 모델이 익숙하지 않은 운영 조건에 직면하는 경우에는 더욱 그렇다. 신뢰도 보정(Confidence Calibration), 독립적 검증(Independent Validation), 교사-학생 모델 간 일치성(Teacher-Student Agreement), 주기적인 전문가 검증(Periodic Expert Verification)은 신뢰할 수 없는 목표값을 식별하고 확증 편향(Confirmation Bias)으로 인해 발생하는 체계적인 오류(Systematic Error)의 누적을 감소시키는 데 도움을 줄 수 있다.

인간 참여형 학습(Human-in-the-Loop Learning)은 실제 환경에서 준지도 학습을 효과적으로 확장하는 방법을 제공한다. 모든 관측 데이터에 수동으로 주석을 지정하는 대신, 인간 전문가는 불확실한 예측(Uncertain Prediction), 희소 범주(Rare Category), 익숙하지 않은 조건을 나타내는 샘플을 우선적으로 처리할 수 있다. 능동 학습(Active Learning)과 준지도 학습을 결합하면 지도 정보(Supervised Information)의 포괄성(Coverage)과 신뢰성(Reliability)을 향상시키면서 주석 작업 자원(Annotation Resource)을 더욱 효율적으로 할당할 수 있다.

실제 환경의 준지도 학습 파이프라인(Semi-Supervised Learning Pipeline)은 지속적인 데이터 수집(Continuous Data Collection)과 변화하는 운영 조건을 고려해야 한다. 과거 관측 데이터(Historical Observation)를 기반으로 학습된 모델은 장비 노후화(Equipment Aging), 생산 공정 변화(Production Process Change), 환경 특성의 변화에 따라 점진적으로 성능이 저하될 수 있다. 데이터 드리프트 모니터링(Data Drift Monitoring), 주기적 재학습(Periodic Retraining), 데이터셋 버전 관리(Dataset Versioning), 통제된 모델 업데이트(Controlled Model Update)는 장기적인 예측 신뢰성(Predictive Reliability)과 운영 적응성(Operational Adaptability)을 지원한다.

계산 효율성(Computational Efficiency)은 준지도 학습이 산업 환경 및 엣지 컴퓨팅 환경(Edge Computing Environment)에 통합될 때 특히 중요하다. 여러 증강 관측 데이터를 처리하고, 교사 모델(Teacher Model)을 유지하며, 대규모 비레이블 데이터셋을 평가하는 과정은 학습 비용(Training Cost)을 증가시킬 수 있다. 중앙집중형 학습(Centralized Training), 효율적인 데이터 샘플링(Efficient Data Sampling), 경량 아키텍처(Lightweight Architecture), 최적화된 추론 파이프라인(Optimized Inference Pipeline)은 학습 효과성(Learning Effectiveness)과 사용 가능한 계산 자원 사이의 균형을 유지하는 데 도움을 줄 수 있다.

데이터 분할(Data Partitioning)과 평가 절차(Evaluation Procedure)는 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset) 사이의 정보 누출(Information Leakage)을 방지해야 한다. 연속적인 센서 측정값, 반복적으로 획득된 검사 이미지, 동일한 장비에서 수집된 관측 데이터가 여러 데이터 분할 영역에 포함되면 무작위 분할(Random Splitting)은 오해를 유발하는 평가 결과를 생성할 수 있다. 시간 기반 분할(Time-Based Partitioning), 장비 기반 분할(Equipment-Based Partitioning), 현장 기반 분할(Site-Based Partitioning) 전략은 독립적인 운영 조건에서 일반화 성능을 더욱 현실적으로 평가할 수 있도록 한다.

성능 평가(Performance Evaluation)는 기존의 분류 정확도(Classification Accuracy)를 넘어 소수 클래스 재현율(Minority-Class Recall), 위양성률(False-Positive Rate), 신뢰도 보정, 강건성(Robustness), 주석 효율성(Annotation Efficiency)을 포함하도록 확장되어야 한다. 지도 학습 기준 모델(Supervised Baseline)과의 비교는 동일한 주석 작업 예산(Annotation Budget)과 독립적인 테스트 데이터셋을 사용해야 한다. 안전 필수 응용 분야(Safety-Critical Application)에서는 잘못된 예측으로 인해 발생하는 운영상 결과도 모델 수용 기준(Model Acceptance Criterion)과 배포 의사결정(Deployment Decision)에 반영되어야 한다.

궁극적으로 실제 환경에서 성공적인 준지도 학습을 구현하려면 신뢰할 수 있는 데이터 획득(Reliable Data Acquisition), 대표성 있는 지도 정보(Representative Supervision), 적절한 학습 목적함수(Learning Objective), 지속적인 검증(Continuous Validation), 운영 모니터링(Operational Monitoring)을 결합하는 통합적 접근 방식(Integrated Approach)이 필요하다. 비레이블 데이터는 모델 성능(Model Performance)을 향상시키기 위한 상당한 기회를 제공하지만, 그 가치는 데이터 품질(Data Quality), 분포 호환성(Distribution Compatibility), 생성된 지도 신호의 신뢰성에 따라 달라진다.

## 04.07 Applications [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

준지도 학습(Semi-Supervised Learning)은 원시 관측 데이터(Raw Observation)를 획득하는 비용은 비교적 낮지만 신뢰할 수 있는 주석(Annotation)을 확보하기 위해 상당한 인간의 노력이 필요한 다양한 인공지능(Artificial Intelligence) 분야에 폭넓게 적용된다. 제한된 레이블 데이터셋(Labeled Dataset)과 풍부한 비레이블 관측 데이터(Unlabeled Observation)를 결합함으로써 준지도 학습 알고리즘은 주석 비용(Annotation Cost)을 감소시키면서 예측 성능(Predictive Performance)과 데이터 효율성(Data Efficiency)을 향상시키고, 확장 가능한 학습 시스템(Scalable Learning System)의 개발을 지원할 수 있다.

이미지 분류(Image Classification)는 준지도 학습이 가장 확립된 응용 분야 중 하나이다. 카메라(Camera), 디지털 아카이브(Digital Archive), 온라인 플랫폼(Online Platform)을 통해 대규모 비레이블 이미지(Unlabeled Image)를 획득할 수 있지만, 정확한 의미적 범주(Semantic Category)를 할당하려면 추가적인 자원이 필요하다. 믹스매치(MixMatch)와 픽스매치(FixMatch) 같은 알고리즘은 데이터 증강(Data Augmentation), 일관성 정규화(Consistency Regularization), 추정된 지도 목표값(Estimated Supervisory Target)을 통해 이러한 관측 데이터를 활용하여 시각 인식 성능(Visual Recognition Performance)을 향상시킨다.

객체 탐지(Object Detection)와 의미론적 분할(Semantic Segmentation)은 준지도 학습을 공간적으로 구조화된 예측 작업(Spatially Structured Prediction Task)으로 확장한다. 경계 상자(Bounding Box), 인스턴스 마스크(Instance Mask), 픽셀 수준 주석(Pixel-Level Annotation)을 생성하는 작업은 이미지 수준 레이블(Image-Level Label)을 할당하는 것보다 상당히 높은 비용이 필요하다. 교사-학생 아키텍처(Teacher-Student Architecture)는 비레이블 이미지에 대한 추정 공간 주석(Estimated Spatial Annotation)을 생성할 수 있으며, 신뢰도 필터링(Confidence Filtering)과 기하학적 일관성 제약 조건(Geometric Consistency Constraint)은 이러한 지도 신호(Supervisory Signal)의 신뢰성을 향상시키는 데 도움을 준다.

의료 영상 분석(Medical Image Analysis)은 정확한 주석을 생성하기 위해 전문적인 임상 지식(Clinical Expertise)이 필요한 경우가 많으므로 준지도 학습의 이점을 활용할 수 있다. 대규모 방사선 영상(Radiographic Image), 컴퓨터 단층촬영(Computed Tomography), 자기공명영상(Magnetic Resonance Imaging) 데이터는 일부에만 주석이 지정된 상태로 유지될 수 있다. 준지도 학습 모델은 이러한 데이터 자원을 질병 분류(Disease Classification), 해부학적 분할(Anatomical Segmentation), 이상 탐지(Abnormality Detection)에 활용할 수 있다. 다만 임상적 검증(Clinical Validation)과 불확실성 평가(Uncertainty Assessment)가 실제 배포 과정의 필수적인 구성 요소로 유지되어야 한다.

산업 검사(Industrial Inspection)는 준지도 학습의 또 다른 중요한 응용 분야이며, 특히 제조 결함(Manufacturing Defect)이 드물게 발생하는 환경에서 유용하다. 생산 시설(Production Facility)은 검사 이미지(Inspection Image)와 장비 측정값(Equipment Measurement)을 지속적으로 생성하지만, 검증된 결함 샘플(Verified Defect Sample)은 제한적일 수 있다. 준지도 학습은 비레이블 생산 데이터(Unlabeled Production Data)를 활용하여 결함 분류(Defect Classification)와 품질 평가(Quality Assessment)를 향상시킬 수 있지만, 익숙하지 않은 결함 범주(Defect Category)와 클래스 불균형(Class Imbalance)에 대해서는 추가적인 안전장치가 필요하다.

자연어 처리(Natural Language Processing)는 문서 분류(Document Classification), 감성 분석(Sentiment Analysis), 개체명 인식(Named Entity Recognition), 정보 추출(Information Extraction)에 준지도 학습을 적용한다. 작업별 주석(Task-Specific Annotation)이 없는 상태에서도 방대한 텍스트 데이터(Text Data)를 획득할 수 있다. 모델은 비레이블 문서(Unlabeled Document)에 대한 의사 레이블(Pseudo-Label)을 생성하고 의미 보존 변환(Meaning-Preserving Transformation)에 걸쳐 일관된 예측을 학습할 수 있다. 그러나 언어적 모호성(Linguistic Ambiguity)과 의미적 변화(Semantic Change)는 신중하게 고려해야 한다.

음성 인식(Speech Recognition)과 오디오 분류(Audio Classification)는 대량의 미전사 녹음 데이터(Untranscribed Recording)를 활용할 수 있다는 점에서 준지도 학습의 이점을 얻는다. 준지도 학습 시스템은 추정 전사문(Estimated Transcription) 또는 음향 레이블(Acoustic Label)을 생성하고, 이를 추가적인 학습 목표값(Training Target)으로 활용할 수 있다. 배경 잡음(Background Noise), 녹음 조건(Recording Condition), 음향 특성(Acoustic Characteristic)의 현실적인 변화에 대해 일관성 정규화를 적용하면 수동으로 전사된 데이터셋(Manually Transcribed Dataset)에 대한 의존도를 감소시키면서 인식 강건성(Recognition Robustness)을 향상시킬 수 있다.

시계열 분석(Time-Series Analysis)은 센서 측정값(Sensor Measurement), 금융 기록(Financial Record), 생리학적 신호(Physiological Signal), 산업 모니터링 데이터(Industrial Monitoring Data)에서 의미 있는 시간적 패턴(Temporal Pattern)을 식별하기 위해 준지도 학습을 활용한다. 과거 관측 데이터에 대한 전문가의 해석이 필요하기 때문에 검증된 이벤트 레이블(Verified Event Label)은 부족한 경우가 많다. 시간적 일관성 제약 조건(Temporal Consistency Constraint)과 신뢰도 기반 목표값 생성(Confidence-Based Target Generation)은 근본적인 시간적 관계(Temporal Relationship)가 적절하게 보존되는 조건에서 분류 및 이상 탐지(Anomaly Detection)를 지원할 수 있다.

로봇 인식(Robotic Perception)과 자율주행(Autonomous Navigation)은 상당한 양의 비레이블 카메라 이미지(Camera Image), 라이다 측정값(LiDAR Measurement), 레이더 관측 데이터(Radar Observation), 운영 센서 기록(Operational Sensor Record)을 생성한다. 준지도 학습은 장애물 인식(Obstacle Recognition), 지형 분류(Terrain Classification), 주행 가능성 추정(Traversability Estimation), 환경 이해(Environmental Understanding)를 지원할 수 있다. 그러나 기상 조건(Weather Condition), 조명(Illumination), 센서 구성(Sensor Configuration), 운영 위치(Operating Location)의 변화는 학습된 예측이 안전 필수 의사결정(Safety-Critical Decision)에 영향을 미치기 전에 신중한 검증을 요구한다.

원격 탐사(Remote Sensing)와 지리공간 분석(Geospatial Analysis)은 상대적으로 제한된 정답 주석(Ground-Truth Annotation)과 함께 방대한 위성 영상(Satellite Imagery) 및 항공 관측 데이터(Aerial Observation)를 제공한다. 준지도 학습은 토지 피복 분류(Land-Cover Classification), 식생 모니터링(Vegetation Monitoring), 기반 시설 식별(Infrastructure Identification), 환경 변화 탐지(Environmental Change Detection)를 향상시킬 수 있다. 공간적 상관관계(Spatial Correlation)와 다중분광 정보(Multispectral Information)는 유용한 학습 제약 조건(Learning Constraint)을 제공하는 반면, 지리적 분포 변화(Geographical Distribution Shift)와 계절적 변동(Seasonal Variation)은 적절한 적응 전략(Adaptation Strategy)을 필요로 한다.

사이버 보안(Cybersecurity)과 네트워크 모니터링(Network Monitoring)은 대량의 네트워크 트래픽(Network Traffic)과 시스템 로그(System Log)가 지속적으로 수집되는 반면 검증된 보안 사고(Security Incident)는 상대적으로 드물기 때문에 준지도 학습의 이점을 활용할 수 있다. 모델은 비레이블 운영 기록(Unlabeled Operational Record)을 활용하여 이벤트 분류(Event Classification)와 이상 탐지를 향상시킬 수 있다. 그럼에도 불구하고 익숙하지 않은 공격 패턴(Attack Pattern), 변화하는 네트워크 동작(Network Behavior), 신뢰할 수 없는 의사 레이블에 대해서는 지속적인 평가(Continuous Evaluation)와 전문가 감독(Expert Oversight)이 필요하다.

예측 유지보수(Predictive Maintenance)는 장비 상태 모니터링(Equipment Condition Monitoring)과 고장 예측(Failure Prediction)에 준지도 학습을 적용한다. 산업 기계(Industrial Machine)는 전체 운영 수명(Operational Lifetime)에 걸쳐 방대한 진동(Vibration), 온도(Temperature), 음향(Acoustic), 전기적 측정값(Electrical Measurement)을 생성한다. 확인된 고장 이벤트(Confirmed Failure Event)는 상대적으로 드물기 때문에 준지도 학습 모델은 비레이블 측정값(Unlabeled Measurement)을 활용하여 상태 분류(Condition Classification)를 향상시킬 수 있다. 다만 새로운 고장 유형(Novel Failure Mode)은 독립적으로 평가해야 한다.

추천 시스템(Recommendation System)과 사용자 행동 분석(User Behavior Analysis) 역시 명시적 피드백(Explicit Feedback)이 제한적인 경우 준지도 학습을 활용할 수 있다. 사용자 상호작용(User Interaction), 탐색 기록(Browsing History), 행동 시퀀스(Behavioral Sequence)는 검증된 선호도 레이블(Verified Preference Label)이 없는 방대한 관측 데이터를 제공한다. 준지도 학습 기법은 선택 편향(Selection Bias), 개인정보 보호 요구사항(Privacy Requirement), 변화하는 사용자 선호도(User Preference)를 고려하면서 신뢰할 수 있는 피드백과 추정 목표값(Estimated Target)을 결합하여 개인화(Personalization)와 행동 분류(Behavioral Classification)를 향상시킬 수 있다.

실용적인 구현(Practical Implementation)은 일반적으로 대표성 있는 레이블 및 비레이블 데이터셋을 구성하고, 지도 학습 기준 모델(Supervised Baseline)을 설정하며, 적절한 데이터 증강 정책(Augmentation Policy)을 선택하고, 비지도 학습 목적함수(Unsupervised Learning Objective)를 도입하는 과정을 포함한다. 파이토치(PyTorch)와 텐서플로(TensorFlow) 같은 프레임워크는 이러한 학습 파이프라인(Learning Pipeline)의 개발을 지원한다. 모듈형 구현(Modular Implementation)을 통해 개발자는 통제된 조건(Controlled Condition)에서 일관성 손실(Consistency Loss), 의사 레이블링 전략(Pseudo-Labeling Strategy), 신뢰도 임계값(Confidence Threshold), 계산 요구사항(Computational Requirement)을 비교할 수 있다.

준지도 학습 응용 분야의 효과성(Effectiveness)은 주석 효율성(Annotation Efficiency), 예측 정확도(Predictive Accuracy), 강건성(Robustness), 보정(Calibration), 계산 비용(Computational Cost), 운영 신뢰성(Operational Reliability)을 통해 평가해야 한다. 성능 향상은 독립적인 테스트 데이터셋(Independent Test Dataset)을 사용하고 동일한 주석 작업 예산(Annotation Budget) 조건에서 지도 학습 기준 모델과 비교함으로써 검증되어야 한다. 궁극적으로 성공적인 준지도 학습 응용은 의미적 정확성(Semantic Correctness)이나 시스템 신뢰성(System Reliability)을 저하시키지 않으면서 비레이블 관측 데이터를 신뢰할 수 있는 학습 신호(Trustworthy Learning Signal)로 변환하는 능력에 달려 있다.
