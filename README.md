#  🖥️ 2024년 졸업작품 캡스톤02

### ♻️ 과제명
- 쏙쏙분리 - 분리수거 커뮤니티 및 객체 탐지 기술을 활용한 텀블러 인증 애플리케이션

<br>

## 📌 프로젝트 소개
- 쏙쏙분리는 사용자들이 올바른 분리수거 방법을 쉽게 확인하고
분리수거 관련 정보를 공유할 수 있도록 개발한 Android 애플리케이션입니다. 
- 복잡한 분리수거 방침으로 인해 분리수거 실천에 어려움을 겪는 
사용자들에게 품목별 분리수거 정보를 제공하고 커뮤니티를 통해 
사용자 간 질문과 답변이 가능하도록 개발했습니다.
- 또한 기존 분리수거 애플리케이션과 차별화를 두기 위해 
YOLOv5 기반 객체 탐지 기술을 활용한 텀블러 인증 기능을 추가했습니다.
- 누적 인증 횟수에 따라 배지를 획득하는 보상 시스템을 통해 
사용자의 흥미를 유발하고 지속적인 친환경 활동을 장려하고자 했습니다.

<br>

## 🎯 주요 기능

### 1. 분리수거 정보 제공

- 플라스틱, 페트병, 비닐, 캔, 종이, 유리 등 품목별 분리수거 방법 안내
- 재활용 가능 여부 및 올바른 배출 방법 제공

### 2. 분리수거 커뮤니티

- 분리수거 관련 질문 및 답변
- 사용자 간 정보 공유
- 게시글 작성, 조회 및 삭제

### 3. AI 기반 텀블러 사용 인증

- 갤러리에서 텀블러 인증 이미지 선택
- YOLOv5 기반 객체 탐지 모델을 활용한 텀블러 존재 여부 판별
- 객체 탐지 신뢰도를 기준으로 인증 결과 판단
- 인증 결과에 따른 메시지 출력

### 4. 사용자 관리

- 로그인 및 회원가입
- 사용자 정보 및 커뮤니티 데이터 관리
- 서버와 데이터베이스 연동

<br>

## 🎬 Application Demo

### 1. 로그인 화면
<img width="220" alt="image" src="https://github.com/user-attachments/assets/0d3c0e01-e675-47a5-a0a1-d0f295113000" />
<img width="218" alt="image" src="https://github.com/user-attachments/assets/7f7bba3c-4be4-4586-b28a-a7ff6e74db3c" />

- 쏙쏙분리 애플리케이션의 로그인 화면입니다.
- 사용자는 이메일과 비밀번호를 입력해 로그인할 수 있고 회원가입 버튼을 통해 신규 가입도 가능합니다.
- 로그인 성공 시 토스트 메시지를 통해 로그인되었음을 확인할 수 있습니다.

<br>

### 2. 분리수거 정보 안내 기능
<img width="220" alt="image" src="https://github.com/user-attachments/assets/4f874f1a-758d-47d3-a198-40fc76dafbbe" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/d3e6c205-4859-4d98-ac07-8269b94e493f" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/36e67077-5164-4ced-a87f-ad8de02a07a1" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/7faffc4d-3282-46dc-81b5-683bc5da9dc2" />

<img width="220" alt="image" src="https://github.com/user-attachments/assets/280c1ae1-4eb6-47a1-a0c0-77e519382780" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/4ad3b2fd-5491-496d-a961-5ffde9f4c419" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/dc7da3dd-de08-4d81-b90c-65485f594b73" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/3fe595cd-7e46-4eb5-b300-94444ef819ec" />

- 메인 화면에서 플라스틱, 페트병, 비닐, 캔, 종이, 종이팩, 유리, 음식물, 의류, 일반쓰레기 등 총 10개의 카테고리를 제공합니다.
- 사용자가 원하는 품목의 아이콘을 선택하면 해당 품목의 상세 분리수거 안내 페이지로 이동합니다.
- 품목별 올바른 배출 방법 및 주의사항을 확인할 수 있습니다.
- 재활용 이후 어떤 제품으로 재탄생하는지 이미지와 함께 제공하여 사용자의 이해를 돕습니다.

<br>

### 3. AI 기반 텀블러 사용 인증 기능

<img width="220" alt="image" src="https://github.com/user-attachments/assets/6ef6e9b9-69c2-4fe9-874f-3ac2993b8213" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/5ab1347f-9ed8-4ac6-a281-dac038f95f16" />
<img width="220" alt="image" src="https://github.com/user-attachments/assets/3b0a94f5-3e97-49a4-9e27-ff862a2c2f22" />

- 사용자가 촬영하기 버튼을 눌러 이미지를 선택하면, AI 모델이 이미지 속 텀블러 존재 여부를 판별합니다.
- 텀블러가 감지되면 인증 성공으로 처리되며 누적 인증 횟수와 연동되는 기능을 구현하고자 했습니다.
  
#### 🔧 한계 및 개선 필요 사항
- 현재는 앱 실행 직후에도 인증 완료 토스트 메시지가 먼저 출력되는 문제가 있었습니다.
- 토스트 메시지는 출력되지만 누적 인증 횟수는 증가하지 않아 추후 인증 로직과 상태 처리 부분을 보완할 필요가 있습니다.
이 부분은 프로젝트를 진행하며 확인한 개선 과제로 남아 있습니다.
  
<br>


---

## 👥 Team Members

| 이름 | 담당 분야 | 주요 업무 |
| --- | --- | --- |
| **노혜민 (팀장)** | **AI Development** | 프로젝트 기획 및 일정 관리, 이미지 라벨링, 데이터 전처리 및 증강, 객체 탐지 모델 학습, Android 적용 |
| 강지우 | Frontend | UI/UX 설계, Android 인터페이스 구현, 커뮤니티 및 인증 화면 개발 |
| 윤현호 | Backend | 서버 구축, 데이터베이스 설계, GraphQL API 개발, 데이터 수집 |
| 김유진 | Research | 설문조사, 사용자 요구사항 분석, AI 학습 데이터 수집 |

- 외부 협력: 박민영 (애플리케이션 로고 디자인)
- Android와 데이터베이스 연동: 강지우, 노혜민, 윤현호

<br>

## 🛠 Tech Stack

### AI & Data Processing

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-00FFFF?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow_Lite-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)

### Frontend

![Java](https://img.shields.io/badge/Java-007396?style=flat-square&logo=openjdk&logoColor=white)
![Android Studio](https://img.shields.io/badge/Android_Studio-3DDC84?style=flat-square&logo=androidstudio&logoColor=white)

### Backend & Database

![Node.js](https://img.shields.io/badge/Node.js-339933?style=flat-square&logo=nodedotjs&logoColor=white)
![GraphQL](https://img.shields.io/badge/GraphQL-E10098?style=flat-square&logo=graphql&logoColor=white)
![Apollo GraphQL](https://img.shields.io/badge/Apollo_Server-311C87?style=flat-square&logo=apollographql&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-4581C3?style=flat-square&logo=neo4j&logoColor=white)

### Development Environment

![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)

<br>

## 👩‍💻 My Contributions

### 1. 프로젝트 기획 및 팀 관리

- 프로젝트 주제 선정 및 주요 기능 기획
- 팀원별 역할 분담 및 개발 일정 관리
- 정기적인 회의를 통한 개발 진행 상황 확인
- 프론트엔드, 백엔드, AI 개발 결과물 통합 및 협업

### 2. 이미지 데이터 전처리 및 증강

- 이전 캡스톤디자인에서는 별도의 데이터 증강 과정 없이 이미지 데이터를 학습시켰습니다
- 이번 프로젝트에서는 제한적이고 다양하지 않은 학습 데이터로 인해 발생할 수 있는 과적합(Overfitting)을 고려하여 데이터 증강을 진행했습니다
- 실제 촬영 환경에서는 조명, 날씨, 촬영 각도, 카메라 센서의 잡음 등 다양한 요인에 의해 이미지가 변형될 수 있기 때문에 원본 이미지에 의도적인 변화를 적용했습니다

#### Data Augmentation

- 이미지 라벨링을 통한 객체 탐지 학습 데이터 구성
- 원본 이미지 90°, 180°, 270° 회전
 <img width="700" alt="image" src="https://github.com/user-attachments/assets/836e70d8-fb8d-43f8-9604-c117c26acc1e" />
  
- 가우시안 노이즈(Gaussian Noise) 추가
<img width="700" alt="image" src="https://github.com/user-attachments/assets/22a4507f-2b58-4ef4-b0b0-a1aa5e96789b" />

- 이미지 확대 및 축소
- 이미지 좌우 반전 및 이동
- 증강된 이미지 저장 및 시각화
<img width="645" height="394" alt="image" src="https://github.com/user-attachments/assets/3fd4e11e-a79c-4db2-bd09-d071bf643a1e" />


- 총 970장의 전처리 데이터를 활용한 모델 학습

다양한 이미지 변화를 학습 데이터에 반영해서 일반화 성능을 고려했습니다.

### 3. YOLOv5 객체 탐지 모델 학습

Google Colab 환경에서 사전 학습된 YOLOv5s 모델을 활용해 텀블러 객체 탐지 모델을 학습시켰습니다. <br>
🔽 실제 코드 

```bash
!python train.py --img 416 --batch 16 --epochs 100 --data /content/gdrive/MyDrive/yolov5/data/dataset.yaml --weights yolov5s.pt --cache
```

#### Training Parameters

| Parameter | Value |
| --- | --- |
| Model | YOLOv5s |
| Image Size | 416 × 416 |
| Batch Size | 16 |
| Epochs | 100 |
| Preprocessed Dataset | 970 Images |
| Pretrained Weights | yolov5s.pt |
| Framework | PyTorch |
| Environment | Google Colab |

#### Training Command

    python train.py \
      --img 416 \
      --batch 16 \
      --epochs 100 \
      --data dataset.yaml \
      --weights yolov5s.pt \
      --cache

### 4. 모델 테스트

학습된 모델의 객체 탐지 결과를 확인하기 위해 다양한 이미지로 테스트를 진행했습니다.

- 학습 데이터에 포함된 이미지
<img width="600" alt="image" src="https://github.com/user-attachments/assets/408cb373-f0c8-49ee-b40f-c1eb7dd4e024" />

- 학습 데이터에 포함되지 않은 이미지
<img width="600" alt="image" src="https://github.com/user-attachments/assets/5370a3c4-f053-4fea-b6f4-89abbe56b995" />

- 여러 개의 텀블러가 포함된 이미지
- 다양한 배경과 촬영 각도를 가진 이미지
<img width="600" alt="image" src="https://github.com/user-attachments/assets/e2ea82a5-88a5-44e1-9c64-68a3032b3dac" />

- 실제 환경에서 직접 촬영한 이미지
<img width="600" alt="image" src="https://github.com/user-attachments/assets/a99968bc-d46b-4923-975e-03c12c056841" />


학습에 사용하지 않은 이미지에서도 텀블러를 탐지할 수 있는지 확인하며 모델의 일반화 가능성을 검토했습니다.


### 5. TensorFlow Lite 모델 변환

학습된 PyTorch 모델을 Android 환경에서 실행할 수 있도록 TensorFlow Lite 형식으로 변환했습니다.

    python export.py \
      --weights best.pt \
      --include tflite \
      --img 416


### 6. Android 기반 AI 추론 기능 구현

Java와 TensorFlow Lite를 활용해 Android 환경에서 학습된 AI 모델을 실행하고 텀블러의 존재 여부를 판단하도록 구현했습니다.

- TensorFlow Lite Interpreter를 활용한 모델 로드
- 입력 이미지 416 × 416 크기 조정
- RGB 픽셀 값 정규화
- ByteBuffer를 활용한 입력 데이터 구성
- 모델 추론 결과 분석
- 객체 존재 확률 및 클래스 신뢰도 계산
- 신뢰도 임계값을 활용한 텀블러 감지 여부 판단
- 탐지 결과에 따른 Toast 메시지 출력

#### Confidence Calculation

    Confidence = Objectness × Class Probability

계산된 신뢰도가 0.5를 초과하는 경우 
텀블러가 감지된 것으로 판단하도록 구현했습니다.

<br>

## 🔄 AI Development Pipeline

```mermaid
flowchart TD
A[텀블러 이미지 데이터 수집] --> B[이미지 전처리 및 데이터 증강]
    B --> C[이미지 라벨링]
    C --> D[YOLOv5s 모델 학습]
    D --> E[객체 탐지 테스트]
    E --> F[TensorFlow Lite 모델 변환]
    F --> G[Android 환경 적용]
    G --> H[이미지 입력 및 전처리]
    H --> I[AI 모델 추론]
    I --> J{텀블러 감지 여부}
    J -->|감지| K[인증 성공 메시지]
    J -->|미감지| L[인증 실패 메시지]
```


## 💡 What I Learned

### 1. 데이터 전처리와 일반화 성능의 중요성

- 이미지 회전 및 가우시안 노이즈 추가를 통한 데이터 증강 경험
- 학습 데이터의 양뿐만 아니라 품질과 다양성의 중요성 이해
- 과적합(Overfitting)과 일반화(Generalization) 개념을 실제 모델 개발에 적용

### 2. AI 모델의 모바일 환경 적용

- PyTorch 모델을 TensorFlow Lite 형식으로 변환하고 Android 환경에 적용
- 출력 텐서 크기 불일치 문제를 해결하며 모델의 데이터 구조 이해
- 서로 다른 개발 환경 간 데이터 호환성의 중요성 인식

### 3. 객관적인 모델 성능 평가의 필요성

- 학습 데이터와 미학습 데이터를 활용한 객체 탐지 테스트
- 하이퍼파라미터 변경에 따른 성능 비교의 필요성 인식
- 정량적인 평가 지표를 활용한 모델 성능 검증의 중요성 이해

### 4. 역할 분담과 협업의 중요성

- 팀장으로서 프로젝트 일정 관리 및 팀원 간 의견 조율
- 프론트엔드, 백엔드, AI 모델 개발 결과물의 통합 경험
- 자신의 담당 분야뿐만 아니라 전체 서비스 구조를 이해하는 것의 중요성 인식



