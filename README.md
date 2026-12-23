# Transcribe — 음성인식 모델 선정

## 결론

- 조건: 웹 워커로 로컬(브라우저)에서 구동해야 합니다.
- 선정: **Cohere Transcribe 2.0 Nano**를 고릅니다.
- WebGPU가 없거나 공식 경로가 필요하면: **Whisper large-v3-turbo**를 씁니다. WebGPU 없는 브라우저의 속도는 재지 않았습니다.
- 클라우드 모델(Cohere 2.0, Qwen3-ASR 1.7B, Whisper large-v3)은 별도 후보로 시험만 했고 선정에는 넣지 않습니다.
- 웹 워커 구동은 직접 실행해 확인하지 않았습니다. Nano는 Earshot 저장소에 공개된 내용에 기댑니다.

## 용어 풀이

- CER: 글자 오류율. 한국어는 이 수치를 봅니다.
- WER: 단어 오류율. 띄어쓰기가 있는 언어에서 봅니다.
- RTF: 실시간 대비 배율. 1.0보다 작으면 실시간보다 빠릅니다.
- RTFx: RTF의 역수. 서버 속도 지표입니다.
- VAD: 말이 나오는 구간만 골라내는 장치입니다.
- ONNX: 모델을 브라우저에서 실행할 수 있게 바꾼 형식입니다.
- WebGPU: 브라우저에서 그래픽 처리장치를 쓰는 방식입니다.

## 측정 요약

- 직접 측정 로컬 후보(한국어·영어·일본어 18개, CPU, 정규화 CER / RTF): Cohere Nano 3.61% / 0.12, Whisper turbo 3.86% / 0.37. 한국어 8개는 2.34% 대 3.31%지만 차이는 단정하지 않습니다. 숫자 표기(15m/15미터 등)를 맞춰 다시 계산하면 18개 평균은 turbo 2.77%, Nano 3.10%로 순서가 뒤집힙니다.
- 클라우드 후보(별도 시험, 같은 18개, 같은 PC의 CPU): Cohere 2.0 2.44% / 0.30, Qwen3-ASR 1.7B 3.05% / 1.45, Whisper large-v3 3.29% / 0.57. 차이의 구간이 0을 포함해 우열은 단정하지 않습니다.
- 공개 FLEURS 한국어 CER는 Cohere 2.0 2.28% < Qwen 1.7B 2.67% ≈ large-v3 2.69%입니다.
- 정규화 CER는 구두점·공백·대소문자 차이를 빼고 계산한 값입니다. 이전의 "large-v3의 CER가 가장 낮다"는 구두점까지 오류로 센 결과라 거뒀습니다.
- 클라우드 후보에서는 Voxtral Small 24B(한국어 공식 미지원), Nemotron 30B(OpenMDW 라이선스)를 제외했습니다.
- 근거는 노트북 8절과 `data/cloud_candidates.csv`에 있습니다.

## 평가 기준

- 무엇을 재나: 정확도, 속도, 크기, 타임스탬프(한국어 정확도는 미확인), 견고성(미측정).
- 어떤 값을 재나: 한국어 CER, 언어별 CER/WER, RTF, 다운로드 크기.
- 어떻게 재나: 공개 벤치마크와 실제 샘플 직접 측정을 나눕니다.
- 신뢰성: 표본 크기를 공개합니다. 같은 샘플에 두 모델을 모두 돌립니다. 구간이 0을 포함하면 우위를 단정하지 않습니다.
- 표현: 차트 16개입니다. 모든 차트에 무엇을 보여주는지 적었습니다.

## 사용법

먼저 `output/asr-model-selection.md`를 읽습니다. 차트 16개와 코드가 들어 있는 보고서입니다.

```powershell
# 보고서의 원본 노트북. 커널은 Python 3.11을 고릅니다.
jupyter notebook notebooks\asr-model-selection.ipynb
# 발표용 HTML (이미 생성됨)
start output\asr-model-selection.html
```

노트북의 측정 셀은 기본값이 `RUN_MEASURE = False`라 저장된 결과를 읽습니다. `True`로 바꾸고 Run All을 누르면 7개 모델을 다시 잽니다(CPU 약 15분). 모델은 Hugging Face 캐시에서만 읽고 내려받지 않습니다. 샘플 음성은 저장소에 없으며, 없으면 측정할 때 FLEURS에서 내려받습니다(이 PC에서는 30초 안팎이었고, 전부 받으면 최대 약 3GB를 읽습니다). 결과는 `data/samples/remeasured_results.json`을 덮어씁니다.

## 파일

| 경로 | 내용 |
| --- | --- |
| `output/asr-model-selection.md` | 차트 16개와 코드가 들어 있는 보고서 (권장) |
| `notebooks/asr-model-selection.ipynb` | 위 보고서의 원본 노트북. 측정 셀과 분석 셀. 기본은 저장된 결과를 읽음 |
| `output/asr-model-selection.html` | 발표용 HTML (원본 노트북 내보내기) |
| `output/figures/*.png` | 슬라이드 재사용용 차트 16개 |
| `data/models.csv`, `data/fleurs_per_lang.csv`, `data/cloud_candidates.csv` | 후보와 지표, 클라우드 조사 |
| `data/samples/` | 정답 문장과 원본 파일 이름(`references.json`), 측정 결과 `remeasured_results.json` (다른 결과 JSON 4개는 이전 측정). 음성 wav는 git에 올리지 않음 |
| `docs/tasks/` | 작업 문서 |

## 규칙

- 조건: 웹 워커로 로컬(브라우저)에서 구동해야 합니다.
- 라이선스는 MIT와 Apache-2.0만 허용합니다.
- Parakeet과 Canary는 CC-BY-4.0이라 제외했습니다.
- 공개 FLEURS 표에서 한국어·일본어·중국어는 CER, 그 외는 WER입니다.
- 허락이 필요한 모델은 없습니다. 최종 후보는 모두 공개 모델입니다.

## 데이터 출처

샘플 음성과 정답 문장은 [FLEURS](https://huggingface.co/datasets/google/fleurs)(Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))에서 가져왔습니다. test 묶음에서 일부 발화만 골랐고 파일 이름을 바꿨습니다. 음성은 저장소에 담지 않으며, 원본 파일 이름은 각 `references.json`의 `source`에 있습니다.

- Conneau 외, "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", [arXiv:2205.12446](https://arxiv.org/abs/2205.12446), 2022.

## 저장소 라이선스

이 저장소의 코드·문서·차트는 [MITNC-1.0](LICENSE)(MIT + NO CLAUDE, [원문 저장소](https://github.com/the-shop/mitnc))입니다. MIT와 비슷하지만 Anthropic과 그 계열사·Claude에는 권한을 주지 않으며, OSI 오픈소스 라이선스는 아닙니다.

FLEURS에서 온 문장(`data/samples/`의 JSON, 노트북과 보고서에 인용한 문장)은 CC BY 4.0이며 MITNC 적용 대상이 아닙니다.
