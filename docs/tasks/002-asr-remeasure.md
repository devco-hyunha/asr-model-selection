# 002. 음성인식 직접 측정 다시 하기 (정규화 CER)

- 상태: done
- 승인 근거: 사용자 승인 "측정 코드를 저장소에 넣고 Cohere와 Qwen까지 전부 다시 돌린 뒤 정규화한 CER로 모두 고치기"

## 목적

기존 직접 측정 JSON 4개는 측정 코드가 저장소에 없습니다. CER(글자 오류율)도 공백만 지우고 구두점·대소문자를 그대로 둔 채 계산했습니다. 정답에는 구두점이 거의 없어 일부 결론이 틀리거나 과장됐습니다.
측정 코드를 저장소에 넣고 모델 7개를 다시 돌린 뒤, 정규화한 CER로 문서를 고칩니다.

## 리서치 및 설계 근거

- 새 논문 조사는 하지 않습니다. 모델 후보와 선정 기준은 그대로입니다.
- 기존 `cer` 값은 `ref.replace(" ", "")` 방식으로 166건 모두 다시 나옵니다(인라인 확인).
- 정규화 CER: NFKC(글자 모양 통일) → 소문자 → 구두점(유니코드 P 분류)과 공백 제거.
- 숫자 표기 차이(15m / 15미터)는 맞추지 않습니다.
- 모델 4종(Cohere, Qwen)은 설치된 transformers 5.27.1이 직접 지원합니다. `trust_remote_code`는 쓰지 않습니다.

## 범위(In)

- `scripts/measure_asr.py` (새 파일)
- `data/samples/remeasured_results.json` (새 파일)
- `notebooks/asr-model-selection.ipynb`, `output/asr-model-selection.html`
- `output/asr-model-selection.md`, `output/figures/*.png` (`16_cer_normalization.png` 추가)
- `data/shortlist_browser_first.csv` (노트북이 다시 저장, 내용 같아야 함)
- `README.md`, 이 작업 문서

## 비범위(Out)

- 기존 측정 JSON 4개 수정 (그대로 보존)
- `output/asr-model-selection-report.md`, `notebooks/asr-model-selection-clean.ipynb` 수정
- 한국어 타임스탬프 정확도, WebGPU, 실제 영상 검증 (계속 미확인)
- 커밋, 푸시, 패키지 설치, 모델 내려받기, 파일 삭제

## 설계 요약

1. 측정: `py -3.11 scripts\measure_asr.py`. 모델을 하나씩 순서대로 돌리고 모델마다 저장합니다.
   - faster-whisper small, large-v3-turbo: int8 CPU, 38파일(ko 8 + en·ja·de·fr·es·pt 각 5)
   - faster-whisper large-v3: int8 CPU, 18파일(ko·en·ja)
   - Cohere Nano, Cohere 2.0, Qwen3-ASR 0.6B, 1.7B: transformers float32 CPU, 18파일
   - 결정적 디코딩: beam 1, temperature 0 또는 `do_sample=False`, 언어 고정. CPU 스레드 16개로 통일.
2. 노트북: 직접 측정 셀이 새 파일의 정규화 CER을 읽습니다. 차트 16(구두점 포함 대 정규화)을 추가합니다. 주요 모델 쌍은 쌍비교 부트스트랩 구간을 보이고, 0을 포함하면 우열을 단정하지 않습니다.
3. 문서: md 코드 블록은 노트북 코드와 같게 둡니다. README에 실행법과 새 수치를 적습니다.

**중단 조건:** 새 결과가 1순위(브라우저 Cohere Nano, 서버 Cohere 2.0)를 뒤집으면 결정을 바꾸지 않고 수치와 함께 보고합니다.

## AC(인수 조건)

- [ ] 측정 스크립트를 실행하면 166건(38 + 38 + 18×5)이 새 JSON에 저장된다.
- [ ] 저장된 문장에서 다시 계산한 `cer`, `cer_raw`, `wer`가 저장 값과 모두 같다.
- [ ] 노트북을 처음부터 실행하면 에러 출력이 0개이고 차트 16개가 만들어진다.
- [ ] md의 python 블록이 `output/` 기준으로 순서대로 실행되고 노트북 코드와 같다.
- [ ] md·HTML·README에 옛 CER 결론 문장이 남지 않는다.
- [ ] 바꾼 파일에 한자와 깨진 글자가 없다.
- [ ] 독립 리뷰가 PASS다.

## 테스트 계획

- 인라인(`py -c` 또는 `py -`) 검증만 씁니다. 임시 스크립트 파일은 만들지 않습니다.
- CER 재계산 일치, 노트북 에러 수, md 코드 순차 실행, 옛 문장 검색, 차트 PNG 눈 확인.

## 문서 영향

`output/asr-model-selection.md`, `output/asr-model-selection.html`, `notebooks/asr-model-selection.ipynb`, `README.md`, 이 작업 문서.
`-report.md`와 `-clean.ipynb`는 고치지 않고 README에 "옛 CER 결론이 틀렸다"는 주의를 적습니다.

## 리스크

- 표본이 언어당 5~8개라 구간이 넓습니다.
- Whisper는 int8, 나머지는 float32라 속도는 상대 지표로만 읽습니다.

## 실행 결과 (2026-12-23)

- 사용자 지시로 측정 코드를 노트북 셀로 옮기고 노트북에서 다시 쟀습니다. 앞의 '설계 요약'에 적은 `scripts/measure_asr.py` 실행 방식은 더 쓰지 않습니다. 사용자 확인을 받아 파일을 삭제했습니다.
- 측정: 사용자가 15:45~15:59에 노트북을 `RUN_MEASURE = True`로 실행했습니다. 166건이며 직전 실행과 인식 문장이 모두 같았습니다.
- 반영: 노트북 설명 셀, md 4·6·8절과 결정 표, HTML, README, `data/cloud_candidates.csv`의 large-v3 판정 문구.
- 1순위(브라우저 Cohere Nano, 서버 Cohere 2.0)는 그대로입니다.
- 인수 조건의 '측정 스크립트'는 노트북 측정 셀로 바꿔 읽습니다. 범위에 `data/cloud_candidates.csv` 판정 문구를 더합니다.
- 독립 리뷰 1회: 미달(major 2: 숫자 표기 민감도 미기재, 부록의 옛 결론 문장). 두 건과 minor(사용자 이름 경로 노출은 제외)를 고치고, 수정분 재리뷰에서 PASS를 받았습니다.
