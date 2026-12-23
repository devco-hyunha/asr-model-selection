# 음성인식 모델 선정 — 정리본

> 노트북 `notebooks/asr-model-selection.ipynb`의 결론과 측정 결과를 차트와 코드까지 담아 정리한 문서입니다.
> 숫자는 공개 벤치마크와 직접 측정을 섞지 않고 구분해 두었습니다.
> 각 차트의 "코드"를 펼치면 만든 코드가 나옵니다. `output/` 폴더를 작업 폴더로 두고 위에서 아래로 실행하면 됩니다.

## 한 줄 결론

- **조건:** 웹 워커로 로컬(브라우저)에서 구동해야 합니다.
- **선정 → Cohere Transcribe 2.0 Nano**
- **WebGPU가 없거나 공식 경로가 필요하면 → Whisper large-v3-turbo**
- 클라우드 모델(Cohere 2.0, Qwen3-ASR 1.7B, Whisper large-v3)은 별도 후보로 시험만 했고 선정에는 넣지 않습니다. 직접 측정은 모두 같은 PC의 CPU에서 했습니다. 클라우드 서버에서 잰 값이 아닙니다.
- 웹 워커 구동은 직접 실행해 확인하지 않았습니다. Nano는 Earshot 저장소에 공개된 내용에 기댑니다.

turbo를 고른 이유는 공식 브라우저 경로입니다. WebGPU 없는 브라우저의 속도는 재지 않았습니다. CPU 직접 측정에서는 turbo가 Nano보다 약 2.6~3.9배 느렸습니다(같은 16스레드, turbo int8과 Nano float32로 정밀도가 다릅니다).

아직 최종 확정은 아닙니다. 실제 음성 10개 이상을 웹 워커에서 돌려 한 번 더 검증해야 합니다(9절).

---

## 범위와 규칙

- 조건: **웹 워커로 로컬(브라우저)에서 구동해야 합니다.**
- 라이선스는 **MIT와 Apache-2.0만** 허용합니다.
- 공개 벤치마크와 실제 샘플 직접 측정을 함께 담되, 같은 척도로 섞지 않습니다.

### 코드 실행 준비

아래 코드는 라이브러리와 CSV를 읽습니다. 다음 코드 블록들이 여기서 만든 값을 씁니다.

<details><summary>코드</summary>

```python
import json, pathlib, logging
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
# 한글 글꼴 굵기 경고만 숨깁니다. 결과에는 영향이 없습니다.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.titlesize": 12,
                     "font.family": ["Malgun Gothic", "Noto Sans KR", "DejaVu Sans"],
                     "axes.unicode_minus": False})
FIG = pathlib.Path("../output/figures"); FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv("../data/models.csv")
ex = pd.read_csv("../data/excluded.csv")
fl = pd.read_csv("../data/fleurs_per_lang.csv")
# model_id에서 조직 이름을 뺀 소문자 이름으로 models.csv 값을 찾습니다.
by_name = df.set_index(df.model_id.str.split("/").str[-1].str.lower())
print("candidates:", len(df), "| excluded:", len(ex), "| per-lang rows:", len(fl))
df.sort_values("created", ascending=False)[["model_id","params_m","license_hf","created","fleurs_ko_cer_pct","fleurs14_avg_cer_ko_wer_pct"]].to_string(index=False)
```

</details>

---

## 1. 상황별 결정

| 상황 | 선택 | 이유 |
| --- | --- | --- |
| 브라우저 + 한국어 | **Cohere Transcribe 2.0 Nano** | 한국어 공개 CER 2.67%, 직접 측정 8개 2.34%(turbo 3.31%, 차이는 단정 안 함, 숫자 표기를 맞추면 두 값이 거의 같음). 단어 타임스탬프 내장(한국어 타임스탬프 정확도는 미확인). 브라우저용 ONNX(q4, 286MB) 실행이 Earshot 저장소에 공개돼 있음(직접 돌려 보지는 않음) |
| WebGPU 없음 | **Whisper large-v3-turbo** | 고른 이유는 공식 브라우저 경로(Transformers.js). 한국어 공개 CER 2.68%로 Nano와 사실상 같음. WebGPU 없는 브라우저 속도는 미측정. CPU 직접 측정에서는 turbo가 Nano보다 약 2.6~3.9배 느렸음(양자화 조건 다름) |
| 브라우저에서 지원 언어가 더 필요 | **Qwen3-ASR 0.6B** | 30개 언어. 크기(600M)는 Nano(450M)보다 크고, 타임스탬프용 정렬 모델(0.6B)이 따로 필요함 |

클라우드 후보(Cohere 2.0, Qwen3-ASR 1.7B, Whisper large-v3)는 선정하지 않고 8절에 시험 결과만 남겼습니다.

---

## 2. 먼저 조건을 걸렀다

성능을 보기 전에 조건을 통과한 모델만 남겼습니다. 단계마다 앞 단계를 통과한 모델만 셉니다.

| 단계 | 남은 모델 |
| --- | ---: |
| 검토한 모델 (후보 8개 + 제외 9개) | 17개 |
| 라이선스 통과 (MIT / Apache-2.0 확인) | 11개 |
| 한국어 지원 | 8개 |
| 한국어 지표 수집 (Whisper small은 공개 표에 없어 미수집) | 7개 |
| 브라우저 실행 경로 확인 (Qwen3-ASR 1.7B는 미확인, Cohere 03-2026은 transformers 전용) | 5개 |
| 로컬 최종 후보 (Nano, Whisper turbo, Qwen 0.6B) | 3개 |

![선정 퍼널: 17개에서 3개까지 줄어드는 단계](figures/01_funnel.png)

- **무엇**: 조건을 거칠수록 후보가 줄어듭니다.
- **뜻**: 성능이 좋아도 라이선스·한국어·브라우저 조건에 안 맞으면 탈락합니다.
- **주의**: 접근 제한(401)으로 라이선스를 확인하지 못한 Voxtral Mini 3B·Moonshine-large는 라이선스 단계에서 빠졌습니다. 마지막 3개는 크기를 보고 사람이 고른 값입니다(Cohere 2.0과 large-v3는 크기가 커서 클라우드 후보로 따로 시험). 클라우드 조사 모델은 이 17개와 따로 셉니다(8절).

<details><summary>코드</summary>

```python
# 단계마다 앞 단계를 통과한 모델만 셉니다. 마지막 단계를 빼면 data/의 CSV에서 계산합니다.
allowed = ["mit", "apache-2.0"]
license_ok = pd.concat([df.license_hf, ex.license_hf]).isin(allowed).sum()
# 제외 목록에서 라이선스를 통과한 3개는 reason 열에 "영어 전용" 또는 "한국어 없음"으로 적혀 있습니다.
ko_ok = df[df.license_hf.isin(allowed) & (df.ko_supported == "yes")]
has_metric = ko_ok.dropna(subset=["fleurs_ko_cer_pct"])
browser_ok = has_metric[~has_metric.browser_path.str.contains("미확인")
                        & ~has_metric.browser_path.str.startswith("transformers")]
stages = ["검토한 모델\n(후보 8 + 제외 9)", "라이선스 통과\n(MIT/Apache-2.0)", "한국어 지원",
          "한국어 지표 수집", "브라우저 실행 경로\n확인", "로컬 최종 후보"]
# 마지막 3개(Cohere Nano, Whisper turbo, Qwen 0.6B)는 크기를 보고 사람이 고른 값입니다.
counts = [len(df) + len(ex), license_ok, len(ko_ok), len(has_metric), len(browser_ok), 3]
fig, ax = plt.subplots(figsize=(9, 4.6))
colors = ["#b8cad8", "#9db4c6", "#6f97b8", "#4a7ca5", "#2f6b9a", "#d97706"]
bars = ax.barh(stages[::-1], counts[::-1], color=colors[::-1])
for b, v in zip(bars, counts[::-1]): ax.text(v + 0.3, b.get_y() + b.get_height()/2, f"{v}개", va="center", fontweight="bold")
ax.set_xlim(0, 19); ax.set_xlabel("모델 수"); ax.set_title("선정 퍼널: 조건 통과 후 남은 모델 수")
plt.tight_layout(); plt.savefig(FIG/"01_funnel.png"); plt.show()
print("단계별 모델 수:", [int(c) for c in counts])
print("무엇: 조건을 거칠수록 후보가 줄어듭니다. 그래서 뜻: 성능이 좋아도 라이선스·한국어·브라우저 조건에 안 맞으면 탈락합니다. 주의: Voxtral Mini 3B·Moonshine-large는 401로 라이선스를 확인하지 못해 빠졌습니다. 마지막 3개는 사람이 고른 값입니다.")
```

</details>

대표적인 제외 사례:

- **Parakeet, Canary** — CC-BY-4.0이라 라이선스 제외. Parakeet v2는 영어 전용이고, v3와 Canary는 한국어가 없음.
- **Voxtral Small 24B** (클라우드 조사 모델, 퍼널 17개에 포함되지 않음) — Apache-2.0이지만 공식 지원 언어 8개에 한국어가 없음.
- **Nemotron 3.5 Transcribe 30B** (클라우드 조사 모델, 퍼널 17개에 포함되지 않음) — 한국어를 지원하지만 라이선스가 OpenMDW-1.1이라 제외.
- **Moonshine-large, Voxtral Mini 3B 등** — 접근 제한(401)으로 라이선스·언어를 확인하지 못해 보류.

전체 제외 목록은 부록 B에 있습니다.

---

## 3. 공개 벤치마크가 말하는 것

출처: Cohere Transcribe 2.0 README의 FLEURS 표(같은 실행·같은 정규화). 일본어·한국어·중국어는 글자 오류율(CER), 나머지는 단어 오류율(WER)입니다. "14개 언어 평균"은 CER와 WER이 섞인 평균이라, 약한 언어 하나가 값을 크게 흔듭니다.

| 모델 | 크기 | 한국어 CER ↓ | 14개 언어 평균 ↓ | 언어 수 |
| --- | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2.0 | 2,150M | **2.28%** | **2.99%** | 14 |
| Cohere Transcribe 2.0 Nano | 450M | 2.67% | 4.51% | 14 |
| Whisper large-v3-turbo | 809M | 2.68% | 4.58% | 99 |
| Qwen3-ASR 1.7B | 1,700M | 2.67% | 6.83% | 30 |
| Whisper large-v3 | 1,550M | 2.69% | 5.31% | 99 |
| Qwen3-ASR 0.6B | 600M | 3.28% | 11.82% | 30 |

### 3.1 한국어 CER와 14개 언어 평균

![한국어 CER와 14개 언어 평균 막대 차트](figures/02_korean_vs_avg.png)

- **무엇**: 한국어 CER는 2.28~3.28%로 좁습니다.
- **뜻**: 한국어만 보면 모델 차이가 크지 않습니다. Cohere 2.0(2.15B)은 450M Nano보다 0.39%포인트(p)만 좋습니다.
- **주의**: 14개 언어 평균은 그리스어 등 약한 언어에 크게 흔들립니다(Qwen 0.6B 11.82%).

<details><summary>코드</summary>

```python
ko = fl.sort_values("ko")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
axes[0].barh(ko.model, ko.ko, color="#2f6b9a")
axes[0].set_xlabel("FLEURS 한국어 CER (%) — 낮을수록 좋음"); axes[0].set_title("한국어 CER (공개 벤치마크)")
for i, v in enumerate(ko.ko): axes[0].text(v + 0.08, i, f"{v:.2f}%", va="center", fontweight="bold")
axes[0].set_xlim(0, 4.2)
axes[1].barh(ko.model, ko.avg, color="#9db4c6")
axes[1].set_xlabel("FLEURS 14개 언어 평균 (%)"); axes[1].set_title("14개 언어 평균 (한국어 포함)")
for i, v in enumerate(ko.avg): axes[1].text(v + 0.15, i, f"{v:.2f}%", va="center")
axes[1].set_xlim(0, 13)
plt.tight_layout(); plt.savefig(FIG/"02_korean_vs_avg.png"); plt.show()
print("무엇: 한국어 CER는 2.28~3.28%로 좁습니다. 그래서 뜻: 한국어만 보면 모델 차이가 크지 않습니다. 주의: 14개 언어 평균은 그리스어 등 약한 언어에 크게 흔들립니다(Qwen 0.6B 11.82%).")
```

</details>

### 3.2 14개 언어별 표

| 모델 | en | es | fr | de | it | pt | nl | pl | el | ar | ja | ko | vi | zh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere 2.0 | 2.98 | 2.06 | 2.73 | 2.45 | 1.21 | 2.57 | 3.48 | 2.72 | 4.05 | 3.23 | 2.28 | 2.28 | 3.05 | 6.84 |
| Cohere 2.0 Nano | 3.95 | 2.68 | 4.31 | 3.68 | 1.73 | 3.55 | 4.80 | 5.44 | 7.38 | 4.35 | 4.17 | 2.67 | 5.54 | 8.83 |
| Qwen3-ASR 1.7B | 3.06 | 2.73 | 4.10 | 3.93 | 2.31 | 3.70 | 6.86 | 12.04 | 26.95 | 9.02 | 5.28 | 2.67 | 5.57 | 7.39 |
| Qwen3-ASR 0.6B | 4.11 | 4.35 | 6.97 | 6.43 | 4.98 | 5.91 | 13.98 | 24.44 | 48.13 | 17.99 | 8.50 | 3.28 | 8.68 | 7.73 |
| Whisper large-v3 | 3.95 | 2.53 | 5.01 | 3.77 | 2.09 | 3.37 | 5.39 | 4.49 | 11.11 | 9.50 | 4.61 | 2.69 | 8.17 | 7.61 |
| Whisper large-v3-turbo | 4.05 | 2.55 | 4.21 | 3.64 | 1.68 | 3.28 | 5.09 | 4.32 | 9.48 | 5.71 | 4.27 | 2.68 | 5.18 | 7.96 |

단위는 %이며 낮을수록 좋습니다.

![14개 언어 오류율 히트맵](figures/03_language_heatmap.png)

- **무엇**: 언어마다 강약이 크게 다릅니다. 색이 진할수록 오류율이 높습니다.
- **뜻**: "멀티링구얼(여러 언어 지원)"이라는 말만으로 고르면 안 됩니다. Qwen 0.6B는 한국어 3.28%인데 그리스어는 48.13%입니다.
- **주의**: 색은 15%에서 잘랐습니다. 큰 값은 숫자로 읽습니다.

<details><summary>코드</summary>

```python
langs = ["en","es","fr","de","it","pt","nl","pl","el","ar","ja","ko","vi","zh"]
fig, ax = plt.subplots(figsize=(13, 4.8))
mat = fl.set_index("model")[langs].values
ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=15)
ax.set_xticks(range(len(langs))); ax.set_xticklabels(langs)
ax.set_yticks(range(len(fl))); ax.set_yticklabels(fl.model)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if mat[i, j] > 9 else "black")
ax.set_title("FLEURS 언어별 오류율 히트맵 (색이 진할수록 오류율이 높음, 15% 초과는 같은 색)")
plt.tight_layout(); plt.savefig(FIG/"03_language_heatmap.png"); plt.show()
print("무엇: 언어마다 강약이 크게 다릅니다. 그래서 뜻: '멀티링구얼(여러 언어 지원)'이라는 말만으로 고르면 안 됩니다. 주의: 히트맵은 색을 15%에서 잘라 표시했으므로 그리스어 같은 큰 값은 숫자로 읽어야 합니다.")
```

</details>

### 3.3 크기 대비 한국어 성능

![크기와 한국어 CER의 파레토 차트](figures/04_pareto.png)

- **무엇**: 크기가 커진다고 한국어 CER가 계속 좋아지지는 않습니다. 주황 동그라미는 Nano와 Cohere 2.0입니다(파레토 최적: 더 작으면서 오류도 같거나 낮은 다른 모델이 없는 점).
- **뜻**: Cohere 2.0(2B)은 450M Nano보다 한국어에서 0.39%p만 좋습니다.
- **주의**: 공개 벤치마크 기준입니다. Qwen 1.7B는 Nano와 CER가 같고 더 커서 제외됩니다. y축을 뒤집어 왼쪽 위일수록 좋습니다.

<details><summary>코드</summary>

```python
d = fl.dropna(subset=["ko"]).copy()
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.scatter(d.params_m, d.ko, s=110, c="#2f6b9a", zorder=3)
# 점이 가까운 모델은 글자가 겹치지 않게 위치를 따로 잡습니다.
offsets = {"cohere-transcribe-2.0": ((-12, -4), "right"), "whisper-large-v3": ((-8, -16), "right")}
for _, r in d.iterrows():
    xy, ha = offsets.get(r.model, ((8, 6), "left"))
    ax.annotate(r.model, (r.params_m, r.ko), fontsize=9, xytext=xy, textcoords="offset points", ha=ha)
ax.set_xscale("log"); ax.set_xlim(380, 2700); ax.set_ylim(3.38, 2.18)  # y축을 뒤집어 위쪽이 CER가 낮습니다.
ax.set_xticks([450, 600, 809, 1550, 2150], labels=["450", "600", "809", "1550", "2150"]); ax.minorticks_off()
ax.set_xlabel("파라미터 수 (백만, 로그)"); ax.set_ylabel("FLEURS 한국어 CER (%)")
ax.set_title("파레토: 크기와 한국어 정확도\n(왼쪽 위일수록 좋음: 작고 CER가 낮음)")
# 크기와 오류가 둘 다 같거나 작고, 하나는 더 작은 모델이 있으면 제외합니다.
def dominated(r):
    return ((d.params_m <= r.params_m) & (d.ko <= r.ko) & ((d.params_m < r.params_m) | (d.ko < r.ko))).any()
pareto = d[~d.apply(dominated, axis=1)].sort_values("params_m")
for _, r in pareto.iterrows(): ax.scatter([r.params_m], [r.ko], s=300, facecolors="none", edgecolors="#d97706", linewidth=2)
plt.tight_layout(); plt.savefig(FIG/"04_pareto.png"); plt.show()
print("파레토 최적(크기 대비 한국어 성능):", ", ".join(pareto.model))
print("무엇: 크기가 커질수록 한국어 CER가 계속 좋아지는 것은 아닙니다. 그래서 뜻: Cohere 2.0(2B)은 450M Nano보다 한국어에서 0.39%p만 좋습니다. 주의: 공개 벤치마크 기준입니다. Qwen 1.7B는 Nano와 CER가 같고 더 커서 제외됩니다.")
```

</details>

### 3.4 영어

![영어 Open ASR 9-set WER 막대 차트](figures/05_english_open_asr.png)

- **무엇**: 영어 Open ASR Leaderboard 9-set WER입니다. 1위는 Cohere 2.0(4.97%)입니다.
- **뜻**: 1위는 한국어와 같지만 아래 순서는 다릅니다. 영어는 Nano(5.77%)가 Qwen 1.7B(6.15%)보다 낫고, Qwen 0.6B(7.07%)가 03-2026(6.72%)보다 뒤입니다.
- **주의**: README 표의 값입니다. Qwen 2종 점수는 `data/`에 없어 직접 적었고, 이번에 원문을 다시 확인하지 못했습니다. Whisper 값은 확인한 것이 없어 비교하지 않습니다.

<details><summary>코드</summary>

```python
# 영어 Open ASR Leaderboard 9-set. 출처: Cohere Transcribe 2.0 README 표입니다.
# Cohere 3종의 점수와 모든 모델의 크기는 data/models.csv에서 읽습니다.
eng = by_name.loc[["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano", "cohere-transcribe-03-2026",
                   "qwen3-asr-1.7b", "qwen3-asr-0.6b"], ["open_asr_9set_wer_pct", "params_m"]]
eng = eng.rename(columns={"open_asr_9set_wer_pct": "open_asr_9set_wer"}).rename_axis("model").reset_index()
# Qwen 2종 점수는 data/에 없어 README 표 값을 직접 적습니다.
for name, wer in [("qwen3-asr-1.7b", 6.15), ("qwen3-asr-0.6b", 7.07)]:
    eng.loc[eng.model == name, "open_asr_9set_wer"] = wer
fig, ax = plt.subplots(figsize=(9, 4.4))
eng_sorted = eng.sort_values("open_asr_9set_wer")
ax.barh(eng_sorted.model, eng_sorted.open_asr_9set_wer, color="#4a7ca5")
for i, v in enumerate(eng_sorted.open_asr_9set_wer): ax.text(v + 0.1, i, f"{v:.2f}%", va="center", fontweight="bold")
ax.set_xlabel("Open ASR Leaderboard 9-set WER (%) — 낮을수록 좋음"); ax.set_title("영어 정확도 (공개 벤치마크)")
ax.invert_yaxis(); plt.tight_layout(); plt.savefig(FIG/"05_english_open_asr.png"); plt.show()
print("무엇: 이 5개 중 영어도 Cohere 2.0이 가장 좋습니다. 그래서 뜻: 1위는 한국어와 같지만 아래 순서는 다릅니다(영어는 Nano가 Qwen 1.7B보다 낫고, Qwen 0.6B가 03-2026보다 뒤입니다). 주의: README 표를 옮긴 값이며 Qwen 2종 점수는 data/에 없습니다. Whisper 값은 확인한 것이 없어 비교하지 않습니다.")
```

</details>

---

## 4. 직접 측정 — 실제 음성 파일을 직접 돌렸다

- 환경: AMD Ryzen AI Max+ 395 CPU, 16스레드(그래픽 장치 없음). FLEURS 실제 음성 파일을 썼습니다.
- 표본: 한국어 8개, 나머지 언어 각 5개. Whisper small·turbo는 7개 언어 38개, 나머지 5개 모델은 한국어·영어·일본어 18개입니다. 모두 166건입니다.
- Whisper는 faster-whisper 1.2.1 int8, Cohere·Qwen은 transformers 5.27.1 + torch 2.6.0 float32로 돌렸습니다.
- 설정은 고정했습니다(언어 고정, beam 1, 무작위 선택 없음).
- 2026-12-23에 노트북에서 다시 쟀습니다. 스크립트로 잰 직전 실행과 인식 문장 166건이 모두 같았습니다.
- 양자화(숫자 정밀도를 줄이는 방식)가 달라 **정확도는 같은 샘플끼리, 속도는 상대 지표로만** 읽습니다.
- CER는 **정규화 CER**입니다. 글자 모양(NFKC)과 대소문자를 맞추고 구두점·공백을 뺍니다. 15m와 15미터 같은 숫자 표기 차이는 오류로 셉니다.

**숫자 표기 민감도.** 정답과 인식 결과의 숫자 표기 6곳(`15미터`→`15m`, `일만`→`1만`, `두 개`→`2개`, `팔월 십오일`→`8월 15일`, `6:6`→`6대6`, `25-30`→`25 to 30`)을 손으로 맞춰 다시 계산하면, 한국어 Nano 대 turbo는 2.34% 대 3.31%에서 1.19% 대 1.16%로, 18개 평균은 3.61% 대 3.86%에서 3.10% 대 2.77%로 바뀌어 순서가 뒤집힙니다. 클라우드 3종의 한국어는 0.86~1.19%로 벌어집니다. Cohere 2.0의 18개 평균(2.06%)은 여전히 가장 낮지만, Nano와의 차이는 구간이 0에 닿아 우열을 단정하지 않습니다. 표와 차트는 표기를 맞추지 않은 값입니다.
- 원시 결과는 `data/samples/remeasured_results.json`입니다.

측정 코드입니다. `RUN_MEASURE = True`로 바꾸면 7개 모델을 다시 잽니다(CPU 약 15분, Python 3.11). `False`면 저장된 결과를 읽습니다.

<details><summary>코드</summary>

```python
# 점수 계산: 측정할 때 쓰는 함수입니다.
import gc, json, os, platform, time, unicodedata
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

SAMPLES_DIR = Path("../data/samples")
RESULTS = SAMPLES_DIR / "remeasured_results.json"
LANG_DIRS = {"ko": "ko_fleurs", **{lang: f"fleurs_{lang}" for lang in ["en", "ja", "de", "fr", "es", "pt"]}}
ALL_LANGS = list(LANG_DIRS)
CORE_LANGS = ["ko", "en", "ja"]
MAX_NEW_TOKENS = 400

# (결과에 적는 이름, 엔진, 모델 저장소, 측정 언어)
MODELS = [
    ("small", "faster-whisper", "Systran/faster-whisper-small", ALL_LANGS),
    ("large-v3-turbo", "faster-whisper", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", ALL_LANGS),
    ("whisper-large-v3", "faster-whisper", "Systran/faster-whisper-large-v3", CORE_LANGS),
    ("cohere-transcribe-2.0-nano", "cohere", "CohereLabs/cohere-transcribe-2.0-nano", CORE_LANGS),
    ("cohere-transcribe-2.0", "cohere", "CohereLabs/cohere-transcribe-2.0", CORE_LANGS),
    ("qwen3-asr-0.6b", "qwen", "Qwen/Qwen3-ASR-0.6B-hf", CORE_LANGS),
    ("qwen3-asr-1.7b", "qwen", "Qwen/Qwen3-ASR-1.7B-hf", CORE_LANGS),
]


def normalize(text):
    """표기 차이를 걷어냅니다: NFKC → 소문자 → 구두점 삭제. 숫자 표기(15m/15미터)는 맞추지 않습니다."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in text if not unicodedata.category(c).startswith("P"))


def edit_distance(a, b):
    """레벤슈타인 거리(넣기·빼기·바꾸기 최소 횟수)입니다."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rate(ref_units, hyp_units):
    return round(edit_distance(ref_units, hyp_units) / len(ref_units), 4)


def score(reference, hypothesis):
    ref, hyp = normalize(reference), normalize(hypothesis)
    return {
        "cer": error_rate("".join(ref.split()), "".join(hyp.split())),
        # 이전 측정과 같은 방식: 일반 공백(U+0020)만 지웁니다.
        "cer_raw": error_rate(reference.replace(" ", ""), hypothesis.replace(" ", "")),
        "wer": error_rate(ref.split(), hyp.split()),
    }
```

</details>

<details><summary>코드</summary>

```python
# 모델 실행: 엔진별로 모델을 불러오고 파일을 하나씩 전사합니다.
def load_faster_whisper(path, threads):
    from faster_whisper import WhisperModel

    model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads, local_files_only=True)

    def transcribe(audio, lang):
        segments, _ = model.transcribe(audio, language=lang, beam_size=1, temperature=0.0,
                                       condition_on_previous_text=False)
        return "".join(segment.text for segment in segments).strip()

    return transcribe


def load_cohere(path, threads):
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(path, dtype=torch.float32,
                                                                local_files_only=True).eval()

    def transcribe(audio, lang):
        inputs = processor.apply_transcription_request(audio, language=lang).to(dtype=torch.float32)
        chunk_index = inputs.pop("audio_chunk_index")
        output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS)
        return processor.decode(output, skip_special_tokens=True, audio_chunk_index=chunk_index)[0].strip()

    return transcribe


def load_qwen(path, threads):
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(path, dtype=torch.float32,
                                                             local_files_only=True).eval()

    def transcribe(audio, lang):
        inputs = processor.apply_transcription_request(audio, language=lang).to(dtype=torch.float32)
        output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return processor.decode(new_tokens, return_format="transcription_only")[0].strip()

    return transcribe


LOADERS = {"faster-whisper": load_faster_whisper, "cohere": load_cohere, "qwen": load_qwen}
PRECISION = {"faster-whisper": "int8", "cohere": "float32", "qwen": "float32"}


# 샘플 음성은 git에 올리지 않습니다. 없는 파일만 FLEURS(CC BY 4.0) test 압축에서 꺼냅니다.
FLEURS_URL = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data"
FLEURS_CODES = {"ko": "ko_kr", "en": "en_us", "ja": "ja_jp", "de": "de_de", "fr": "fr_fr", "es": "es_419", "pt": "pt_br"}


def fetch_samples(langs, root=SAMPLES_DIR):
    """없는 wav만 내려받습니다. 압축(언어당 약 0.2~0.6GB)은 읽기만 하고 디스크에 저장하지 않습니다."""
    for lang in langs:
        folder = root / LANG_DIRS[lang]
        items = json.loads((SAMPLES_DIR / LANG_DIRS[lang] / "references.json").read_text(encoding="utf-8"))
        missing = {item["source"]: item["file"] for item in items if not (folder / item["file"]).exists()}
        if not missing:
            continue
        print(f"[{lang}] 샘플 {len(missing)}개를 FLEURS에서 내려받습니다", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        url = f"{FLEURS_URL}/{FLEURS_CODES[lang]}/audio/test.tar.gz"
        with urllib.request.urlopen(url, timeout=60) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                name = Path(member.name).name
                if name not in missing:
                    continue
                audio, rate = sf.read(io.BytesIO(archive.extractfile(member).read()), dtype="float32")
                sf.write(folder / missing.pop(name), audio, rate, subtype="PCM_16")
                if not missing:
                    break
        if missing:
            raise FileNotFoundError(f"FLEURS 압축에서 찾지 못했습니다: {sorted(missing)}")


def load_samples(langs):
    for lang in langs:
        folder = SAMPLES_DIR / LANG_DIRS[lang]
        for item in json.loads((folder / "references.json").read_text(encoding="utf-8")):
            audio, rate = sf.read(folder / item["file"], dtype="float32")
            if rate != 16000 or audio.ndim != 1:
                raise ValueError(f"16kHz 단일 채널이 아닙니다: {folder / item['file']}")
            yield lang, item["file"], item["reference"], audio, len(audio) / rate


def cached_model_dir(repo):
    """캐시에 있는 모델 폴더를 찾습니다. README처럼 실행에 필요 없는 파일이 빠져 있어도 됩니다."""
    config = try_to_load_from_cache(repo, "config.json")
    if not isinstance(config, str):
        raise FileNotFoundError(f"Hugging Face 캐시에 모델이 없습니다: {repo}")
    return str(Path(config).parent)


def measure(name, engine, repo, langs, threads):
    path = cached_model_dir(repo)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    load_start = time.perf_counter()
    transcribe = LOADERS[engine](path, threads)
    load_s = time.perf_counter() - load_start
    samples = list(load_samples(langs))
    # 첫 실행의 준비 시간이 속도에 섞이지 않도록 한 번 돌려 두고 기록하지 않습니다.
    transcribe(samples[0][3], samples[0][0])
    rows = []
    for lang, file, reference, audio, duration in samples:
        start = time.perf_counter()
        hypothesis = transcribe(audio, lang)
        elapsed = time.perf_counter() - start
        rows.append({"model": name, "lang": lang, "file": file, "duration_s": round(duration, 2),
                     "elapsed_s": round(elapsed, 2), "rtf": round(elapsed / duration, 3),
                     "reference": reference, "hypothesis": hypothesis, **score(reference, hypothesis)})
        print(f"[{name}] {file} cer={rows[-1]['cer']:.4f} rtf={rows[-1]['rtf']:.3f}", flush=True)
    info = {"engine": engine, "repo": repo, "revision": Path(path).name, "precision": PRECISION[engine],
            "started_at": started, "load_s": round(load_s, 1), **summarize(rows)}
    return info, rows


def mean(values):
    return round(sum(values) / len(values), 4)


def summarize(rows):
    langs = list(dict.fromkeys(row["lang"] for row in rows))
    by_lang = {key: {lang: mean([r[key] for r in rows if r["lang"] == lang]) for lang in langs}
               for key in ["cer", "cer_raw", "wer", "rtf"]}
    return {"n": len(rows),
            **{f"mean_{key}": mean([r[key] for r in rows]) for key in ["cer", "cer_raw", "wer", "rtf"]},
            **{f"by_lang_mean_{key}": value for key, value in by_lang.items()},
            "total_audio_s": round(sum(r["duration_s"] for r in rows), 1),
            "total_elapsed_s": round(sum(r["elapsed_s"] for r in rows), 1)}


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def build_meta(threads):
    packages = ["faster-whisper", "ctranslate2", "transformers", "torch", "soundfile", "huggingface_hub"]
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "packages": {"python": platform.python_version(), **{name: version(name) for name in packages}},
        "device": {"cpu": cpu_name(), "logical_processors": os.cpu_count(), "os": platform.platform(),
                   "accelerator": "none (CPU only)"},
        "settings": {
            "cpu_threads": threads,
            "faster_whisper": "int8, beam_size=1, temperature=0.0, language fixed, condition_on_previous_text=False",
            "transformers": f"float32, do_sample=False, num_beams=1, max_new_tokens={MAX_NEW_TOKENS}, language fixed",
            "warmup": "each model transcribes the first file once before timing",
            "elapsed_s": "feature extraction + decoding (model load and audio file read excluded)",
        },
        "metrics": {
            "cer": "NFKC, lowercase, punctuation (Unicode P*) and whitespace removed",
            "cer_raw": "previous method: only U+0020 spaces removed, punctuation and case kept",
            "wer": "NFKC, lowercase, punctuation removed, split on whitespace (not meaningful for ja)",
            "not_normalized": "number and unit spelling differences (e.g. 15m vs 15미터) are counted as errors",
        },
    }


def save(path, data):
    """쓰는 도중 끊겨도 기존 파일이 깨지지 않게 임시 이름에 쓴 뒤 바꿔 끼웁니다."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(path)
```

</details>

<details><summary>코드</summary>

```python
# 모델을 실제로 돌리는 셀입니다. False면 저장된 결과를 그대로 씁니다.
# True로 바꾸면 7개 모델을 다시 잽니다(CPU 약 15분, Python 3.11 커널, 모델은 Hugging Face 캐시에서만 읽음).
# 샘플 음성이 없으면 먼저 FLEURS에서 내려받습니다(전부 없으면 최대 약 3GB를 읽습니다).
RUN_MEASURE = False or os.environ.get("ASR_MEASURE") == "1"
# 아래 출력은 2026-12-23 15:45~15:59에 True로 바꿔 이 노트북에서 다시 잰 기록입니다.
THREADS = 16

if RUN_MEASURE:
    os.environ["HF_HUB_OFFLINE"] = "1"  # 라이브러리를 불러오기 전에 내려받기를 막습니다.
    import io, tarfile, urllib.request

    import soundfile as sf
    import torch
    from huggingface_hub import try_to_load_from_cache

    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    fetch_samples(ALL_LANGS)
    data = {"meta": build_meta(THREADS), "models": {}, "samples": []}
    for name, engine, repo, langs in MODELS:
        print(f"=== {name} 시작", flush=True)
        info, rows = measure(name, engine, repo, langs, THREADS)
        data["models"][name] = info
        data["samples"] += rows
        save(RESULTS, data)  # 모델 하나가 끝날 때마다 저장합니다.
        print(f"=== {name} 저장: n={info['n']} mean_cer={info['mean_cer']:.4f} mean_rtf={info['mean_rtf']:.3f}", flush=True)
        gc.collect()
    data["meta"]["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    save(RESULTS, data)
    print(f"완료: {len(data['samples'])}건 -> {RESULTS}")
else:
    print(f"RUN_MEASURE=False: 저장된 결과를 씁니다 -> {RESULTS}")
```

</details>

원시 결과를 읽는 코드입니다.

<details><summary>코드</summary>

```python
import pathlib, json
def load_json(p): return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

# 위 측정 셀이 만든 결과입니다. cer·wer는 정규화한 값이고, cer_raw는 이전 방식 값입니다.
res = load_json("../data/samples/remeasured_results.json")
all_res = pd.DataFrame(res["samples"])
samples = all_res[all_res.model.isin(["small", "large-v3-turbo"])].reset_index(drop=True)
print("직접 측정 전체:", len(all_res), "건 | Whisper small·turbo:", len(samples), "건 | 언어:", sorted(samples.lang.unique()))
print("측정 환경:", res["meta"]["device"]["cpu"], "| 스레드", res["meta"]["settings"]["cpu_threads"],
      "| transformers", res["meta"]["packages"]["transformers"], "| faster-whisper", res["meta"]["packages"]["faster-whisper"])
samples.groupby(["lang", "model"])[["cer", "wer", "rtf"]].mean().round(4).to_string()
```

</details>

### 4.1 Whisper 2종 — 전 언어 CER·WER·RTF

| 언어 | 모델 | CER ↓ | WER ↓ | RTF ↓ |
| --- | --- | ---: | ---: | ---: |
| 독일어 (n=5) | large-v3-turbo | 0.27% | 4.06% | 0.35 |
| 독일어 (n=5) | small | 2.50% | 7.86% | 0.13 |
| 영어 (n=5) | large-v3-turbo | 2.35% | 8.05% | 0.48 |
| 영어 (n=5) | small | 2.47% | 6.71% | 0.15 |
| 스페인어 (n=5) | large-v3-turbo | 0.37% | 2.12% | 0.35 |
| 스페인어 (n=5) | small | 0.87% | 7.58% | 0.12 |
| 프랑스어 (n=5) | large-v3-turbo | 6.94% | 13.98% | 0.42 |
| 프랑스어 (n=5) | small | 9.85% | 19.19% | 0.14 |
| 일본어 (n=5) | large-v3-turbo | 6.26% | — | 0.30 |
| 일본어 (n=5) | small | 14.61% | — | 0.11 |
| 한국어 (n=8) | large-v3-turbo | 3.31% | 17.28% | 0.35 |
| 한국어 (n=8) | small | 3.89% | 30.71% | 0.12 |
| 포르투갈어 (n=5) | large-v3-turbo | 4.68% | 8.86% | 0.31 |
| 포르투갈어 (n=5) | small | 6.70% | 14.59% | 0.11 |

일본어는 띄어쓰기가 없어 WER(단어 단위)가 의미가 없습니다. 그래서 뺐습니다.

![언어별 평균 CER와 WER 막대 차트](figures/06_local_cer_wer_by_lang.png)

- **무엇**: 직접 측정한 언어별 오류율입니다.
- **뜻**: 7개 언어 모두 turbo의 평균 CER가 낮습니다. 차이가 확실한지는 6절의 구간으로 봅니다.
- **주의**: 언어당 5개(한국어 8개)라 어려운 샘플 하나가 평균을 크게 흔듭니다.

<details><summary>코드</summary>

```python
pivot_cer = samples.pivot_table(index="lang", columns="model", values="cer", aggfunc="mean") * 100
# 일본어는 띄어쓰기가 없어 WER(단어 단위)가 무의미합니다. WER 차트에서는 제외합니다.
pivot_wer = samples[samples.lang != "ja"].pivot_table(index="lang", columns="model", values="wer", aggfunc="mean") * 100
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, pivot, title in [(axes[0], pivot_cer, "언어별 평균 정규화 CER (%) — 낮을수록 좋음"),
                         (axes[1], pivot_wer, "언어별 평균 WER (%) — 일본어 제외 (띄어쓰기 없음)")]:
    x = np.arange(len(pivot)); w = 0.38
    ax.bar(x - w/2, pivot.iloc[:, 0], w, label=pivot.columns[0], color="#9db4c6")
    ax.bar(x + w/2, pivot.iloc[:, 1], w, label=pivot.columns[1], color="#2f6b9a")
    ax.set_title(title); ax.set_xticks(x); ax.set_xticklabels(pivot.index); ax.legend()
plt.tight_layout(); plt.savefig(FIG/"06_local_cer_wer_by_lang.png"); plt.show()
print("무엇: 직접 측정한 언어별 오류율입니다. 그래서 뜻: 7개 언어 모두 turbo의 평균 CER가 낮지만, 차이가 확실한지는 신뢰성 절의 구간으로 봅니다. 주의: 언어당 5개(한국어 8개)라 하나의 어려운 샘플이 평균을 크게 흔듭니다.")
```

</details>

### 4.2 샘플별 분포와 가장 어려웠던 샘플 5개

![샘플 길이별 CER와 RTF 산점도](figures/07_local_scatter.png)

- **무엇**: 점 하나가 샘플 하나입니다. 빨간 선 아래(RTF 1.0 미만)는 실시간보다 빠릅니다.
- **뜻**: 오류는 샘플 길이만으로 설명되지 않습니다.
- **주의**: Whisper 2종만 그렸습니다.

<details><summary>코드</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
for ax, col, title in [(axes[0], "cer", "샘플별 CER 분포"), (axes[1], "rtf", "샘플별 RTF (1.0 미만 = 실시간보다 빠름)")]:
    for model, c in [("small", "#9db4c6"), ("large-v3-turbo", "#2f6b9a")]:
        d = samples[samples.model == model]
        ax.scatter(d.duration_s, d[col] * (100 if col == "cer" else 1), s=60, color=c, label=model, alpha=0.85)
    ax.set_xlabel("샘플 길이 (초)"); ax.set_title(title)
axes[0].set_ylabel("CER (%)"); axes[1].set_ylabel("RTF"); axes[1].axhline(1.0, color="red", linestyle="--", label="실시간 경계 (RTF 1.0)")
for ax in axes: ax.legend()  # 빨간 선까지 범례에 넣으려면 선을 그린 뒤에 부릅니다.
plt.tight_layout(); plt.savefig(FIG/"07_local_scatter.png"); plt.show()
top5 = samples.sort_values("cer", ascending=False).head(5)
print("정규화 CER가 가장 높은 샘플 5개 (cer_raw: 구두점·대소문자를 그대로 둔 이전 방식):")
print(top5[["lang", "model", "file", "duration_s", "cer", "cer_raw", "wer", "rtf"]].to_string(index=False))
print("무엇: 오류는 샘플 길이만으로 설명되지 않습니다. 그래서 뜻: 정답과 비교하면 비슷하게 들리는 말(ja_03, fr_03)과 고유명사(ja_02의 도시·언어 이름, pt_02의 사람 이름)를 잘못 적었습니다. 주의: 점 하나가 샘플 하나입니다. cer 열은 구두점을 뺀 값이고 숫자 표기 차이는 오류로 셉니다.")
```

</details>

| 언어 | 모델 | 파일 | CER | 구두점 포함 CER | 정답과 비교해 본 것 |
| --- | --- | --- | ---: | ---: | --- |
| 일본어 | small | ja_02.wav | 26.76% | 32.39% | 고유명사(도시·언어 이름)를 잘못 적음 |
| 일본어 | small | ja_03.wav | 25.00% | 30.36% | 비슷하게 들리는 다른 말로 적음 |
| 프랑스어 | small | fr_03.wav | 18.33% | 20.00% | 비슷하게 들리는 다른 단어로 적음 |
| 프랑스어 | large-v3-turbo | fr_03.wav | 15.83% | 19.17% | 비슷하게 들리는 다른 단어로 적음 |
| 포르투갈어 | small | pt_02.wav | 13.89% | 18.06% | 사람 이름을 잘못 적음 |

### 4.3 공개 벤치마크와 직접 측정 비교 (한국어 CER)

| 모델 | 공개 FLEURS | 직접 측정 8개 |
| --- | ---: | ---: |
| Cohere 2.0 | 2.28% | 2.03% |
| Cohere Nano | 2.67% | 2.34% |
| Qwen3-ASR 1.7B | 2.67% | 2.03% |
| Whisper large-v3-turbo | 2.68% | 3.31% |
| Whisper large-v3 | 2.69% | 2.02% |
| Qwen3-ASR 0.6B | 3.28% | 3.38% |

![한국어 공개 CER와 직접 측정 CER](figures/08_public_vs_local.png)

- **무엇**: 6개 모델의 공개 값과 직접 측정 값 차이는 최대 0.67%p입니다. Whisper small은 공개 표에 없어 뺐습니다.
- **뜻**: 직접 측정 8개로는 공개 벤치마크의 순서를 뒤집거나 확정하지 않습니다.
- **주의**: 표본 수(8개 대 수백 개)가 다르고, 정규화 규칙이 같은지는 확인하지 못했습니다.

<details><summary>코드</summary>

```python
# 공개 표의 모델명과 직접 측정 모델명을 짝짓습니다 (whisper-small은 공개 표에 없어 비교에서 뺍니다).
name_map = {"large-v3-turbo": "whisper-large-v3-turbo"}  # 나머지 모델은 이름이 같습니다.
loc = all_res[all_res.lang == "ko"].groupby("model")["cer"].mean() * 100
loc = loc.drop("small").rename(name_map)
cmp = pd.DataFrame({"공개 FLEURS CER (%)": fl.set_index("model")["ko"].loc[loc.index],
                    "직접 측정 CER (%)": loc}).sort_values("공개 FLEURS CER (%)")
fig, ax = plt.subplots(figsize=(11.5, 4.6))
x = np.arange(len(cmp)); w = 0.38
ax.bar(x - w/2, cmp.iloc[:, 0], w, label="공개 벤치마크", color="#9db4c6")
ax.bar(x + w/2, cmp.iloc[:, 1], w, label="직접 측정 (한국어 8개)", color="#d97706")
ax.set_xticks(x); ax.set_xticklabels(cmp.index, fontsize=8); ax.set_ylabel("CER (%)"); ax.legend()
ax.set_title("공개 벤치마크 vs 직접 측정 (한국어 CER)")
for bars in ax.containers: ax.bar_label(bars, fmt="%.2f%%", padding=2, fontsize=8)
ax.set_ylim(0, cmp.values.max() * 1.3)
plt.tight_layout(); plt.savefig(FIG/"08_public_vs_local.png"); plt.show()
print(cmp.round(2).to_string())
print("whisper-small은 공개 FLEURS 표에 없어 비교에서 제외했습니다.")
gap = (cmp.iloc[:, 1] - cmp.iloc[:, 0]).abs().max()
print(f"무엇: 6개 모델의 공개 값과 직접 측정 값 차이는 최대 {gap:.2f}%p입니다. 그래서 뜻: 직접 측정 8개로는 공개 벤치마크의 순서를 뒤집거나 확정하지 않습니다. 주의: 표본 크기(8개 대 수백 개)가 다르고 정규화 규칙이 같은지 확인하지 못했습니다.")
```

</details>

### 4.4 채점 방식이 결론을 바꿉니다

이전 정리는 공백만 지운 CER를 썼습니다. 정답에는 구두점이 거의 없어, 구두점을 잘 찍는 모델일수록 손해를 봤습니다. 아래는 같은 인식 결과를 두 방식으로 채점한 값입니다(구두점 포함 → 정규화).

| 모델 | 3개 언어 18개 | 한국어 8개 | 일본어 5개 |
| --- | ---: | ---: | ---: |
| Cohere 2.0 | 7.17% → **2.44%** | 5.80% → **2.03%** | 10.44% → **3.93%** |
| Qwen3-ASR 1.7B | 7.55% → **3.05%** | 6.09% → **2.03%** | 11.46% → **6.26%** |
| Whisper large-v3 | 5.60% → **3.29%** | 4.91% → **2.02%** | 6.52% → **6.52%** |
| Cohere Nano | 8.57% → **3.61%** | 6.87% → **2.34%** | 13.18% → **7.54%** |
| Whisper large-v3-turbo | 6.65% → **3.86%** | 7.00% → **3.31%** | 6.70% → **6.26%** |
| Qwen3-ASR 0.6B | 9.02% → **4.82%** | 7.15% → **3.38%** | 15.24% → **10.23%** |
| Whisper small | 10.19% → **6.47%** | 7.33% → **3.89%** | 18.95% → **14.61%** |

![구두점 포함 CER와 정규화 CER 비교](figures/16_cer_normalization.png)

- **무엇**: 채점 방식에 따라 수치와 순서가 달라집니다.
- **뜻**: 구두점 포함으로는 large-v3가 18개 평균에서 가장 낮게 보였지만, 정규화하면 Cohere 2.0이 가장 낮습니다.
- **주의**: 순서가 바뀐 것이 우열이 확실하다는 뜻은 아닙니다(6절의 구간).

<details><summary>코드</summary>

```python
# 같은 인식 결과를 두 방식으로 채점합니다. cer_raw는 구두점·대소문자를 그대로 둔 이전 방식입니다.
order = ["cohere-transcribe-2.0", "qwen3-asr-1.7b", "whisper-large-v3", "cohere-transcribe-2.0-nano",
         "large-v3-turbo", "qwen3-asr-0.6b", "small"]
core18 = all_res[all_res.lang.isin(["ko", "en", "ja"])]
panels = [(core18, "한국어·영어·일본어 18개"), (core18[core18.lang == "ko"], "한국어 8개"), (core18[core18.lang == "ja"], "일본어 5개")]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
y = np.arange(len(order))
for ax, (sub, title) in zip(axes, panels):
    scores = sub.groupby("model")[["cer_raw", "cer"]].mean().loc[order] * 100
    ax.barh(y - 0.2, scores.cer_raw, 0.4, label="구두점 포함 (이전 방식)", color="#cbd5e1")
    ax.barh(y + 0.2, scores.cer, 0.4, label="정규화 (현재)", color="#2f6b9a")
    for i, (before, after) in enumerate(zip(scores.cer_raw, scores.cer)):
        ax.text(before, i - 0.2, f" {before:.2f}", va="center", fontsize=8)
        ax.text(after, i + 0.2, f" {after:.2f}", va="center", fontsize=8, fontweight="bold")
    ax.set_title(f"CER (%) — {title}"); ax.set_xlim(0, scores.values.max() * 1.2)
axes[0].set_yticks(y); axes[0].set_yticklabels(order); axes[0].invert_yaxis()  # y축을 함께 쓰므로 한 번만 뒤집습니다.
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(FIG/"16_cer_normalization.png"); plt.show()
for sub, title in panels:
    print(title); print((sub.groupby("model")[["cer_raw", "cer"]].mean().loc[order] * 100).round(2).to_string())
print("무엇: 같은 인식 결과도 채점 방식에 따라 수치와 순서가 달라집니다. 그래서 뜻: 구두점 포함으로는 large-v3가 18개 평균에서 가장 낮게(5.60%) 보였지만, 정규화하면 Cohere 2.0(2.44%)이 가장 낮습니다. 일본어 Nano와 turbo는 13.18% 대 6.70%에서 7.54% 대 6.26%로 좁아집니다. 주의: 순서가 바뀐 것이 우열이 확실하다는 뜻은 아닙니다(신뢰성 절의 구간). 숫자 표기 차이는 여전히 오류로 셉니다.")
```

</details>

### 4.5 로컬 4종 — 한국어·영어·일본어

| 언어 | 모델 | CER ↓ | RTF ↓ |
| --- | --- | ---: | ---: |
| 한국어 (n=8) | Cohere Nano | 2.34% | 0.114 |
| 한국어 (n=8) | Whisper large-v3-turbo | 3.31% | 0.345 |
| 한국어 (n=8) | Qwen3-ASR 0.6B | 3.38% | 0.699 |
| 한국어 (n=8) | Whisper small | 3.89% | 0.121 |
| 영어 (n=5) | Cohere Nano | 1.72% | 0.122 |
| 영어 (n=5) | Qwen3-ASR 0.6B | 1.72% | 0.583 |
| 영어 (n=5) | Whisper large-v3-turbo | 2.35% | 0.481 |
| 영어 (n=5) | Whisper small | 2.47% | 0.153 |
| 일본어 (n=5) | Whisper large-v3-turbo | 6.26% | 0.303 |
| 일본어 (n=5) | Cohere Nano | 7.54% | 0.118 |
| 일본어 (n=5) | Qwen3-ASR 0.6B | 10.23% | 0.505 |
| 일본어 (n=5) | Whisper small | 14.61% | 0.115 |

RTF는 음성 1초를 전사하는 데 걸리는 시간(초)입니다. 1.0보다 작으면 실시간보다 빠릅니다.

![로컬 4종의 언어별 CER와 CPU RTF](figures/13_cohere_qwen_local.png)

- **무엇**: 직접 측정한 4개 모델의 언어별 CER와 CPU RTF입니다.
- **뜻**: 18개 평균 CER는 Nano 3.61%, turbo 3.86%로 비슷합니다. 한국어는 Nano, 일본어는 turbo가 낮게 나왔지만 두 차이 모두 구간이 0을 포함합니다(6절). CPU에서는 Nano의 평균 RTF가 가장 낮고 small이 거의 같습니다.
- **주의**: Cohere·Qwen은 float32, Whisper는 int8이라 조건이 다릅니다. 표본은 5~8개입니다.

<details><summary>코드</summary>

```python
local_models = ["cohere-transcribe-2.0-nano", "large-v3-turbo", "qwen3-asr-0.6b", "small"]
sub3 = all_res[all_res.model.isin(local_models) & all_res.lang.isin(["ko", "en", "ja"])]
print("로컬 4종 × 공통 18개:", len(sub3), "건")
print(sub3.groupby(["lang", "model"])[["cer", "rtf"]].mean().round(4).to_string())
print("18개 평균:"); print(sub3.groupby("model")[["cer", "rtf"]].mean().round(4).to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, col, title in [(axes[0], "cer", "언어별 평균 정규화 CER (%) — 낮을수록 좋음"),
                       (axes[1], "rtf", "같은 샘플 평균 RTF — 낮을수록 빠름 (CPU)")]:
    piv = sub3.pivot_table(index="lang", columns="model", values=col, aggfunc="mean") * (100 if col == "cer" else 1)
    x = np.arange(len(piv)); w = 0.2
    for k, model in enumerate(piv.columns):
        ax.bar(x + (k - 1.5) * w, piv[model], w, label=model, alpha=0.9)
    ax.set_title(title); ax.set_xticks(x); ax.set_xticklabels(piv.index)
    ax.set_ylim(0, piv.values.max() * 1.35); ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig(FIG/"13_cohere_qwen_local.png"); plt.show()
rtf_lang = sub3.pivot_table(index="lang", columns="model", values="rtf", aggfunc="mean")
ratio = rtf_lang["large-v3-turbo"] / rtf_lang["cohere-transcribe-2.0-nano"]
print(f"언어별 turbo RTF는 Nano의 {ratio.min():.1f}~{ratio.max():.1f}배입니다.")
print("무엇: 직접 측정한 4개 모델의 언어별 CER와 CPU RTF입니다. 그래서 뜻: 18개 평균 CER는 Nano 3.61%, turbo 3.86%로 비슷합니다. 한국어는 Nano(2.34% 대 3.31%), 일본어는 turbo(6.26% 대 7.54%)가 낮게 나왔지만 두 차이 모두 구간이 0을 포함합니다(신뢰성 절). CPU에서는 Nano의 평균 RTF가 가장 낮고 small이 거의 같습니다. 주의: Cohere·Qwen은 float32라 정밀도 조건이 다르고, 표본은 5~8개입니다.")
```

</details>

---

## 5. 파이프라인도 속도에 영향을 줄 수 있다

파이프라인(전사 전후의 처리 순서)은 음성 전체를 한 번에 넣지 않고, 무음을 걷어낸 뒤 25초 이하 청크(조각)로 나눕니다.

### 5.1 무음 제거 — 가정에 따른 예시

![가정에 따른 600초 발화 구간 예시](figures/09_vad_simulation.png)

- **무엇**: 발화 4~12초, 무음 2~10초라고 **임의로 가정한** 600초 예시입니다. 이 가정에서는 발화가 346초(58%), 발화 구간이 44개입니다.
- **뜻**: 무음을 빼면 전사할 음성 길이가 줄어듭니다. VAD를 파이프라인에 넣을 이유가 됩니다.
- **주의**: 58%는 실측 근거가 아닙니다. 실제 음성의 무음 비율과 VAD 정확도는 아직 재지 않았습니다.

<details><summary>코드</summary>

```python
# 발화 4~12초, 무음 2~10초는 임의 가정입니다. 실측값이 아닙니다.
rng = np.random.default_rng(42)
t, segments = 0.0, []
while t < 600:
    speech = rng.uniform(4, 12); gap = rng.uniform(2, 10)
    segments.append((round(t, 1), round(min(t + speech, 600), 1))); t += speech + gap
speech_total = sum(e - s for s, e in segments)
fig, ax = plt.subplots(figsize=(12, 2.6))
ax.broken_barh([(s, e - s) for s, e in segments], (0, 1), color="#2f6b9a")
ax.set_xlim(0, 600); ax.set_xlabel("음성 시간 (초)"); ax.set_yticks([])
ax.set_title(f"가정 예시(발화 4~12초, 무음 2~10초): 600초 중 발화 {speech_total:.0f}초 ({speech_total/6:.0f}%), 무음 {600-speech_total:.0f}초")
plt.tight_layout(); plt.savefig(FIG/"09_vad_simulation.png"); plt.show()
print(f"가정에 따른 예시: 발화 구간만 전사하면 음성 길이가 {speech_total/600:.0%}로 줄고, 발화 구간은 {len(segments)}개입니다.")
print("무엇: 무음을 빼면 전사할 음성 길이가 줄어듭니다. 그래서 뜻: VAD를 파이프라인에 넣을 이유가 됩니다. 주의: 가정에 따른 예시이며 실측 근거가 아닙니다. 실제 음성의 무음 비율과 VAD 정확도는 따로 재야 합니다.")
```

</details>

### 5.2 실행 구현에 따른 속도 (Earshot 7단계)

| 단계 | 25초 클립 전사 시간 |
| --- | ---: |
| 1. 첫 버전 (블록 64, traced 디코더) | 2.9초 |
| 2. ORT fused 디코더 | 1.1초 |
| 3. 블록 32 + 커스텀 디코더 | 0.7~1.0초 (차트는 중간값 0.85초) |
| 4. + fp16 인코더 | 0.5초 |
| 5. + 빠른 특징 추출 | 0.37초 |
| 6. + CTC 타임스탬프 | 0.31초 |
| 7. 최종 기본값 | **0.29초** |

![Earshot 최적화 단계별 전사 시간](figures/10_earshot_speed.png)

- **무엇**: Cohere Transcribe 2.0 Nano 한 모델의 구현을 바꿔 가며 잰 시간입니다(M4, Chrome WebGPU, 다운로드 q4 286MB).
- **뜻**: 처음과 끝이 10배 차이입니다. 모델 성능과 실행 구현을 따로 평가해야 합니다.
- **주의**: Earshot 저장소의 공개 값이며 직접 재지 않았고 `data/`에도 없습니다. 이번에 원문을 다시 확인하지 못했습니다. WASM(WebGPU가 없을 때 쓰는 방식) 속도는 이 표에 없습니다.

<details><summary>코드</summary>

```python
# 값의 출처: Earshot 저장소의 최적화 단계 표(M4, Chrome WebGPU, 25초 클립). data/에는 없습니다.
# "블록 32 + 커스텀 디코더" 단계는 0.7~1.0초 구간이라 중간값 0.85초로 그립니다.
stages = ["첫 버전\n(블록 64, traced 디코더)", "ORT fused 디코더", "블록 32 + 커스텀 디코더",
          "+ fp16 인코더", "+ 빠른 특징 추출", "+ CTC 타임스탬프", "최종 기본값"]
seconds = [2.9, 1.1, 0.85, 0.5, 0.37, 0.31, 0.29]
fig, ax = plt.subplots(figsize=(11, 4.4))
ax.bar(stages, seconds, color=["#9db4c6"] * 5 + ["#4a7ca5", "#d97706"])
labels = [f"{v}초" for v in seconds]; labels[2] = "0.7~1.0초\n(중간값 0.85)"
for i, v in enumerate(seconds): ax.text(i, v + 0.06, labels[i], ha="center", fontweight="bold")
ax.set_ylim(0, 3.2)
ax.set_ylabel("25초 클립 전사 시간 (초, M4 Chrome WebGPU)"); ax.set_title("Earshot: 최적화 단계별 속도 (다운로드 q4 286MB)")
plt.xticks(fontsize=8); plt.tight_layout(); plt.savefig(FIG/"10_earshot_speed.png"); plt.show()
print("무엇: Cohere Transcribe 2.0 Nano 한 모델도 구현에 따라 10배 차이가 납니다. 그래서 뜻: 모델 성능과 실행 구현을 따로 평가해야 합니다. 주의: M4 기준 외부 공개 값이며 직접 재지 않았습니다. 0.85초는 0.7~1.0초의 중간값입니다. WASM 폴백 속도는 이 표에 없습니다.")
```

</details>

---

## 6. 신뢰성 — 차이가 확실한지 본다

- 표본 크기를 숨기지 않습니다(언어당 5개, 한국어 8개).
- 같은 샘플에 두 모델을 모두 돌립니다.
- 차이의 95% 신뢰구간(값이 있을 법한 범위)을 부트스트랩(표본을 여러 번 다시 뽑기, seed 7, 2,000회)으로 구합니다.
- 구간이 0을 포함하면 우위를 단정하지 않습니다.
- 공개 지표와 직접 측정을 섞지 않습니다.

Whisper 2종의 언어별 차이입니다.

| 언어 | turbo | small | 차이(turbo − small) | 95% 신뢰구간 |
| --- | ---: | ---: | ---: | --- |
| 독일어 | 0.27% | 2.50% | -2.23p | [-3.97, -0.49] |
| 영어 | 2.35% | 2.47% | -0.12p | [-1.24, +1.26] |
| 스페인어 | 0.37% | 0.87% | -0.50p | [-1.51, +0.00] |
| 프랑스어 | 6.94% | 9.85% | -2.91p | [-4.40, -1.39] |
| 일본어 | 6.26% | 14.61% | -8.35p | [-14.22, -2.63] |
| 한국어 | 3.31% | 3.89% | -0.58p | [-2.18, +1.03] |
| 포르투갈어 | 4.68% | 6.70% | -2.02p | [-4.57, -0.28] |

결정에 쓰는 모델 쌍입니다. 차이는 앞 모델 CER에서 뒤 모델 CER를 뺀 값입니다.

| 쌍 | 표본 | 차이 | 95% 신뢰구간 | 판정 |
| --- | ---: | ---: | --- | --- |
| 한국어 Nano - turbo | 8 | -0.97p | [-2.28, +0.00] | 0 포함(단정 안 함) |
| 일본어 Nano - turbo | 5 | +1.28p | [+0.00, +2.71] | 0 포함(단정 안 함) |
| 18개 Nano - turbo | 18 | -0.25p | [-1.17, +0.56] | 0 포함(단정 안 함) |
| 18개 Nano - Qwen 0.6B | 18 | -1.21p | [-2.97, +0.35] | 0 포함(단정 안 함) |
| 한국어 2.0 - large-v3 | 8 | +0.02p | [-0.94, +0.99] | 0 포함(단정 안 함) |
| 일본어 2.0 - large-v3 | 5 | -2.59p | [-7.25, +1.43] | 0 포함(단정 안 함) |
| 18개 2.0 - large-v3 | 18 | -0.85p | [-2.34, +0.40] | 0 포함(단정 안 함) |
| 18개 2.0 - Qwen 1.7B | 18 | -0.61p | [-1.50, +0.04] | 0 포함(단정 안 함) |
| 18개 2.0 - Nano | 18 | -1.17p | [-2.84, -0.07] | 0을 벗어남 |

![CER 차이의 95% 신뢰구간](figures/11_paired_ci.png)

- **무엇**: 모델 CER 차이와 불확실성입니다. 0보다 왼쪽이면 앞 모델이 낮습니다.
- **뜻**: turbo와 small은 독일어·프랑스어·일본어·포르투갈어에서 구간이 0을 벗어납니다. 결정에 쓰는 쌍에서는 **Cohere 2.0 대 Nano(18개)만** 0을 벗어납니다. 다만 숫자 표기를 맞추면 0에 닿으므로 이 쌍은 우열을 단정하지 않습니다(4절의 숫자 표기 민감도).
- **주의**: 표본이 작아 구간이 넓습니다. 구간 끝이 0인 쌍은 0을 포함한 것으로 봅니다.

<details><summary>코드</summary>

```python
rng = np.random.default_rng(7)
def paired_bootstrap_ci(a, b, n_boot=2000):
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        diffs.append(np.mean(b[idx] - a[idx]))
    return np.percentile(diffs, [2.5, 97.5]), np.mean(b - a)

def draw_ci(ax, results, title, xlabel):
    y = np.arange(len(results))
    ax.errorbar([r[1] for r in results], y, xerr=[[r[1] - r[2] for r in results], [r[3] - r[1] for r in results]],
                fmt="o", color="#2f6b9a", capsize=4)
    ax.axvline(0, color="red", linestyle="--"); ax.set_yticks(y); ax.set_yticklabels([f"{r[0]} (n={r[4]})" for r in results])
    ax.set_title(title); ax.set_xlabel(xlabel); ax.invert_yaxis()

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
results = []
for lang, sub in samples.groupby("lang"):
    a = sub[sub.model == "small"].sort_values("file")["cer"].values
    b = sub[sub.model == "large-v3-turbo"].sort_values("file")["cer"].values
    if len(a) == len(b) and len(a) >= 3:
        (lo, hi), mean_diff = paired_bootstrap_ci(a, b)
        results.append((lang, mean_diff * 100, lo * 100, hi * 100, len(a)))
        print(f"{lang} (n={len(a)}): turbo - small = {mean_diff*100:+.2f}%p, 95% CI [{lo*100:+.2f}, {hi*100:+.2f}]%p")
# 결정에 쓰는 모델 쌍입니다. 차이 = 앞 모델 CER - 뒤 모델 CER이라, 0보다 작으면 앞 모델이 낮습니다.
def cer_by_file(model, langs):
    d = all_res[(all_res.model == model) & all_res.lang.isin(langs)]
    return d.sort_values("file")["cer"].values

NANO, C2, core = "cohere-transcribe-2.0-nano", "cohere-transcribe-2.0", ["ko", "en", "ja"]
pairs = [("한국어 Nano - turbo", NANO, "large-v3-turbo", ["ko"]),
         ("일본어 Nano - turbo", NANO, "large-v3-turbo", ["ja"]),
         ("18개 Nano - turbo", NANO, "large-v3-turbo", core),
         ("18개 Nano - Qwen 0.6B", NANO, "qwen3-asr-0.6b", core),
         ("한국어 2.0 - large-v3", C2, "whisper-large-v3", ["ko"]),
         ("일본어 2.0 - large-v3", C2, "whisper-large-v3", ["ja"]),
         ("18개 2.0 - large-v3", C2, "whisper-large-v3", core),
         ("18개 2.0 - Qwen 1.7B", C2, "qwen3-asr-1.7b", core),
         ("18개 2.0 - Nano", C2, NANO, core)]
pair_results = []
for label, first, second, langs in pairs:
    (lo, hi), mean_diff = paired_bootstrap_ci(cer_by_file(second, langs), cer_by_file(first, langs))
    n = len(cer_by_file(first, langs))
    pair_results.append((label, mean_diff * 100, lo * 100, hi * 100, n))
    verdict = "0 포함(단정 안 함)" if lo <= 0 <= hi else "0을 벗어남"
    print(f"{label} (n={n}): {mean_diff*100:+.2f}%p, 95% CI [{lo*100:+.2f}, {hi*100:+.2f}]%p, {verdict}")
draw_ci(axes[0], results, "언어별 turbo - small (95% 신뢰구간)", "CER 차이 (%p) — 0보다 작으면 turbo가 낮음")
draw_ci(axes[1], pair_results, "결정에 쓰는 쌍 (95% 신뢰구간)", "CER 차이 (%p) — 0보다 작으면 앞 모델이 낮음")
plt.tight_layout(); plt.savefig(FIG/"11_paired_ci.png"); plt.show()
clear = lambda rows: ", ".join(r[0] for r in rows if not r[2] <= 0 <= r[3]) or "없음"
print("turbo - small에서 구간이 0을 벗어난 언어:", clear(results))
print("결정에 쓰는 쌍에서 구간이 0을 벗어난 것:", clear(pair_results))
print("무엇: 모델 CER 차이와 불확실성입니다. 그래서 뜻: 구간이 0을 포함하면 우위를 단정하지 않습니다. 주의: 표본이 작아 구간이 넓고, 0을 벗어난 쌍도 다른 표본에서는 달라질 수 있습니다.")
```

</details>

---

## 7. 가중 점수로 확인한 순위

한 점수만으로 고르면 위험해서, 다섯 가지 가중치로 비교했습니다. `data/models.csv`의 **공개 지표만** 쓰며, 직접 측정 결과는 넣지 않습니다. 한국어 지표가 있는 7개 모델이 대상입니다.

### 7.1 가중치 5종

| 항목 | 브라우저 우선 | 정확도 우선 | 경량 우선 | 타임스탬프 우선 | 균형 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 한국어 CER | 0.30 | 0.50 | 0.25 | 0.25 | 0.30 |
| 14개 언어 평균 | 0.15 | 0.35 | 0.10 | 0.15 | 0.20 |
| 브라우저 실행 | 0.25 | 0.05 | 0.20 | 0.15 | 0.20 |
| 타임스탬프 | 0.10 | 0.05 | 0.05 | 0.35 | 0.15 |
| 크기(작을수록 좋음) | 0.20 | 0.05 | 0.40 | 0.10 | 0.15 |

### 7.2 점수 규칙과 정규화

- CER·평균·크기는 7개 모델 안에서 0~1로 바꿉니다(정규화). 가장 좋은 값이 1, 가장 나쁜 값이 0에 가깝습니다.
  - `점수 = 1 − (값 − 최솟값) / (최댓값 − 최솟값 + 1e-9)`
- 브라우저 실행: 경로 문자열에 `Transformers.js`나 `ONNX (local`이 있으면 2점, `community`가 있으면 1.5점, 그 밖은 0.5점. 2로 나눠 씁니다.
- 타임스탬프: `native`면 2점, 그 밖은 1점. 2로 나눠 씁니다.

### 7.3 결과

| 모델 | 브라우저 우선 | 정확도 우선 | 경량 우선 | 타임스탬프 우선 | 균형 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cohere Nano | **0.834** | 0.797 | **0.868** | **0.872** | **0.838** |
| Cohere 2.0 | 0.738 | **0.938** | 0.550 | 0.863 | 0.800 |
| Whisper large-v3-turbo | 0.801 | 0.768 | 0.806 | 0.710 | 0.777 |
| Whisper large-v3 | 0.699 | 0.714 | 0.622 | 0.653 | 0.693 |
| Qwen3-ASR 1.7B | 0.472 | 0.619 | 0.422 | 0.509 | 0.500 |
| Qwen3-ASR 0.6B | 0.520 | 0.275 | 0.623 | 0.462 | 0.462 |
| Cohere 03-2026 | 0.240 | 0.299 | 0.184 | 0.332 | 0.285 |

![가중치 시나리오별 점수 히트맵](figures/12_weight_scenarios.png)

- **무엇**: 가중치별 점수입니다(0~1, 높을수록 좋음).
- **뜻**: 5개 중 4개(브라우저·경량·타임스탬프·균형)에서 Nano가 1위입니다. 정확도 우선에서는 Cohere 2.0(0.938)이 Nano(0.797)를 앞섭니다.
- **주의**: 규칙상 Whisper large-v3의 `ONNX (local/browser)`도 공식 경로처럼 2점입니다. 타임스탬프 2점은 `native`만이라, 타임스탬프가 있는 03-2026도 1점입니다.

<details><summary>코드</summary>

```python
def browser_score(p):
    return 2.0 if ("Transformers.js" in str(p) or "ONNX (local" in str(p)) else (1.5 if "community" in str(p).lower() else 0.5)
def ts_score(t):
    return 2.0 if str(t) == "native" else 1.0
sc = df.dropna(subset=["fleurs_ko_cer_pct"]).copy()
sc["browser"] = sc.browser_path.map(browser_score); sc["ts"] = sc.word_timestamps.map(ts_score)
for col in ["fleurs_ko_cer_pct", "fleurs14_avg_cer_ko_wer_pct", "params_m"]:
    sc[col + "_n"] = 1 - (sc[col] - sc[col].min()) / (sc[col].max() - sc[col].min() + 1e-9)
sc["browser_n"] = sc.browser / 2.0; sc["ts_n"] = sc.ts / 2.0
scenarios = {
    "브라우저 우선": {"fleurs_ko_cer_pct_n": .30, "fleurs14_avg_cer_ko_wer_pct_n": .15, "browser_n": .25, "ts_n": .10, "params_m_n": .20},
    "정확도 우선": {"fleurs_ko_cer_pct_n": .50, "fleurs14_avg_cer_ko_wer_pct_n": .35, "browser_n": .05, "ts_n": .05, "params_m_n": .05},
    "경량 우선": {"fleurs_ko_cer_pct_n": .25, "fleurs14_avg_cer_ko_wer_pct_n": .10, "browser_n": .20, "ts_n": .05, "params_m_n": .40},
    "타임스탬프 우선": {"fleurs_ko_cer_pct_n": .25, "fleurs14_avg_cer_ko_wer_pct_n": .15, "browser_n": .15, "ts_n": .35, "params_m_n": .10},
    "균형": {"fleurs_ko_cer_pct_n": .30, "fleurs14_avg_cer_ko_wer_pct_n": .20, "browser_n": .20, "ts_n": .15, "params_m_n": .15},
}
score_df = pd.DataFrame(index=sc.model_id.str.split("/").str[-1])
for label, w in scenarios.items():
    score_df[label] = [sum(row[k] * v for k, v in w.items()) for _, row in sc.iterrows()]
fig, ax = plt.subplots(figsize=(11, 5))
ax.imshow(score_df.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(score_df.columns))); ax.set_xticklabels(score_df.columns)
ax.set_yticks(range(len(score_df))); ax.set_yticklabels(score_df.index)
for i in range(score_df.shape[0]):
    for j in range(score_df.shape[1]): ax.text(j, i, f"{score_df.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if score_df.values[i, j] > 0.6 else "black")
ax.set_title("가중치 시나리오별 점수 (공개 벤치마크 기준, 0~1)")
plt.tight_layout(); plt.savefig(FIG/"12_weight_scenarios.png"); plt.show()
print(score_df.round(3).to_string())
print("무엇: 5개 가중치 중 4개(브라우저·경량·타임스탬프·균형)에서 Nano가 1위입니다. 그래서 뜻: 정확도 우선에서는 Cohere 2.0(0.938)이 Nano(0.797)를 앞섭니다. 주의: data/models.csv의 공개 지표만 쓴 점수입니다. whisper-large-v3의 'ONNX (local/browser)'도 2점이고, 타임스탬프 2점은 'native'만입니다.")
```

</details>

점수를 매긴 7개 모델 목록을 `data/shortlist_browser_first.csv`에 저장하는 코드입니다.

<details><summary>코드</summary>

```python
out = pd.DataFrame({
    "model_id": sc.model_id, "license_hf": sc.license_hf, "created": sc.created,
    "params_m": sc.params_m, "fleurs_ko_cer_pct": sc.fleurs_ko_cer_pct,
    "fleurs14_avg_cer_ko_wer_pct": sc.fleurs14_avg_cer_ko_wer_pct, "browser_path": sc.browser_path})
out.to_csv("../data/shortlist_browser_first.csv", index=False)
print("shortlist -> ../data/shortlist_browser_first.csv"); print(out.to_string(index=False))
```

</details>

---

## 8. 클라우드 후보 — 별도 시험 기록

이 절의 모델은 크기가 크거나(Cohere 2.0, large-v3) 브라우저 실행 경로를 확인하지 못해(Qwen 1.7B) 로컬 선정에서 뺀 별도 후보이며 시험 결과만 남깁니다. Cohere 2.0은 커뮤니티 브라우저 ONNX가 있지만 다운로드가 약 1,270MB입니다. 로컬 후보는 Nano, turbo, Qwen 0.6B입니다. whisper-small은 직접 측정에 넣은 경량 폴백(대신 쓰는 예비 모델) 후보입니다. 클라우드 후보는 약 1.5B 이상 모델입니다.

### 8.1 클라우드 조사표

출처: `data/cloud_candidates.csv`

구세대 Cohere 03-2026을 빼면, Cohere 2.0과 같은 조건을 만족하는 것은 Qwen3-ASR-1.7B와 Whisper large-v3뿐입니다. 같은 회사의 구세대 모델 Cohere Transcribe 03-2026은 2.0으로 대체되어 뺍니다(`data/models.csv`, 공개 한국어 CER 3.78%, 2.0은 2.28%).

| 모델 | 크기 | 라이선스 | 언어 수 | 한국어 공식 | 판정 |
| --- | ---: | --- | --- | --- | --- |
| Cohere Transcribe 2.0 | 2,150M | Apache-2.0 | 14 | 예 | 별도 후보 (시험만, 선정 안 함). 직접 측정 완료 |
| Qwen3-ASR 1.7B | 1,700M | Apache-2.0 | 30 | 예 | 별도 후보 (시험만, 선정 안 함). 직접 측정 완료 |
| Whisper large-v3 | 1,550M | Apache-2.0 | 99 | 예 | 별도 후보 (시험만, 선정 안 함). 직접 측정 완료 |
| Phi-4-multimodal | 4,300M | MIT | 여러 언어 | 예 | 보류(미측정). 전용 ASR이 아님 |
| Voxtral Small 24B | 24,000M | Apache-2.0 | 8 | 아니오 | 제외 (한국어 공식 미지원) |
| Nemotron 3.5 Transcribe 30B | 30,000M | OpenMDW-1.1 | 40 | 예 | 제외 (라이선스) |
| Qwen2-Audio 7B | 7,000M | Apache-2.0 | 1 | 아니오 | 제외 (한국어 미지원) |
| GLM-ASR-Nano | 미확인 | MIT | 2 | 아니오 | 제외 (한국어 미지원) |
| Fun-ASR-MLT-Nano | 미확인 | 미확인 | 미확인 | 미확인 | 보류 (401) |
| Musci-ASR | 미확인 | 미확인 | 미확인 | 미확인 | 보류 (401). Cohere 표에 영어 9-set 5.70% 기록 |

### 8.2 직접 측정 — 한국어·영어·일본어 18개

Cohere 2.0과 Qwen 1.7B는 transformers float32, Whisper large-v3는 faster-whisper int8입니다. CER는 정규화 값입니다. 클라우드 서버가 아니라 이 PC의 CPU에서 잰 값입니다.

| 언어 | Cohere 2.0 (CER / RTF) | Whisper large-v3 (CER / RTF) | Qwen3-ASR 1.7B (CER / RTF) |
| --- | --- | --- | --- |
| 한국어 (n=8) | 2.03% / 0.295 | 2.02% / 0.529 | 2.03% / 1.659 |
| 영어 (n=5) | 1.59% / 0.312 | 2.09% / 0.683 | 1.46% / 1.380 |
| 일본어 (n=5) | 3.93% / 0.288 | 6.52% / 0.505 | 6.26% / 1.189 |
| **전체 평균(18개)** | **2.44% / 0.298** | **3.29% / 0.565** | **3.05% / 1.451** |

![클라우드 후보 3종의 언어별 CER와 CPU RTF](figures/14_cloud_candidates.png)

- **무엇**: 클라우드 후보 3종의 언어별 CER와 CPU 속도입니다.
- **뜻**: 18개 평균 CER는 Cohere 2.0, Qwen 1.7B, large-v3 순서로 낮지만 구간이 0을 포함해 우열을 단정하지 않습니다. 한국어는 세 모델이 사실상 같습니다. CPU 속도는 Cohere 2.0이 가장 빠릅니다.
- **주의**: 표본은 18개이고 공개 지표와 직접 측정을 섞지 않습니다.

<details><summary>코드</summary>

```python
cloud_models = ["cohere-transcribe-2.0", "qwen3-asr-1.7b", "whisper-large-v3"]
cloud_df = all_res[all_res.model.isin(cloud_models) & all_res.lang.isin(["ko", "en", "ja"])]
print(cloud_df.groupby(["lang", "model"])[["cer", "rtf"]].mean().round(4).to_string())
print("18개 평균:"); print(cloud_df.groupby("model")[["cer", "rtf"]].mean().round(4).to_string())
print("18개 RTF 중앙값:"); print(cloud_df.groupby("model")["rtf"].median().round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
piv = cloud_df.pivot_table(index="lang", columns="model", values="cer", aggfunc="mean") * 100
x = np.arange(len(piv)); w = 0.26
for k, model in enumerate(piv.columns):
    axes[0].bar(x + (k - 1) * w, piv[model], w, label=model)
axes[0].set_ylim(0, piv.values.max() * 1.35)
axes[0].set_title("클라우드 후보 언어별 정규화 CER (%) — 낮을수록 좋음"); axes[0].set_xticks(x); axes[0].set_xticklabels(piv.index); axes[0].legend(fontsize=8)
piv_r = cloud_df.pivot_table(index="lang", columns="model", values="rtf", aggfunc="mean")
for k, model in enumerate(piv_r.columns):
    axes[1].bar(x + (k - 1) * w, piv_r[model], w, label=model)
axes[1].set_ylim(0, piv_r.values.max() * 1.35)
axes[1].set_title("클라우드 후보 CPU RTF — 낮을수록 빠름"); axes[1].set_xticks(x); axes[1].set_xticklabels(piv_r.index); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG/"14_cloud_candidates.png"); plt.show()
print("무엇: 클라우드 후보 3종의 언어별 CER와 CPU 속도입니다. 그래서 뜻: 18개 평균 CER는 Cohere 2.0(2.44%), Qwen 1.7B(3.05%), large-v3(3.29%) 순서지만 구간이 0을 포함해 우열을 단정하지 않습니다(신뢰성 절). 한국어는 세 모델이 2.02~2.03%로 사실상 같습니다. CPU 속도는 Cohere 2.0이 가장 빠릅니다. 주의: 표본은 18개이고 공개 지표와 직접 측정을 섞지 않습니다.")
```

</details>

### 8.3 서버 속도

RTFx는 RTF의 역수로, 클수록 빠릅니다. 기준은 vLLM, 1×H100, 긴 오디오, 단어 타임스탬프 없음 하나로 통일했습니다.

| 모델 | 서버 RTFx ↑ | 값이 있는 곳 |
| --- | ---: | --- |
| Cohere Nano | 8,120 | `data/models.csv` |
| Cohere 2.0 | 4,310 | `data/models.csv` |
| Whisper large-v3-turbo | 3,479 | 노트북에 옮겨 적음 |
| Qwen3-ASR 1.7B | 2,786 | 노트북에 옮겨 적음 |
| Whisper large-v3 | 자료 없음 | CPU 직접 측정으로 대신 봄 |

H200 기준 값이나 타임스탬프 포함 값은 조건이 달라 이 표에 섞지 않았습니다.

![크기, 공개 한국어 CER, 서버 속도](figures/15_cloud_size_vs_cer.png)

- **무엇**: 크기, 공개 한국어 CER, 서버 속도를 함께 봅니다. Nano와 turbo는 비교용 로컬 모델입니다.
- **뜻**: Cohere 2.0(2B)은 Nano보다 한국어 CER가 0.39%p 낮을 뿐입니다. Qwen 1.7B(2.67%)와 large-v3(2.69%)는 Nano(2.67%)와 같거나 조금 높습니다. 서버 속도는 Nano가 Cohere 2.0보다 빠르고, Qwen 1.7B는 Cohere 2.0보다 느립니다.
- **주의**: 크기·CER는 `data/fleurs_per_lang.csv`, Cohere 2종 RTFx는 `data/models.csv` 값입니다. turbo·Qwen 1.7B RTFx는 Cohere 2.0 README와 기술 보고서 부록 B Table 10에서 옮긴 값이며 `data/`에 없습니다. 이번에 원문을 다시 확인하지 못했습니다.

<details><summary>코드</summary>

```python
# 값의 출처: 크기·한국어 CER는 data/fleurs_per_lang.csv, Cohere 2종 RTFx는 data/models.csv에서 읽습니다.
# 기준은 하나로 통일합니다: vLLM, 1xH100, 긴 오디오, 단어 타임스탬프 없음.
names = ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano", "qwen3-asr-1.7b", "whisper-large-v3-turbo", "whisper-large-v3"]
pub_speed = fl.set_index("model").loc[names, ["params_m", "ko"]].rename(columns={"ko": "fleurs_ko_cer_pct"})
pub_speed["rtfx_h100"] = by_name.loc[names, "rtfx_h100_vllm"]  # CSV에 없으면 빈 값입니다.
pub_speed = pub_speed.rename_axis("model").reset_index()
# Qwen 1.7B·turbo RTFx는 data/에 없어 직접 적습니다. 출처: Cohere 2.0 README(Throughput 표)와 기술 보고서 부록 B Table 10.
for name, rtfx in [("qwen3-asr-1.7b", 2786), ("whisper-large-v3-turbo", 3479)]:  # large-v3는 이 표에 값이 없습니다.
    pub_speed.loc[pub_speed.model == name, "rtfx_h100"] = rtfx
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(pub_speed.params_m, pub_speed.fleurs_ko_cer_pct, s=120, c="#2f6b9a", zorder=3)
offsets = {"cohere-transcribe-2.0": ((-12, -10), "right"), "whisper-large-v3": ((-8, -28), "right")}
for _, r in pub_speed.iterrows():
    xy, ha = offsets.get(r.model, ((8, 7), "left"))
    speed = "서버 RTFx 자료 없음" if pd.isna(r.rtfx_h100) else f"서버 RTFx {r.rtfx_h100:,.0f}"
    ax.annotate(f"{r.model}\n{speed}", (r.params_m, r.fleurs_ko_cer_pct), fontsize=9, xytext=xy, textcoords="offset points", ha=ha)
ax.set_xscale("log"); ax.set_xlim(380, 2700); ax.set_ylim(2.80, 2.18)  # y축을 뒤집어 위쪽이 CER가 낮습니다.
ax.set_xticks([450, 809, 1550, 2150], labels=["450", "809", "1550", "2150"]); ax.minorticks_off()
ax.set_xlabel("파라미터 수 (백만, 로그)"); ax.set_ylabel("FLEURS 한국어 CER (%)")
ax.set_title("크기 vs 공개 한국어 CER: 클라우드 후보와 로컬 2종\n(왼쪽 위일수록 좋음, RTFx는 클수록 빠름)")
plt.tight_layout(); plt.savefig(FIG/"15_cloud_size_vs_cer.png"); plt.show()
print(pub_speed.to_string(index=False))
print("무엇: 크기, 공개 한국어 CER, 서버 속도를 함께 봅니다. 그래서 뜻: Cohere 2.0(2B)은 Nano보다 한국어 CER가 0.39%p 낮을 뿐입니다. Qwen 1.7B와 large-v3의 한국어 CER는 Nano와 같거나 조금 높습니다. 서버 RTFx는 Nano(8,120)가 Cohere 2.0(4,310)보다 빠르고, Qwen 1.7B(2,786)는 Cohere 2.0보다 느립니다. 주의: RTFx는 기준(vLLM/H100, 타임스탬프 유무)에 따라 달라지므로 한 표 안에서만 비교합니다. large-v3 값은 없어 CPU 직접 측정으로 봅니다.")
```

</details>

### 8.4 선정 결과와 클라우드 후보 기록

| 조건 | 1순위 | 대안 | 선택 기준 |
|---|---|---|---|
| 웹 워커 로컬 구동 | Cohere Transcribe 2.0 Nano | Whisper large-v3-turbo | WebGPU 가능 여부 |

클라우드 후보 3종은 선정하지 않고 시험 결과만 남깁니다.

- Cohere 2.0은 셋 중 공개 CER가 가장 좋고, 서버 RTFx가 공개돼 있습니다.
- 단어 타임스탬프가 내장돼 있습니다. 다만 한국어 타임스탬프 정확도는 확인하지 못했습니다.
- 직접 측정 18개 평균 정규화 CER도 Cohere 2.0이 가장 낮습니다(2.44%, Qwen 1.7B 3.05%, large-v3 3.29%). 다만 두 차이 모두 구간이 0을 포함해 우열을 단정하지 않습니다.
- 한국어 8개는 세 모델이 2.02~2.03%로 사실상 같습니다. 일본어 5개는 Cohere 2.0 3.93%, Qwen 1.7B 6.26%, large-v3 6.52%이고, large-v3와의 차이는 구간이 0을 포함합니다.
- 이전의 "large-v3가 평균 CER 최저이고 일본어에서 앞선다"는 판단은 구두점을 넣고 채점한 결과라 거둡니다.
- Qwen3-ASR 1.7B는 지원 언어가 30개(Cohere 2.0은 14개)이고, 공개 한국어 CER(2.67%)가 large-v3(2.69%)와 비슷합니다(`data/models.csv`). 서버 RTFx(2,786)도 공개돼 있습니다. large-v3는 같은 RTFx 표에 값이 없습니다. RTFx는 `data/`에 없는 옮겨 적은 공개 값이며 이번에 원문을 다시 확인하지 못했습니다.
- 불리한 점도 있습니다. CPU에서 가장 느립니다(18개 평균 RTF 1.45, 중앙값 1.46). 서버 RTFx는 Cohere 2.0(4,310)보다 낮고, 타임스탬프에 별도 정렬 모델이 필요합니다. 공개 14개 언어 평균(6.83%)도 large-v3(5.31%)보다 나쁩니다.
- 지원 언어 수는 Whisper large-v3 99개, Qwen3-ASR 1.7B 30개, Cohere 2.0 14개입니다.
- 비용은 이번에 재지 않았습니다.

---

## 9. 남은 검증 (필수)

아래를 마치지 않으면 1절의 결정을 최종 확정으로 보지 않습니다.

- [ ] 실제 음성 10개 이상을 웹 워커에서 돌려 CER와 WebGPU/WASM 속도를 다시 잽니다. 실제 음성은 공개 벤치마크로 대신할 수 없습니다.
- [ ] 실제 VAD 정확도와 무음 비율 측정 (현재는 가정에 따른 예시만 있음)
- [ ] 브라우저 ONNX q4를 실제 기기의 웹 워커에서 실행해 속도·메모리 확인
- [ ] 한국어 단어 타임스탬프 정확도 확인 (`data/models.csv`에는 Nano의 타임스탬프 평가가 영어·프랑스어·네덜란드어만 명시됨)
- [ ] WebGPU 없는 브라우저에서 Nano와 turbo 속도 측정
- [ ] Qwen 계열을 쓰기로 하면 별도 정렬 모델(ForcedAligner 0.6B) 포함 여부 결정

---

## 용어 풀이

| 용어 | 뜻 |
| --- | --- |
| CER | 글자 오류율. 한국어는 이 수치를 봅니다. |
| 정규화 CER | 구두점·공백·대소문자 차이를 빼고 계산한 CER. 직접 측정은 이 값입니다. |
| WER | 단어 오류율. 띄어쓰기가 있는 언어에서 봅니다. |
| RTF | 실시간 대비 배율. 1.0보다 작으면 실시간보다 빠릅니다. |
| RTFx | RTF의 역수. 서버 속도 지표입니다. |
| VAD | 말이 나오는 구간만 골라내는 장치입니다. |
| ONNX | 모델을 브라우저에서 실행할 수 있게 바꾼 형식입니다. |
| WebGPU | 브라우저에서 그래픽 처리장치를 쓰는 방식입니다. |
| 웹 워커 | 화면을 멈추지 않고 백그라운드에서 일하게 하는 방식입니다. |

---

## 부록 A. 후보 전체 목록 (공개 지표 기준)

| 모델 | 크기 | 라이선스 | 공개일 | 언어 수 | 한국어 CER | 14개 평균 | 브라우저 경로 | 단어 타임스탬프 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| Cohere Transcribe 2.0 Nano | 450M | Apache-2.0 | 2026-12-04 | 14 | 2.67% | 4.51% | ONNX WebGPU (커뮤니티 q4, Earshot) | 내장 |
| Cohere Transcribe 2.0 | 2,150M | Apache-2.0 | 2026-12-04 | 14 | 2.28% | 2.99% | ONNX q4 (커뮤니티) | 내장 |
| Cohere Transcribe 03-2026 | 2,000M | Apache-2.0 | 2026-03-24 | 14 | 3.78% | 5.33% | transformers | 있음 |
| Qwen3-ASR 1.7B | 1,700M | Apache-2.0 | 2026-01-28 | 30 | 2.67% | 6.83% | PyTorch/vLLM (브라우저 미확인) | 별도 정렬 모델 필요 |
| Qwen3-ASR 0.6B | 600M | Apache-2.0 | 2026-01-28 | 30 | 3.28% | 11.82% | ONNX WebGPU (커뮤니티 미러) | 별도 정렬 모델 필요 |
| Whisper large-v3-turbo | 809M | MIT | 2024-10-01 | 99 | 2.68% | 4.58% | Transformers.js / ONNX (공식) | 구간 + 어텐션 기반 |
| Whisper large-v3 | 1,550M | Apache-2.0* | 2023-11-07 | 99 | 2.69% | 5.31% | ONNX | 구간 |
| Whisper small | 244M | Apache-2.0 | 2022-09-26 | 99 | 미수집 | 미수집 | Transformers.js / ONNX | 구간 |

\* HF 카드 표기는 Apache-2.0, 원본 저장소는 MIT입니다.

'내장'과 '있음'은 단어 타임스탬프 기능이 있다는 뜻입니다. 한국어 타임스탬프 정확도는 확인하지 못했습니다.

## 부록 B. 제외·보류 목록

| 모델 | 사유 |
| --- | --- |
| NVIDIA Parakeet TDT 0.6B v2/v3 | CC-BY-4.0. v3는 한국어 없음, v2는 영어 전용 |
| NVIDIA Canary 1B Flash | CC-BY-4.0, 한국어 없음 |
| FunAudioLLM SenseVoiceSmall | 라이선스 확인 불가 (HF 카드 "other") |
| UsefulSensors Moonshine-base | 영어 전용 |
| distil-whisper large-v3.5 | 영어 전용 |
| IBM Granite Speech 3.3 2B | 한국어 없음 |
| Mistral Voxtral Mini 3B | 접근 제한(401)으로 라이선스·언어 미확인 |
| UsefulSensors Moonshine-large | 접근 제한(401)으로 미확인 |
| Mistral Voxtral Small 24B | 공식 언어에 한국어 없음 |
| NVIDIA Nemotron 3.5 Transcribe 30B | 라이선스 OpenMDW-1.1 |
| Qwen2-Audio 7B, GLM-ASR-Nano | 한국어 없음 |
| Microsoft Phi-4 Multimodal 4.3B | 보류 — MIT·한국어 지원이나 전용 ASR이 아님 |
| Fun-ASR-MLT-Nano, Musci-ASR | 접근 제한(401)으로 미확인 |

표의 첫 8행(Parakeet 두 버전을 따로 세면 9개 모델)이 퍼널의 제외 9개(`data/excluded.csv`)입니다. 나머지는 클라우드 조사에서 나온 모델입니다.

## 부록 C. 출처와 원본 파일

### 출처 (노트북 작성 때 열어 본 것)

- HF API 모델 카드: Cohere, Qwen, Whisper, Granite, Parakeet, Canary, SenseVoice, Moonshine, Phi-4, Qwen2-Audio, GLM-ASR, Nemotron
- Cohere Transcribe 2.0 README: FLEURS 표, Open ASR 9-set, RTFx
- Cohere Transcribe 2.0 기술 보고서 부록 B(Table 10): 서버 RTFx
- Qwen3-ASR README: 언어 목록, 강제 정렬, Fleurs 표
- Earshot 저장소: ONNX q4 크기, 속도, 워커
- kaptionai/qwen3-asr-web: Qwen 0.6B ONNX WebGPU 미러
- Voxtral 논문과 README: Apache-2.0, 공식 언어 8개
- FLEURS 데이터셋: 직접 측정 샘플 원본
- ai-engineering-from-scratch: ASR·평가 치트시트
- 미확인(401): Voxtral Mini 3B, Moonshine-large, Fun-ASR-MLT-Nano, Musci-ASR. 채택하지 않았습니다.

이번 보강(2026-12-23)에서는 외부 페이지를 다시 확인하지 못했습니다. 영어 9-set, 일부 RTFx, Earshot 속도는 이전에 옮겨 적은 값입니다.

### 원본 파일과 재현

- 데이터: `data/models.csv`, `data/excluded.csv`, `data/fleurs_per_lang.csv`, `data/cloud_candidates.csv`, `data/samples/` 아래 원시 결과 JSON
- 노트북: `jupyter notebook notebooks/asr-model-selection.ipynb` (Python 3.11 커널, 차트 16개 생성)
- 발표용 HTML: `output/asr-model-selection.html`
- 직접 측정 결과: `data/samples/remeasured_results.json`. 다른 결과 JSON 4개는 이전 측정(구두점 포함 CER)이며 지금 분석에 쓰지 않습니다.
- 직접 측정 환경: Windows CPU 16스레드. Whisper는 faster-whisper 1.2.1 int8, Cohere·Qwen은 transformers 5.27.1 + torch 2.6.0 float32

## 부록 D. 검증 기록 — 발견한 오류와 수정

### 이전 정리에서 고친 것

1. **Whisper turbo FLEURS 행 밀림**: `data/fleurs_per_lang.csv`의 turbo 행에서 아랍어 값 5.71이 빠져 뒤쪽 값이 한 칸씩 밀려 있었습니다. Cohere README 표와 대조해 아랍어 5.71, 일본어 4.27, 한국어 2.68, 베트남어 5.18, 중국어 7.96으로 복원했습니다.
2. **RTFx 기준 혼합**: 차트 15가 H200 기준 8,718과 H100 타임스탬프 포함 6,115를 섞었습니다. vLLM 1×H100·타임스탬프 없음 기준으로 통일했습니다.
3. **퍼널 총수**: "검토 16개"를 후보 8개 + 제외 9개 = 17개로 고쳤습니다.
4. **직접 측정 재계산**: 원시 JSON 4개의 CER·RTF·신뢰구간과 가중 점수를 다시 집계해 확인했습니다. Earshot의 0.7~1.0초 단계는 중간값 0.85초로 표기했습니다.

### 2026-12-23에 고친 것

5. **퍼널 중간 단계**: 앞 단계를 통과한 모델만 세면 17 → 11 → 8 → 7 → 5 → 3입니다. 이전의 "라이선스 8개, 브라우저 6개"는 세는 기준이 섞여 있었습니다.
6. **파레토 판정식**: Nano보다 크고 CER가 같은 Qwen 1.7B가 최적으로 표시됐습니다. 판정식을 고쳐 Nano와 Cohere 2.0만 남습니다.
7. **차트 방향 문구**: 파레토 "왼쪽 아래일수록 좋음" → "왼쪽 위", 히트맵 "진할수록 낮음" → "진할수록 높음".
8. **가중 점수 문구**: "가중치를 바꿔도 Nano가 앞선다" → 5개 중 4개. "직접 측정 일부 포함" → 점수는 공개 지표만 씁니다.
9. **데이터와 어긋난 결론 문구**: "한국어 정확도만 최우선이면 large-v3"(한국어는 Cohere 2.0이 근소하게 낮음), "한국어와 영어의 승자가 다르다"(둘 다 Cohere 2.0), "더 작은 브라우저 모델은 Qwen 0.6B"(Nano가 더 작음), "Nano의 영어 정확도는 중간"(4개 중 CER 가장 높음. 당시 옛 CER 기준이며 정규화 CER로는 가장 낮은 축), "Qwen 1.7B는 서버 속도 지표가 없다"(RTFx 2,786 있음), "클라우드는 2B 이상"(후보에 1.55B·1.7B 있음)을 고쳤습니다.
10. **가정과 추정 표시**: VAD 58%는 가정에 따른 예시로 바꿨습니다. 오류 원인 추정은 정답·인식 결과를 비교한 내용으로 바꿨습니다. 차트 07 범례에 실시간 경계선을 넣었습니다.
11. **영어 Whisper turbo 수치 삭제**: `data/`, 노트북, HTML에 근거가 없고 외부 README 확인도 막혀 뺐습니다.
12. **노트북과 HTML 갱신 완료**: 노트북을 처음부터 다시 실행해 출력과 차트 15개를 새로 만들고 HTML을 다시 만들었습니다.

### 2026-12-23 리뷰 뒤에 고친 것

13. **타임스탬프와 WebGPU 표현**: 한국어 타임스탬프 정확도와 WebGPU 없는 브라우저 속도는 미확인으로 적고 남은 검증에 넣었습니다. 1순위와 대안은 그대로입니다.
14. **대안과 비교 범위**: Qwen3-ASR 1.7B를 고를 상황을 적었습니다. "0.39%p 낮다"는 Cohere 2.0에만 해당한다고 좁혔습니다. Voxtral Small·Nemotron은 퍼널 밖 모델로 표시했습니다.
15. **차트와 코드**: 퍼널의 위아래 뒤집힘과 차트 02의 영어 축 이름을 고쳤습니다. 가중 점수의 중복 조건을 지웠고 점수는 같습니다. 차트 05·15는 `data/`에 있는 값을 CSV에서 읽습니다.

### 직접 측정을 다시 한 것

16. **구두점까지 오류로 센 CER**: 이전 직접 측정은 공백만 지우고 채점했습니다. 그래서 "large-v3가 평균 CER 최저", "한국어는 Nano와 turbo가 비슷", "일본어는 turbo가 확연히 우세"라는 판단이 나왔습니다. 7개 모델을 다시 재고 정규화 CER로 바꿨습니다. 숫자 표기를 맞추면 한국어 Nano와 turbo는 지금도 거의 같습니다. 1순위 선택은 그대로입니다.
17. **선정 조건 변경**: 조건을 웹 워커 로컬 구동으로 정리하고, 클라우드 모델은 별도 후보로 시험한 기록으로 바꿨습니다. 용도에 묶인 설명은 뺐습니다.

### 남은 주의

- 공개 지표는 수백 개 표본, 직접 측정은 5~8개 표본입니다. 정규화 규칙이 같은지도 확인하지 못했습니다. 두 수치를 같은 척도로 비교하지 않습니다.
