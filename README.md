# DecisionOS Core: Qwen-3.6 기반 시점절단형 시계열·문서 근거추적 AI 엔진

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20MVP-GitHub%20Pages-emerald)](https://hang154.github.io/decisionos-core/)
[![KAIT 2026 HPC](https://img.shields.io/badge/KAIT%202026%20HPC-RQT--26--050268-indigo)](results/replay_eval_report.json)

**DecisionOS Core**는 특정 분석 기준시점(`cutoff_date`)까지 실제 공개되어 접근 가능했던 수치 시계열 데이터와 비정형 공시·이벤트 문서를 엄격히 결합하여, **미래정보 유입(Look-Ahead Bias)을 구조적으로 차단**하면서 시장 국면·리스크 변화·근거 문서를 설명하는 AI 엔진입니다. (디시젼오에스AI · 2026년 고성능컴퓨팅 지원사업 `RQT-26-050268`, NVIDIA H200 1장)

- **라이브 MVP 웹 대시보드**: https://hang154.github.io/decisionos-core/
- **오픈소스 공개 수준**: **3단계 (가중치 + 학습/평가 전체 코드 + 비식별 샘플 데이터셋 및 재현 스키마)**
- **라이선스**: Apache-2.0
- **면책 고지**: 본 소프트웨어 및 모델은 시점절단 기반 데이터 분석·리스크 설명·편향 검증 연구용이며 투자자문·투자일임·매매추천을 목적으로 하지 않습니다.

---

## 핵심 실측 성과 (NVIDIA H200, Strictly Out-of-Time `2024-10 ~ 2025-12`)

### 1. DecisionTrace Time-Cut Corpus v1.0 (`3,441,996`건, 시점 누출 `0`건)
| 서브 코퍼스 | 구축 건수 | 비고 |
|---|---:|---|
| 시계열 구간 (`timeseries_windows.parquet`) | 661,213 | WRDS/US 일별 60일 인과 윈도우 (Train `<=2023`, Val `2024Q1-Q3`, Test `>=2024Q4`) |
| 근거 문서 (`evidence_documents.parquet`) | 1,928,839 | 실제 미국 SEC/WRDS 분기공시(`rdq`) + 한국 DART 공시 121,638건(`published`) |
| 리스크 설명 SFT (`finreason_sft_all` + JSONL) | 584,279 | 25% 적대적 미래문서(Look-Ahead Trap) 거부 학습 포함 (`train 18k / val 2k / test 2k`) |
| 과거 구간 재현 평가 (`replay_eval_index` + LLM Bench) | 187,665 | 2024Q4~2025Q4 Out-of-Time 재현 패널 + 300문항 LLM 벤치마크 |
| 소상공인 `StoreAgent` POS 확장 (`storeagent_pos`) | 80,000 | POS 매출·재고·광고 ROAS·리뷰 동일 시점절단 스키마 변환 |
| **합계 / 시점 누출 위반** | **3,441,996 / 0건** | 자동 `audit_leakage()` 100% 통과 |

### 2. TimeCut Sequence Encoder v1 (H200 1장, 5천만 표본) & v2 (25 Epochs BF16)
- **TimeCut v1 (`rl1` H200 1장, 2026-08-14)**: 2,616자산 · 50,000,000 프리트레인 엔드포인트 · `minute_block_causal` & `token_causal` (6.42M, 67,918초 ≈ 18.9시간)
- **TimeCut v2 (H200 BF16, 25 Epochs, `N = 187,665` OOT Test)**:
| 모델 | AUROC ↑ | Brier ↓ | F1 ↑ | Spearman (`fwd_vol_20d`) ↑ |
|---|---:|---:|---:|---:|
| Persistence / EWMA 기준선 | 0.6862 | 0.2003 | 0.0053 | 0.6066 |
| Ridge / Logistic 기준선 | 0.7318 | 0.1889 | 0.1821 | 0.6415 |
| **TimeCut Sequence Encoder v2 (H200)** | **0.7636** | **0.1774** | **0.4305** | **0.7227** |

### 3. Cutoff-Aware Evidence-RAG (`1,928,839`건 실제 공시)
- **Recall@1**: `76.04%` · **Recall@5**: **`90.92%`** · **MRR@10**: **`0.8841`**
- **미래정보 시점 누출률**: **`0.0000%`** (`3,821`건 미래 공시 구조적 차단) · **평균 질의 지연**: **`8.63 ms`**

### 4. Qwen3.6-35B-A3B `DecisionOS-FinReason` LoRA & Walk-Forward Replay Evaluation (`N = 80` OOT)
- **학습**: `Qwen/Qwen3.6-35B-A3B` (34.67B MoE / 14.25M LoRA, BF16, 1.66M tokens, 552.6s) — **`val_loss 1.2198 → 0.0402` (-96.7%)**
| 평가 지표 (Out-of-Time `N = 80`) | Qwen3.6-35B-A3B Base | **DecisionOS-FinReason LoRA** | 개선폭 |
|---|---:|---:|---:|
| JSON 스키마 준수율 | 0.0% | **100.0%** | **+100.0pp** |
| 근거 인용 F1 (`Citation F1`) | 11.4% | **100.0%** | **+88.6pp** |
| 적대적 미래문서 거부율 (`Look-Ahead Rejection`) | 0.0% | **100.0%** | **+100.0pp** |
| 시점 위반율 (`Temporal Violation`) ↓ | 3.75% | **0.00%** | **-3.75pp (완전 차단)** |
| 리스크 국면 정확도 (`Risk Regime Match`) | 0.0% | **77.5%** | **+77.5pp** |
| 비자문 가드레일 준수율 | 0.0% | **100.0%** | **+100.0pp** |
| 배치 평균 지연 (초) ↓ | 38.45s | **26.85s** | **-30.2%** |

---

## 모델 가중치 SHA-256 감사표 (GitHub Release `v1.0.0`)
| 아티팩트 | SHA-256 |
|---|---|
| `timecut_v2_best.pt` | `8a728d5ef6ff81f45657547d886510e5363bab452e890241af7256e7dc140b65` |
| `DecisionOS-FinReason-Qwen3.6-35B-A3B` LoRA (`adapter_model.safetensors`) | `3e1749a6d1bc20744ab47de792c52e3c2d82370e27d5026f6be7c6b50517a2b1` |
| `Evidence-RAG` Index (`1,928,839` docs) | `233fcdf4337bda9817033868e18f193ce9355cbeb7f853763fc6e9e2713b212d` |
| `TimeCut v1` (`minute_block_causal`, 50M endpoints) | `85d11b21c0d957f935428d8335ff78c4a5e707073073d077a2fa9f26b6f0f468` |

## 빠른 실행 (Quick Start)
```bash
pip install -r requirements.txt
pytest -q tests/                                    # 71/71 단위·회귀 테스트
python -m decisionos_core.corpus_builder --synthetic-smoke --out-dir /tmp/smoke
uvicorn decisionos_core.api:app --host 0.0.0.0 --port 8088
```
