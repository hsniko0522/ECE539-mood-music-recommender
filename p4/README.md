# P4 — Recommendation Integration

**Owner:** Seungjae Chung

## Overview

P4 integrates P2's MERT-based valence/arousal predictions and P3's frozen CLAP audio-text similarity scores into a mood-based music recommendation system supporting Relax, Study, Workout, Happy, and Sad.

## Implementation

- Joined P2 and P3 outputs by song ID across 500 DEAM tracks.
- Implemented normalized emotion similarity and CLAP similarity scoring.
- Selected ranking weights using development-set data only.
- Implemented an interactive mood dropdown and top-10 recommendations.
- Added automated validation tests and CSV export.
- Completed final evaluation on 75 held-out test songs.

## Ranking Method

Emotion similarity is calculated using normalized Euclidean distance between predicted valence/arousal and the selected mood's target coordinates. CLAP scores are normalized separately for each mood.

`score = 0.90 × emotion_similarity + 0.10 × clap_similarity`

The weights were selected by maximizing mean development-set Spearman correlation across 21 candidate weight combinations. The selected weights were fixed before final test evaluation.

## Setup and Reproduction

1. Open `ECE539_P4_Final_Evaluation.ipynb` in Jupyter Notebook or Google Colab.
2. Install the required dependencies:

   `pip install numpy pandas scipy matplotlib ipython ipywidgets`

3. Place the following input files in the notebook's working directory:
   - `p2_va_for_p4.csv` — P2 emotion predictions
   - `p3_clap_for_p4.csv` — P3 CLAP similarity scores
   - `p3_clap_config.json` — mood configuration from P3
   - `deam_combined_500.csv` — ground-truth emotion annotations

4. Run all notebook cells sequentially.
5. The notebook will select the ranking weight using the development split, evaluate the held-out test split, and export the recommendation results, evaluation metrics, and performance figure.

## Results

Development-set mean Spearman correlation: 0.6754.

### Held-out Test Results

| Method | Mood-hit@10 | Mean Spearman |
|---|---:|---:|
| Random baseline (expected) | 0.2613 | — |
| P2 only | 0.62 | 0.6894 |
| P3 only | 0.60 | 0.6111 |
| Combined | 0.64 | 0.7429 |

### Combined Performance by Mood

| Mood | Hit@10 |
|---|---:|
| Relax | 0.10 |
| Study | 0.20 |
| Workout | 1.00 |
| Happy | 0.90 |
| Sad | 1.00 |

The combined ranking achieved the highest overall mood-hit@10 and Spearman correlation among the evaluated methods. All development and held-out ranking checks passed.

## Files

- `ECE539_P4_Final_Evaluation.ipynb` — integrated pipeline, interface, and evaluation.
- `P4_dev_weight_comparison.csv` — development-set weight tuning results.
- `P4_P2_P3_DEV_top10.csv` — development recommendations.
- `P4_test_metrics.csv` — detailed test metrics by method and mood.
- `P4_test_summary.csv` — aggregate test performance.
- `P4_test_top10.csv` — held-out recommendations.
- `P4_test_hit10.png` — test performance comparison.

## Limitations

- DEAM emotion annotations are used as a proxy for recommendation relevance rather than direct user preferences.
- Relax and Study share the same evaluation quadrant, as do Workout and Happy.
- CLAP improves aggregate performance but does not improve every mood.
- The improvement in mood-hit@10 over P2 alone is small.
- Evaluation is limited to 75 held-out songs.

**Status:** Integration and final evaluation completed.
