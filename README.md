# Mood Music Recommender

**ECE 539, Fall 2026 · Team G16** · Abbey Meyers · Shuai Hao · Thi Ngo · Seungjae Chung

A listener picks a mood or activity (Relax, Study, Workout, Happy, Sad) and the system returns the 10 songs from the
[DEAM](https://cvml.unige.ch/databases/DEAM/) dataset that fit it best. It combines a **trained emotion model**
(predicted valence and arousal) with **frozen audio–text matching** (CLAP) and ranks songs by a weighted score.

## Architecture

```
DEAM audio clip
  ├─► C1  MERT-v1-95M (frozen, pretrained)  ── 13 × 768 embedding, layer 8 used ──►
  │   C2  Valence/arousal MLP (TRAINED by us, 768 → 256 → 2)  ── predicted (V, A) on DEAM's 1–9 scale ──┐
  │                                                                                                      ├─► C4 Ranker ─► top-10 songs
  └─► C3  LAION CLAP (frozen, pretrained) + one text prompt per mood  ── one score per song and mood ───┘
                                        ▲
                         user's dropdown choice (mood → target (V, A) + CLAP prompt)
```

| Component | Folder | Status | What it does |
|---|---|---|---|
| Data + baseline | [`p1/`](p1/) | complete | 500-song DEAM subset, 350/75/75 split (seed 539), openSMILE features, linear and Ridge baselines |
| C1 + C2 | [`p2/`](p2/) | complete | Frozen MERT embeddings; **the trained component**: MLP head predicting valence and arousal |
| C3 | [`p3/`](p3/) | complete | Frozen CLAP audio–text scores; one prompt per mood chosen on train + dev |
| C4 | [`p4/`](p4/) | complete | Weighted ranker, dropdown interface, automated tests, held-out test evaluation |
| Integrated deliverable | [`final/`](final/) | in progress | Final notebook and report (due Dec 9) |

**Ranking score:** `score = w × emotion_similarity + (1 − w) × clap_similarity`, where emotion similarity is
1 − the scaled distance between a song's predicted (V, A) and the mood's target point, and CLAP similarity is
min–max normalized per mood. `w = 0.9` was chosen on the dev split.

## Results

All settings (MERT layer, MLP hyper-parameters, CLAP prompts, ranking weight) were chosen on the dev split (75 songs).
The held-out test split (75 songs) was evaluated once afterwards.

**Emotion prediction: baseline vs change** (R², valence / arousal):

| Features + model | Dev | Test |
|---|---:|---:|
| Mean of training labels | −0.04 / −0.00 | −0.00 / −0.00 |
| openSMILE + Ridge, α = 100 (P1 baseline) | 0.22 / 0.38 | 0.43 / 0.37 |
| openSMILE + same MLP head (controlled comparison) | 0.20 / 0.47 | – |
| **MERT layer 8 + MLP head (C2)** | **0.43 / 0.55** | **0.54 / 0.55** |

Test R² for the baseline and C2 is computed from the committed predictions (`p2/va_predictions.csv`) and P1's
features with the dev-chosen settings; the openSMILE + MLP comparison was run on dev only.

**Recommendations on the held-out test split** (from [`p4/`](p4/)): mood-hit@10 is the share of the top 10 whose true
valence and arousal lie in the same quadrant (around the midpoint 5) as the mood's target; Spearman is the rank
correlation between the ranking score and the true emotion similarity.

| Ranking | Relax | Study | Workout | Happy | Sad | Mean hit@10 | Mean Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Final system, w = 0.9** | 0.1 | 0.2 | 1.0 | 0.9 | 1.0 | **0.64** | **0.74** |
| Emotion (P2) only, w = 1 | 0.1 | 0.1 | 0.9 | 1.0 | 1.0 | 0.62 | 0.69 |
| CLAP (P3) only, w = 0 | 0.1 | 0.3 | 0.7 | 0.9 | 1.0 | 0.60 | 0.61 |
| Chance | 0.09 | 0.09 | 0.36 | 0.36 | 0.40 | 0.26 | – |

On dev, the final system and emotion only both reached mean hit@10 0.56 (equal weights 0.50, CLAP only 0.42).

## Limitations and diagnostics

- **Relax and Study are the weakest moods** (test hit@10 0.1 and 0.2 in the final system). Only about 10% of the
  500 songs are both positive and calm, valence and arousal are correlated (r = 0.57), DEAM has no activity labels,
  and the two moods share one evaluation quadrant.
- **CLAP adds little:** +0.02 test hit@10 over emotion only (one song in ten per mood) and +0.05 Spearman; on dev it
  added nothing, which is why the tuned weight is 0.9.
- **Small test set:** 75 songs, 10 recommendations per mood, so differences of one or two songs are within noise.
- **Checkpoint fault caught:** the proposal's `laion/larger_clap_music` text encoder gave cosine ≈ 0.999 between
  unrelated sentences, so every mood would have returned the same songs. P3 switched to
  `laion/larger_clap_music_and_speech`, and its notebook stops if text embeddings collapse.
- **Small data:** with 350 training songs the MLP head overfits after a few epochs; on all 1,802 DEAM songs with an
  artist-grouped split, MERT + MLP reaches dev R² 0.50 / 0.59.
- P1's split is song-level, so some artists appear in more than one partition, which can make dev scores optimistic.

## How to run

Each folder has its own README with details. In order:

1. **P1** — `p1/ECE539_P1_DEAM (2).ipynb` in Colab. Needs the DEAM annotations and features; produces
   `song_split_ids.csv` and `deam_combined_500.csv` (shared on Google Drive, link in `p1/README.md`).
2. **P2** — `p2/p2_mert_va_head.ipynb` in Colab with a T4 GPU. Needs `DEAM_audio.zip` (cell 1a can download it)
   and P1's folder; writes `p2/p2_va_for_p4.csv`. MERT features take about 8 minutes for all 1,802 songs.
3. **P3** — `p3/p3_clap_scoring.ipynb`. Needs `DEAM_audio.zip`; writes `p3/p3_clap_for_p4.csv`
   (about 25 minutes on CPU for 500 songs).
4. **P4** — `p4/ECE539_P4_Final_Evaluation.ipynb`. Upload `p2/p2_va_for_p4.csv`, `p3/p3_clap_for_p4.csv`,
   `p3/p3_clap_config.json` and `p4/deam_combined_500.csv` when asked; select a mood in the dropdown to see the
   top 10 test songs. It also runs the dev weight selection and the held-out test evaluation.

The output CSVs of P2 and P3 are committed, so P4 runs without repeating the GPU steps.

## Data

DEAM: Aljanaki, Yang & Soleymani (2017), *Developing a benchmark for emotional analysis of music*, PLOS ONE.
Audio is Creative Commons licensed and is not stored in this repository.

## Models

- MERT-v1-95M: Li et al. (2024), *MERT: Acoustic music understanding model with large-scale self-supervised training*, ICLR.
- LAION-CLAP: Wu et al. (2023), *Large-scale contrastive language-audio pretraining*, ICASSP.
