# Dataset Curation Log

Every preprocessing decision made in this project is documented here.
Reproducibility requires knowing not just what the final dataset looks like
but every choice made to get there.

---

## Sources

### HatEval (SemEval 2019 Task 5)
- **URL:** https://huggingface.co/datasets/hateval2019
- **Languages:** English (en), Spanish (es)
- **Size:** ~19,600 tweets
- **Original labels:** Hate Speech (1) / Not Hate Speech (0)
- **License:** CC BY-NC 4.0

### MLMA Hate Speech
- **URL:** https://huggingface.co/datasets/MLMA_hate_speech
- **Languages:** Arabic (ar), French (fr), German (de), English (en)
- **Size:** ~5,647 comments
- **Original labels:** hateful, offensive, normal, disrespectful, fearful, abusive
- **License:** CC BY 4.0

---

## Label Harmonization

MLMA uses a 6-class schema. HatEval uses binary. Decision: collapse to binary for
consistency across the combined dataset.

| MLMA Original Label | Mapped To |
|---------------------|-----------|
| hateful             | 1 (harmful) |
| offensive           | 1 (harmful) |
| abusive             | 1 (harmful) |
| disrespectful       | 1 (harmful) |
| fearful             | 1 (harmful) |
| normal              | 0 (not harmful) |

**Rationale:** The goal of this classifier is to surface content that causes harm
to users. Offensive, abusive, and disrespectful content all fall within that
definition. A conservative merge reduces false negatives at the cost of some
precision — an intentional tradeoff for a safety system.

---

## Deduplication

Near-duplicate removal applied using cosine similarity on sentence embeddings.
Threshold: 0.95. Pairs above this threshold — where both entries existed in the
same class — had one entry removed at random.

**Removed:** logged in `data/dedup_log.csv` (generated at runtime).

---

## Train / Validation / Test Split

Stratified split applied **within each language** before combining.

| Split | Proportion |
|-------|------------|
| Train | 80% |
| Validation | 10% |
| Test | 10% |

Stratification within language prevents the split from accidentally concentrating
one language in test and another in train. Each language has proportional
representation across all three splits.

---

## Known Limitations

- Arabic data comes entirely from MLMA which is smaller than HatEval. Arabic
  evaluation results should be interpreted with more uncertainty than English
  or Spanish results.
- HatEval tweets were collected in 2019. Language patterns and slang evolve.
  The model may underperform on more recent forms of hate speech.
- German data in MLMA is limited. German results may not generalize.
- All datasets were collected from Twitter/social media. Performance on other
  platforms (forums, comments sections) has not been evaluated.
