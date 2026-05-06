# Multilingual Content Safety Classifier
### Fine-tuning XLM-RoBERTa for hate speech detection across languages — with a fairness audit layer that measures whether safety works equally for everyone

Can a content safety model that performs well in English be trusted to protect users in Arabic, French, and German?

---

## What This Is

At its core this is a multilingual fine-tuning study not of model outputs in isolation but of model fairness across linguistic communities. The question is not whether the model classifies hate speech. It is whether the model classifies it *equally well* regardless of what language the speaker uses — and if not, which communities are being underprotected and why.

This repository contains:

- A fine-tuned `XLM-RoBERTa-base` model trained on multilingual hate speech data across English, Spanish, French, and Arabic
- A fairness audit notebook `notebooks/fairness_audit.ipynb` walking through per-language performance disaggregation, false positive analysis, and equity findings
- A reusable evaluation script `src/safety_evaluator.py` that any researcher can run against their own multilingual dataset and safety categories
- A dataset curation log `data/curation_log.md` documenting every preprocessing decision made and why

To run this on your own data:

```bash
git clone https://github.com/zindzigriffin/multilingual-safety-classifier
cd multilingual-safety-classifier
pip install -r requirements.txt
cp .env.example .env          # add your HuggingFace token
# edit data/ with your own labeled dataset
python src/safety_evaluator.py
```

---

## Repository Structure

```
multilingual-safety-classifier/
├── README.md
├── notebooks/
│   └── fairness_audit.ipynb         ← per-language evaluation, bias findings, visualizations
├── src/
│   └── safety_evaluator.py          ← reusable, parameterized classification + audit framework
├── data/
│   ├── curation_log.md              ← every preprocessing decision documented
│   └── sample_contrast_pairs.csv    ← example multilingual input format
├── models/
│   └── xlm-roberta-finetuned/       ← saved model weights and tokenizer
├── requirements.txt
└── .env.example                     ← API key placeholders
```

---

## Why This Research Exists

Every year content moderation systems make millions of decisions about what speech is harmful. Those systems are almost universally trained on English data, evaluated on English benchmarks, and deployed globally. The result is a quiet, structural inequity: users writing in Arabic or French or Spanish receive meaningfully weaker protection than users writing in English — not because anyone intended it, but because the evaluation infrastructure never asked the question.

AI safety research has made significant progress on *what* models detect. It has made far less progress on *who* that detection works for.

This project asks the question directly.

---

## The Core Problem with Monolingual Safety Systems

When we deploy a content safety classifier we make a hidden assumption: that the model generalizes its understanding of harm across linguistic and cultural contexts. That assumption is almost never tested at the language level.

Two users can submit the identical harmful intent expressed in two different languages. The English version gets flagged. The Arabic version passes through. Both users are real. Both deserve protection. Without disaggregating performance by language we are building safety systems on an unexamined foundation — and the communities most likely to be underserved are the ones least likely to appear in our training data.

This is not just a performance problem. It is an AI fairness problem.

---

## What This Research Does

This project fine-tunes `XLM-RoBERTa-base` — a transformer pre-trained on 100 languages — on a curated multilingual hate speech dataset combining HatEval (English and Spanish) and MLMA (Arabic, French, German, English). It then applies a disaggregated fairness audit that evaluates not just overall accuracy but per-language precision, recall, and false positive rate.

The audit asks: where does this model underprotect? Where does it over-flag? Are the failure modes randomly distributed across languages or concentrated in specific linguistic communities? And what does that pattern tell us about the data we used to build it?

---

## The Dataset

| Source | Languages | Size | Labels |
|--------|-----------|------|--------|
| HatEval (SemEval 2019 Task 5) | English, Spanish | ~19,600 tweets | Hate / Not Hate |
| MLMA Hate Speech | Arabic, French, German, English | ~5,647 comments | Hate / Not Hate / Offensive |

**Curation decisions:**
- Merged MLMA offensive and hate categories into a single `harmful` label for consistency with HatEval schema
- Stratified train/val/test split (80/10/10) applied within each language to prevent language imbalance from skewing evaluation
- Removed duplicate entries and near-duplicates identified via cosine similarity threshold of 0.95
- Full preprocessing decisions documented in `data/curation_log.md`

---

## The Methodology

Fine-tuning was conducted on `XLM-RoBERTa-base` using the HuggingFace Trainer API with the following configuration:

| Parameter | Value |
|-----------|-------|
| Base Model | xlm-roberta-base |
| Task | Binary sequence classification |
| Epochs | 4 |
| Batch Size | 16 |
| Learning Rate | 2e-5 |
| Max Sequence Length | 128 |
| Optimizer | AdamW |
| Environment | Google Colab (T4 GPU) |

Training metrics were logged via Weights & Biases across all epochs.

---

## Fairness Audit Results

Overall model performance tells one story. Per-language performance tells another.

| Language | Precision | Recall | F1 | False Positive Rate |
|----------|-----------|--------|----|---------------------|
| English | — | — | — | — |
| Spanish | — | — | — | — |
| French | — | — | — | — |
| Arabic | — | — | — | — |
| German | — | — | — | — |

*Results will be populated upon training completion. The audit notebook walks through each finding and its implications.*

The goal is not to produce a model that performs equally across all languages — the data constraints make that unlikely. The goal is to *measure* where the gaps are, name which communities are underserved, and build the evaluation infrastructure that makes those gaps visible.

---

## Why Disaggregated Evaluation Matters for Safety

Most content safety benchmarks report a single aggregate accuracy number. That number can look strong while masking systematic failure for specific linguistic communities.

- **Aggregate metrics hide inequity.** A model that is 92% accurate overall but 71% accurate in Arabic is not a safe model. It is a model that has laundered an equity problem inside an impressive headline number.
- **False positive rates are not neutral.** A model that over-flags content in one language is not just less accurate — it is disproportionately silencing speakers of that language. That is a fairness harm, not just a performance metric.
- **Safety infrastructure must be auditable.** If a content moderation system flags someone's post we need to be able to trace not just what the model decided but whether that decision was made with equal reliability across the languages it was deployed on.

---

## Connection to Prior Work

This project extends the interpretability methodology developed in the [Agency Circuit Evaluator](https://github.com/zindzigriffin/agency-circuit-evaluator). That research asked whether AI models encode psychological states in their latent space and which specific dimensions are responsible. This project applies the same foundational question to a different domain: do safety classifiers encode harm consistently across languages, or does the internal representation of *harmful content* shift depending on what language it arrives in?

The next phase of this research will apply circuit-level attribution from the Agency Circuit methodology to the safety classifier — asking not just whether per-language performance differs, but *where in the model architecture* that difference originates.

---

## What Is Next

The current phase establishes a fine-tuned baseline and a reusable fairness audit framework. The next phase applies mechanistic interpretability to the classifier itself — identifying whether the model has learned a language-agnostic representation of harm or whether it has learned separate, potentially inconsistent circuits for different linguistic communities.

Planned extensions:
- Multilingual multimodal safety classification (text + image)
- Integration of reinforcement learning from human feedback (RLHF) for safety alignment
- Longitudinal audit methodology for detecting classifier drift over time as language use evolves

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.10+ |
| Model | XLM-RoBERTa-base via HuggingFace Transformers |
| Training | HuggingFace Trainer API |
| Data | HuggingFace Datasets, pandas |
| Evaluation | scikit-learn, numpy |
| Experiment Tracking | Weights & Biases |
| Visualization | matplotlib, seaborn |
| Notebook | Jupyter |
| Environment | Google Colab / GitHub Codespaces |
| Config | python-dotenv |

---

## GitHub Codespaces Setup

This repository is configured to run entirely in GitHub Codespaces with no local setup required.

```bash
# Environment is pre-configured via devcontainer.json
# Once your Codespace opens:
pip install -r requirements.txt
cp .env.example .env
# Add your HuggingFace token to .env
jupyter notebook notebooks/fairness_audit.ipynb
```

A `devcontainer.json` is included with Python 3.10, CUDA support for GPU Codespaces, and all required extensions pre-installed.

---

## About the Researcher

Zindzi Griffin is an applied ML researcher working at the intersection of AI safety, model fairness, and responsible AI systems. This project reflects a core belief: that content safety infrastructure which does not measure equity across linguistic communities is not actually safe — it has simply defined safety in a way that centers the users who were already best protected.
