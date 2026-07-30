# Personalized Job Recommendation System

![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Sentence-BERT](https://img.shields.io/badge/Sentence--BERT-NLP-red)
![TF-IDF](https://img.shields.io/badge/TF--IDF-Vectorization-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-orange)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

> Information Technology Project | Computer Science

---

# Overview

This project develops an intelligent personalized job recommendation system that helps candidates discover suitable job opportunities based on their resumes and preferences.

Unlike traditional keyword-based job search engines, the proposed system combines Content-Based Filtering with Natural Language Processing (NLP) techniques to understand resume content and recommend the Top-K most relevant job descriptions together with a matching score.

The project progressively improves recommendation quality by integrating three personalization layers and comparing traditional vector-based methods with semantic language models.

---

# Objectives

- Build a personalized job recommendation system
- Extract structured information from resumes and job descriptions
- Recommend Top-K matching jobs using semantic similarity
- Compare TF-IDF and Sentence-BERT embeddings
- Evaluate recommendation quality using ranking metrics
- Improve recommendation performance through multiple personalization strategies

---

# Problem Statement

Finding suitable jobs is often a manual and time-consuming process. Existing job portals mainly rely on keyword matching and provide limited personalization for individual candidates.

This project investigates whether combining Content-Based Filtering, semantic text representations, and multiple personalization layers can generate more accurate and personalized job recommendations than conventional keyword-based approaches.

---

# Dataset

The project utilizes publicly available datasets collected from Kaggle for academic research.

### Dataset Contents

#### Job Description Dataset

- Job titles
- Company information
- Required skills
- Education requirements
- Experience requirements
- Salary information
- Job locations
- Employment type

#### Resume Dataset

- Candidate resumes
- Skills
- Education
- Experience
- Certifications
- Career objectives

### Dataset Sources

Example public datasets include:

- LinkedIn Job Postings Dataset
- Indeed Job Postings Dataset
- Resume Dataset (Kaggle)

The datasets are publicly available for research purposes.

Due to licensing restrictions and dataset size, the original datasets are not included in this repository.

Please download the datasets manually and place them under

```
data/raw/
```

---

# Methodology

The overall workflow is illustrated below.

```
Resume (PDF / DOCX)
          │
          ▼
Text Extraction
          │
          ▼
Text Preprocessing
          │
          ▼
Field Extraction
          │
          ▼
TF-IDF Vectorization
          │
          ▼
Cosine Similarity
          │
          ▼
Personalization Layer 1
(Weighted Field Similarity)
          │
          ▼
Personalization Layer 2
(User Preference Filtering)
          │
          ▼
Personalization Layer 3
(Sentence-BERT + Implicit Feedback)
          │
          ▼
Top-K Job Recommendation
          │
          ▼
Model Evaluation
```

---

# Recommendation Models

## Baseline

### TF-IDF + Cosine Similarity

The baseline recommendation model represents resumes and job descriptions using TF-IDF vectors and ranks candidate jobs according to Cosine Similarity.

Advantages

- Fast implementation
- Easy interpretation
- Strong baseline for comparison

---

## Semantic Model

### Sentence-BERT

Sentence-BERT replaces TF-IDF embeddings with contextual sentence representations, enabling the system to capture semantic similarity beyond exact keyword matching.

Advantages

- Semantic understanding
- Better matching for synonymous skills
- Improved recommendation quality

---

## Personalization Layers

Three personalization layers are implemented to enhance recommendation performance.

### Layer 1

Weighted Field Similarity

Different importance weights are assigned to extracted resume fields such as

- Skills
- Job title
- Education
- Experience

---

### Layer 2

Explicit Preference Filtering

Recommendations are filtered according to user-defined preferences such as

- Salary expectation
- Preferred location
- Employment type

---

### Layer 3

Implicit Feedback + Sentence-BERT

The system incorporates lightweight implicit behavioural signals together with Sentence-BERT embeddings to generate more personalized recommendations.

---

# Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- TF-IDF
- Cosine Similarity
- NLTK
- spaCy
- PyPDF2
- pdfplumber
- SQLite
- Streamlit
- Git
- GitHub

---

# Repository Structure

```
job-recommendation-system/

│
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│
├── notebooks/
│
├── src/
│   ├── extraction/
│   ├── preprocessing/
│   ├── vectorization/
│   ├── recommendation/
│   ├── evaluation/
│   └── utils/
│
├── app/
├── figures/
├── results/
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# Experimental Pipeline

- Resume extraction
- Text preprocessing
- Information extraction
- TF-IDF implementation
- Cosine Similarity matching
- Weighted field similarity
- Explicit preference filtering
- Sentence-BERT implementation
- Implicit feedback integration
- Recommendation evaluation
- Ablation study

---

# Evaluation Metrics

The recommendation system is evaluated using ranking metrics including

- Precision@K
- Recall@K
- MRR
- nDCG
- Hit Rate

An ablation study is also conducted to evaluate the contribution of each personalization layer.

---

# Results

| Model | Precision@K | Recall@K | nDCG | MRR |
|---------|------------|----------|------|------|
| TF-IDF + Cosine Similarity | - | - | - | - |
| + Personalization Layer 1 | - | - | - | - |
| + Personalization Layer 2 | - | - | - | - |
| + Sentence-BERT + Layer 3 | - | - | - | - |

> Experimental results will be updated after project completion.

---

# Future Improvements

Potential future work includes

- LLM-based resume understanding
- Hybrid recommendation models
- Real-time recommendation
- Explainable AI
- User feedback learning
- REST API deployment
- Large Language Model integration

---

# Installation

Clone the repository

```bash
git clone https://github.com/emmybui/job-recommendation-system.git

cd job-recommendation-system
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Run

Train the recommendation model

```bash
python train.py
```

Launch the application

```bash
streamlit run app.py
```

---

# Research Contribution

This project investigates the effectiveness of Content-Based Filtering combined with semantic language models for personalized job recommendation.

The research evaluates three personalization layers and compares traditional TF-IDF representations with Sentence-BERT embeddings to understand their impact on recommendation quality.

---

# Authors

- **Bui Thi Quynh Nhu**
- **Le Phuong Uyen**

---

# Contributions

This project was developed collaboratively as part of the Information Technology Project.

### Bui Thi Quynh Nhu

- NLP preprocessing
- TF-IDF implementation
- Cosine Similarity
- Sentence-BERT integration
- Recommendation algorithm
- Evaluation metrics
- Ablation study
- Experimental analysis

### Le Phuong Uyen

- Resume extraction pipeline
- Data processing pipeline
- SQLite database design
- Personalization Layers 1 & 2
- Streamlit interface
- Testing & optimization
- Deployment

---

# Supervisor

**PhD. Ho Thi Linh**

---

# License

This repository is intended for academic and portfolio purposes only.

The source code may not be copied, redistributed, or used in other academic submissions without permission from the authors.

Copyright © 2026 Bui Thi Quynh Nhu and Le Phuong Uyen.

This repository is part of an undergraduate Information Technology Project.

All rights reserved.

---

# Acknowledgements

We would like to express our sincere gratitude to our supervisor for the continuous guidance and valuable support throughout this project.

Special thanks to Ton Duc Thang University and the Faculty of Information Technology for providing the academic environment and resources that made this project possible.

---

# Citation

### Project Repository

```bibtex
@misc{jobrecommendation2026,
  title={Personalized Job Recommendation System},
  author={Bui, Thi Quynh Nhu and Le Phuong Uyen},
  year={2026},
  howpublished={GitHub repository},
  url={https://github.com/emmybui/Intelligent-Job-Recommendation-System}
}
```
