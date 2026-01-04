# 🇹🇷 Turkish mBART-50 News Summarizer: Semantic Optimization

A high-performance **Transformer-based abstractive summarization model** fine-tuned for **Turkish news**.  
It is optimized to produce **concise, semantically faithful summaries** from long-form journalistic text, prioritizing **meaning coherence** (ROUGE/semantic quality) over purely minimizing token-level loss.

---

## 🔗 Quick Links

- **Fine-tuned model (Hugging Face):** https://huggingface.co/jamil226/turkish-mbart-summarizer
- **Dataset (Hugging Face Datasets):** https://huggingface.co/datasets/jamil226/turkish_news_dataset

---

## 📌 Model Details

- **Developed by:** Muhammad Jamil (`jamil226`)
- **Architecture:** mBART-50 Large (Seq2Seq)
- **Base model:** `facebook/mbart-large-50`
- **Language:** Turkish (`tr`)
- **Fine-tuning data:** Turkish News Summarization Master Corpus (TNSMC)

---

## 🎯 Intended Use

Best suited for:

- **Automated journalism:** generating lead-ins / short summaries for Turkish news platforms
- **Academic research:** a strong baseline for Turkish abstractive summarization experiments
- **Content aggregation:** rapid condensation of large Turkish news articles for faster reading

---

## 📈 Training Progress (20 Epochs)

In summarization, **ROUGE trends** often correlate better with perceived summary quality than validation loss alone.  
After early stabilization, validation loss may increase while ROUGE improves—commonly interpreted as a shift toward **semantic refinement**.

| Stage    | Epoch | Train Loss | Val Loss | ROUGE-1 | ROUGE-Lsum |
| -------- | ----- | ---------- | -------- | ------- | ---------- |
| Initial  | 1     | 2.8768     | 2.6416   | 23.26   | 20.09      |
| Stable   | 5     | 2.1822     | 2.4883   | 25.62   | 22.31      |
| Advanced | 10    | 1.0560     | 3.0150   | 30.32   | 26.85      |
| Peak     | 20    | 0.2659     | 3.7714   | 32.75   | 29.13      |

**Analytic note:** The post-Epoch-5 divergence in validation loss can reflect the model moving beyond token-level alignment toward higher-level **abstractive synthesis**, improving semantic structure and coherence.

---

## ⚙️ Technical Specifications

### Infrastructure

- **GPU:** NVIDIA RTX 5000 (64GB GDDR6)
- **Framework:** PyTorch 2.9.1, Transformers 4.57.3

### Training Parameters

- **Batch size:** 8 (per device)
- **Learning rate:** 2e-5 (with weight decay)
- **Max input length:** 1024 tokens
- **Max output length:** 128 tokens

---

## 🧪 Minimal Usage (One Snippet)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("jamil226/turkish-mbart-summarizer")
model = AutoModelForSeq2SeqLM.from_pretrained("jamil226/turkish-mbart-summarizer")

text = "Türkiye'nin teknoloji ekosistemi, yeni nesil girişimlerle küresel pazarda büyümeye devam ediyor..."
inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)

summary_ids = model.generate(inputs["input_ids"], num_beams=4, max_length=128, early_stopping=True)
print(tokenizer.decode(summary_ids[0], skip_special_tokens=True))
```

## 📄 Citation

If you use this model or build upon it, please cite the following work:

```bibtex
@misc{jamil2026turkishmbart,
  author       = {Jamil, Muhammad},
  title        = {Turkish mBART-50 News Summarizer: Semantic Optimization},
  year         = {2026},
  publisher    = {Hugging Face},
  journal      = {Hugging Face Model Hub},
  howpublished = {https://huggingface.co/jamil226/turkish-mbart-summarizer}
}
```

## 📰 Dataset: Turkish News Summarization Master Corpus (TNSMC)

A curated **Turkish news summarization dataset** designed to support **abstractive summarization research** and the fine-tuning of **Seq2Seq and Transformer-based models**.

- **Dataset link:** https://huggingface.co/datasets/jamil226/turkish_news_dataset
- **Size:** 15,186 news articles
- **Columns:** `title`, `body`, `source`
- **Sources included:** Sözcü, TRT Haber, Milliyet
- **Format:** CSV / tabular (served via Hugging Face Datasets)

All articles were collected from **publicly available news websites** and processed for academic research use.

---

### 📊 Dataset Composition

| Source    | Identifier | Articles   | Fields              |
| --------- | ---------- | ---------- | ------------------- |
| Sözcü     | msozcu     | 10,000     | title, body, source |
| TRT Haber | trthaber   | 5,000      | title, body, source |
| Milliyet  | milliyet   | 186        | title, body, source |
| **Total** | —          | **15,186** | —                   |

A `source` field is retained to enable **provenance-aware analysis** and cross-outlet comparisons.

---

### 🚀 Typical Use Cases

- **Abstractive summarization benchmarking** on real-world Turkish news
- **Editorial style comparison** across different Turkish media outlets
- **Cross-domain and cross-source generalization** studies
- **Turkish morphology and subword modeling** research for agglutinative languages
- **Zero-shot evaluation** of multilingual LLMs on authentic Turkish prose

---

### ⚖️ Ethics & Disclaimer

- The dataset is compiled exclusively from **publicly available news articles**.
- Intellectual property remains with the original publishers: **TRT Haber, Sözcü, and Milliyet**.
- Released **strictly for non-commercial academic and educational use**, in accordance with **fair-use principles**.

---
