# AI Usage Disclosure Log — CO3133 (Group 13 — Shallow Learning)

**Course:** Deep Learning and Its Applications (CO3133) — Semester 261  
**Group:** Group 13 (Shallow Learning) — Trần Vĩnh Trường (2353263), Trịnh Vũ Thiên Bảo (2352112)  
**Instructor:** Lê Thành Sách

---

## Assignment 1 — Fashion-MNIST 5-Model Comparative Study

* **Tool:** Google Gemini
* **Used by:** Trịnh Vũ Thiên Bảo (2352112)
* **Time / Stage:** October–December 2026 — Implementation, debugging, and report/slide compilation
* **Purpose:** Concept clarification (LSTM row-sequence tensor shapes, ViT patch embeddings, Macro vs. Weighted F1), debugging PyTorch evaluation utilities, generating summary charts, and structuring the report, slides, and HTML pages.
* **Affected Sections / Files:** `pymodels.py`, `utils.py`, `assignment1.ipynb`, `reports/assignment1_report.pdf`, `assignment1.html`, `index.html`
* **Representative Prompt Summary:** Reviewed tensor shapes for `LSTMnet` and `ViTpreprocess`; debugged evaluation dictionary handling and CUDA timing; compiled official held-out `test_loader` metrics, training curves, and error taxonomy into the CO3133 report format.
* **How Output Was Edited & Verified:** All five models (`LinearModel`, `MLP`, `ConvNet`, `LSTMnet`, `VisionTransformer`) were implemented, trained, and evaluated independently on a Google Colab NVIDIA T4 GPU (`seed = 67`). Every accuracy, Macro-F1, parameter count, confusion matrix entry, and runtime was cross-checked directly against live notebook outputs and official PyTorch/scikit-learn documentation.
* **Responsible Member:** Trịnh Vũ Thiên Bảo (2352112)
* **Verification Sources:** PyTorch official documentation (`torch.nn`, `torch.optim`), `scikit-learn` metrics documentation, CO3133 Course Project Handbook, and direct Colab T4 execution logs.

---

## Assignment 2 — GoEmotions 28-Class Multi-Label Emotion Classification

* **Tool:** Google Gemini
* **Used by:** Trịnh Vũ Thiên Bảo (2352112)
* **Time / Stage:** November–December 2026 — EDA review, Trainer pipeline check, error analysis, and report/slide compilation
* **Purpose:** Concept clarification (`BCEWithLogitsLoss`, Macro vs. Micro F1 under 165.9× imbalance, sigmoid threshold calibration), reviewing train-only duplicate conflict resolution and emoji demojization logic, generating diagnostic plots, and formatting the report, slides, and HTML page.
* **Affected Sections / Files:** `assignment2.ipynb`, `reports/assignment2_report.pdf`, `assignment2.html`, `index.html`
* **Representative Prompt Summary:** Reviewed multi-label deduplication (`group_labels`) and emoji normalization (`emoji.demojize`), analyzed threshold sweep trade-offs (`τ ∈ [0.1, 0.7]`), and compiled official test-set 28-class results into the CO3133 report and presentation slides.
* **How Output Was Edited & Verified:** All preprocessing, TF-IDF baseline fitting, FP16 fine-tuning (`distilbert-base-cased` and `bert-base-cased`), threshold sweeps, and final official test evaluations were executed independently in Google Colab. Every reported metric, per-class Precision/Recall/F1, token percentile, parameter count, and runtime was verified directly against `assignment2.ipynb` execution logs.
* **Responsible Member:** Trịnh Vũ Thiên Bảo (2352112)
* **Verification Sources:** Hugging Face Transformers documentation (`Trainer`, `AutoModelForSequenceClassification`), `scikit-learn` documentation, GoEmotions ACL 2020 paper (Demszky et al.), CO3133 Course Project Handbook, and direct Colab execution logs.

---

## Statement of Responsibility
All AI-assisted suggestions were critically reviewed, edited, and verified by Group 13. No experimental results, datasets, or citations were fabricated, and every member understands and can explain the submitted code, methodology, and findings.