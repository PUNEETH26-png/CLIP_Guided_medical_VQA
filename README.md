# CLIP-Guided Medical Visual Question Answering

A multimodal Medical Visual Question Answering (MedVQA) framework that combines medical image representations and clinical report representations through CLIP-style contrastive learning. The learned multimodal features are used as **soft prompts** for BioGPT to generate both medical answers and natural language explanations.

---

# Overview

This project follows a two-stage training pipeline.

### Stage 1 — Image-Report Representation Learning

A CLIP-style framework is trained to align chest X-ray images with their corresponding radiology reports.

* **Image Encoder:** MedViT
* **Text Encoder:** BioBERT
* Image and report features are projected into a shared embedding space using learnable projection heads.
* Only the higher layers of MedViT and BioBERT are fine-tuned while earlier layers remain frozen.

The resulting image and report embeddings capture clinically meaningful multimodal representations.

---

### Stage 2 — Medical VQA

The learned multimodal embeddings are reused for downstream Medical Visual Question Answering.

Instead of directly concatenating image features with the language model input, the projected image and report embeddings are used as **soft prompts** for BioGPT.

The model is trained to perform two tasks simultaneously:

* Medical answer generation
* Natural language explanation generation

---

# Model Architecture

```text
                    Chest X-ray
                         │
                      MedViT
                         │
                  Image Embeddings
                         │
                         │
Radiology Report ──► BioBERT
                         │
                  Report Embeddings
                         │
          CLIP-style Contrastive Learning
                         │
           Joint Multimodal Representation
                         │
                 Projection Layers
                         │
                 Soft Prompt Tokens
                         │
                     BioGPT
                   /         \
                  /           \
        Medical Answer    Explanation
```

---

# Key Features

* CLIP-style multimodal representation learning
* MedViT based visual feature extraction
* BioBERT based medical text encoding
* Soft-prompt conditioning of BioGPT
* Joint learning of answer generation and explanation generation
* Modular PyTorch implementation
* Automatic evaluation using multiple language generation metrics

---

# Training Pipeline

## CLIP Training

The CLIP model learns aligned image-report representations by

* extracting image features using MedViT
* extracting report embeddings using BioBERT
* projecting both modalities into a shared embedding space
* optimizing multimodal alignment

---

## QnA Training

The trained CLIP model is frozen and reused.

The generated image and report embeddings are projected into BioGPT's embedding space and prepended as soft prompts.

Two objectives are optimized jointly.

### Medical Answer Generation

Given

* image
* report
* clinical question

the model generates the corresponding answer.

### Explanation Generation

The same multimodal representation is used to generate a natural language explanation describing the reasoning behind the predicted answer.

---

# Models Used

| Component            | Model                           |
| -------------------- | ------------------------------- |
| Image Encoder        | MedViT                          |
| Text Encoder         | BioBERT                         |
| Language Model       | BioGPT                          |
| Multimodal Alignment | CLIP-style Contrastive Learning |

---

# Evaluation

Generated answers and explanations are evaluated using

* BLEU-1
* BLEU-2
* BLEU-3
* BLEU-4
* ROUGE-1
* ROUGE-2
* ROUGE-L
* METEOR
* BERTScore

---

# Repository Structure

```text
.
├── training_scripts/
│   ├── CLIP_train.py
│   └── QnA_train.py
│
├── eval/
│   ├── evaluation_answer.py
│   ├── evaluation_metrics.py
│   └── qnahead_eval.py
│
└── REPORT.pdf
```

---

# Technologies

* Python
* PyTorch
* Hugging Face Transformers
* MedViT
* BioBERT
* BioGPT

---

# Future Improvements

* End-to-end joint training instead of staged training
* Larger vision-language foundation models
* Improved multimodal fusion mechanisms
* Retrieval-Augmented Generation (RAG)
* Distributed multi-GPU training

---

# Author

**Puneeth Raj**

M.Tech, Computer Science and Engineering

Indian Institute of Technology Kharagpur
