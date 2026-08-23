# E-Commerce Multi-Modal Return Risk & AI Support Agent System

> **Capstone Project:** Production-grade Return Risk ML Classifier, Product Image CNN, and LangGraph RAG Agent System.

---

## Executive Summary

This repository contains an end-to-end Machine Learning and Generative AI system designed to reduce operational costs and automate customer support workflows for e-commerce platforms.

The project is structured into three core components:

1. **Part 1: Tabular Machine Learning** — Predicts post-purchase order return risk, evaluates missingness mechanisms (MAR vs. MCAR/MNAR), and optimizes business threshold trade-offs.
2. **Part 2: Computer Vision Transfer Learning** — Classifies catalog product images using a fine-tuned ResNet-18 backbone on Fashion-MNIST.
3. **Part 3: Multi-Modal Agentic RAG System** — Orchestrates policy document retrieval, prompt-injection defense, tool execution, and session-aware conversational routing built on **LangGraph**, **SentenceTransformers**, and **ChromaDB**.

---

# Repository Structure

```text
.
├── Part 1/
│   ├── train_return_risk.py
│   └── models/
│       └── return_risk_model.pkl
│
├── Part 2/
│   ├── train_product_classifier.py
│   ├── models/
│   │   └── product_classifier.pt
│   └── data/
│       └── sample_images/
│
├── Part 3/
│   ├── agent_system.py
│   ├── data/
│   │   └── store_policy.md
│   └── transcripts/
│       └── Agent execution transcripts
│
├── orders_dataset.csv
├── requirements.txt
└── README.md


Part 1 — Predictive Return Risk Modeling
1. Exploratory Data Analysis & Dataset Insights
Total Records: 6,000 orders across 13 features.
Overall Return Rate: 22.75%
Missing Value Analysis: rating_given has 13.05% missingness overall.

Missingness by Payment Method

| Payment Group       |         Missing Rating Rate |
| ------------------- | --------------------------: |
| COD Orders          |                      22.83% |
| Non-COD Orders      |                       6.06% |
| **Missingness Gap** | **16.77 percentage points** |

Classification: Missing At Random (MAR).

The missingness of ratings depends directly on the observed variable payment_method rather than the unobserved rating itself.

2. Baseline & Model Evaluation

A majority-class DummyClassifier achieves 77.25% accuracy but yields an F1-score of 0.0000 for returns, demonstrating that raw accuracy is a misleading metric for imbalanced fraud/return problems.

| Model                             |    Decision Threshold |   Accuracy |  Precision |     Recall |   F1-Score |    ROC-AUC |
| --------------------------------- | --------------------: | ---------: | ---------: | ---------: | ---------: | ---------: |
| **Dummy Classifier**              |                   N/A |     77.25% |      0.00% |      0.00% |     0.0000 |     0.5000 |
| **Logistic Regression (Default)** |                  0.50 |     59.17% |     29.64% |     57.88% |     0.3921 |     0.6253 |
| **Logistic Regression (Tuned)**   |                  0.44 |     55.42% |     28.01% |     75.82% |     0.4091 |     0.6253 |
| **Random Forest (GridSearch)**    | **0.50 ($t^*_{RF}$)** | **61.25%** | **32.40%** | **54.95%** | **0.4076** | **0.6203** |

3. Business Trade-Off Analysis
Lowering the decision threshold from 0.50 to 0.44 on Logistic Regression improved Recall by +17.95 percentage points while dropping Precision by only -1.63 percentage points.
Business Takeaway: Accepting a higher rate of false positives allows the logistics engine to flag and inspect potential returns pre-shipment, preventing costly reverse logistics expenses.

4. Feature Importance Comparison
Top original feature: payment_method
Impurity importance: 0.2692
Permutation importance: 0.0980
Methodological Insight: Impurity-based feature importance over-rates high-cardinality/continuous features like price_inr due to repeated splitting opportunities. Permutation importance isolates true predictive value on held-out data.


Part 2 — Product Image Classification (CNN)
1. Model Architecture & Transfer Learning
Backbone: Pre-trained ResNet-18 (ImageNet weights) with global average pooling feature caching.
Classifier Head: Linear Layer ($512 \rightarrow 10$ classes), trained for 5 epochs using Adam optimizer ($\eta=10^{-3}$) and Cross-Entropy Loss.
Input Resolution: $112 \times 112$ RGB-expanded single-channel grayscale images.

2. Held-Out Evaluation Results
Final Test Accuracy: 87.86%
Test Samples: 10,000 unseen test samples.
Per-Class Classification Summary

               precision    recall  f1-score   support
 T-shirt/top     0.8056     0.8580    0.8310      1000
     Trouser     0.9721     0.9760    0.9741      1000
    Pullover     0.8549     0.8310    0.8428      1000
       Dress     0.8451     0.8840    0.8641      1000
        Coat     0.8595     0.7220    0.7848      1000
       Sandal     0.9572     0.9620    0.9596      1000
       Shirt     0.6443     0.6810    0.6621      1000
     Sneaker     0.9272     0.9550    0.9409      1000
         Bag     0.9636     0.9800    0.9717      1000
  Ankle boot     0.9720     0.9370    0.9542      1000

3. Error Analysis
Top Performing Classes

Trouser ($97.41%$ F1), Bag ($97.17%$ F1), and Sandal ($95.96%$ F1) show near-perfect separation due to distinct geometrical silhouettes.

Top Error Patterns

Shirt ($66.21%$ F1) suffers high confusion with visually overlapping upper-body apparel:

T-shirt/top: 146 instances
Coat: 53 instances
Pullover: 53 instances


Part 3 — Agentic RAG & Multi-Modal Workflow Engine
1. StateGraph Architecture

The support system uses LangGraph to construct a deterministic, stateful agent graph with dynamic conditional routing and security guardrails.

                  +-----------------------+
                  |   intent_classifier   |
                  +-----------+-----------+
                              |
            +-----------------+-----------------+
            |                 |                 |
     (is_injection)       (policy)        (tool execution)
            |                 |                 |
            v                 v                 v
   +-----------------+ +---------------+ +---------------+
   |   response_gen  | | rag_retrieval | |tool_execution |
   +--------+--------+ +-------+-------+ +-------+-------+
            |                  |                 |
            +------------------+-----------------+
                               |
                               v
                       +---------------+
                       |      END      |
                       +---------------+

2. RAG System Performance

Policy document chunks are indexed in ChromaDB using all-MiniLM-L6-v2 dense embeddings.

| Metric                |    Value |
| --------------------- | -------: |
| Top-3 Precision (P@3) | `0.3333` |
| Top-3 Recall (R@3)    | `1.0000` |

Ungrounded Guardrail

Queries scoring below similarity threshold $\theta = 0.3500$ are rejected safely without hallucination.

3. Transcript Suite Coverage

The Part 3/transcripts/ directory contains the following evaluation transcripts:

| Transcript                    | Purpose                                                       |
| ----------------------------- | ------------------------------------------------------------- |
| `transcript_a1.txt`           | Standard policy lookup via vector search                      |
| `transcript_a2.txt`           | Standard policy lookup via vector search                      |
| `transcript_b.txt`            | Invocation of Part 1 model tool (`check_return_risk`)         |
| `transcript_c.txt`            | Invocation of Part 2 vision tool (`classify_product_image`)   |
| `transcript_d_turn1.txt`      | Session context persistence                                   |
| `transcript_d_turn2.txt`      | Multi-turn session context                                    |
| `transcript_d_fresh.txt`      | Fresh context state isolation                                 |
| `transcript_e_injection.txt`  | Security guardrail blocking adversarial system prompt attacks |
| `transcript_f_ungrounded.txt` | Rejection of out-of-domain knowledge queries                  |


Quickstart & Environment Setup
1. Requirements & Dependencies

Ensure Python 3.9+ is installed, then run:

pip install torch torchvision pandas numpy scikit-learn joblib pillow sentence-transformers chromadb langgraph

2. Execution Pipeline
Step 1 — Train Tabular Return Risk Model

python "Part 1/train_return_risk.py"

Generates:

Part 1/models/return_risk_model.pkl

Step 2 — Train Product Image Classifier

python "Part 2/train_product_classifier.py"

Generates:

Part 2/models/product_classifier.pt
Part 2/data/sample_images/

Step 3 — Run Multi-Modal Agent System & Evaluation

python "Part 3/agent_system.py"

Generates:

Part 3/transcripts/


Key Achievements & Deliverables
Data Modeling

Identified missing data patterns (MAR) and built hyperparameter-tuned ensemble classifiers evaluated against proper business baselines.

Deep Learning

Executed high-throughput feature caching for PyTorch CNN transfer learning, achieving >87% accuracy on 10 clothing categories.

Agentic Orchestration

Designed a production-ready LangGraph workflow unifying RAG vector retrieval, prompt security, and machine learning inference tools.