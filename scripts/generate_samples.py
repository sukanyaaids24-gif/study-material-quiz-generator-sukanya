"""Generate sample multi-page PDF and DOCX study documents for testing and demos."""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_documents"


def create_sample_pdf() -> Path:
    pdf_path = SAMPLE_DIR / "machine_learning_fundamentals.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)

    pages = [
        (
            "Page 1: Introduction to Supervised and Unsupervised Learning",
            [
                "Machine learning enables computer systems to learn patterns from data without explicit rules.",
                "In supervised learning, models learn a mapping from input features X to labeled targets y.",
                "Classification predicts discrete class labels (such as spam vs. non-spam), while regression",
                "predicts continuous numerical values (such as house prices or temperature).",
                "In unsupervised learning, algorithms discover hidden structure in unlabeled data.",
                "Common unsupervised tasks include k-means clustering and Principal Component Analysis (PCA).",
            ],
        ),
        (
            "Page 2: Gradient Descent and Loss Optimization",
            [
                "Training a parametric model minimizes a loss function L(theta) over training examples.",
                "Mean Squared Error (MSE) is standard for regression, whereas Cross-Entropy Loss is standard",
                "for multi-class and binary classification tasks.",
                "Gradient descent updates parameters iteratively opposite the gradient: theta = theta - alpha * grad(L).",
                "The learning rate alpha controls step size: too large a value causes divergence, while too",
                "small a value slows convergence. Stochastic Gradient Descent (SGD) computes gradients on mini-batches.",
            ],
        ),
        (
            "Page 3: Overfitting, Generalization, and Regularization",
            [
                "Overfitting occurs when a model memorizes noise in the training set and performs poorly on",
                "unseen test data (high variance, low bias). Underfitting occurs when a model is too simple",
                "to capture underlying patterns (high bias).",
                "Regularization discourages overly complex weights: L2 regularization (Ridge) adds lambda * ||w||_2^2,",
                "shrinking weights smoothly, while L1 regularization (Lasso) adds lambda * ||w||_1 and induces sparsity.",
                "Cross-validation splits data into k folds to estimate generalization performance reliably.",
            ],
        ),
    ]

    for title, lines in pages:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(54, 740, title)
        c.setFont("Helvetica", 11)
        y = 705
        for line in lines:
            c.drawString(54, y, line)
            y -= 22
        c.showPage()

    c.save()
    return pdf_path


def create_sample_docx() -> Path:
    docx_path = SAMPLE_DIR / "neural_networks_notes.docx"
    doc = DocxDocument()

    doc.add_heading("Neural Networks and Deep Learning Lecture Notes", level=1)
    doc.add_heading("1. Artificial Neurons and Activation Functions", level=2)
    doc.add_paragraph(
        "A perceptron computes a weighted sum z = w^T x + b and applies a non-linear activation function. "
        "Non-linear activations are essential because stacking purely linear layers collapses into a single "
        "linear transformation."
    )
    doc.add_paragraph(
        "ReLU (Rectified Linear Unit), defined as f(z) = max(0, z), mitigates the vanishing gradient problem "
        "for positive activations and is computationally inexpensive. Sigmoid maps values into (0, 1) and is "
        "frequently used in binary output layers, while Softmax converts logits into a probability distribution."
    )

    doc.add_page_break()
    doc.add_heading("2. Backpropagation and Training Stability", level=2)
    doc.add_paragraph(
        "Backpropagation applies the chain rule of calculus backward from the output loss to compute exact "
        "partial derivatives with respect to every weight and bias in the network."
    )
    doc.add_paragraph(
        "Batch Normalization normalizes layer inputs across each mini-batch to stabilize training and allow "
        "higher learning rates. Dropout randomly zeroes a fraction p of hidden units during training to reduce "
        "co-adaptation and prevent overfitting."
    )

    doc.save(str(docx_path))
    return docx_path


if __name__ == "__main__":
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    p1 = create_sample_pdf()
    p2 = create_sample_docx()
    print(f"Generated: {p1.name}, {p2.name}")
