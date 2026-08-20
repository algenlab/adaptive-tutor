"""Create the non-sensitive course PDF used to verify the Phase 0 upload flow."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


OUTPUT = Path(__file__).parent / "fixtures" / "pca-svm-lecture-notes.pdf"


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=22 * mm,
        bottomMargin=22 * mm,
        title="Machine Learning Review: PCA and SVM",
    )
    story = [
        Paragraph("Machine Learning Review: PCA and SVM", styles["Title"]),
        Spacer(1, 10),
        Paragraph("Purpose", styles["Heading2"]),
        Paragraph(
            "This short course note is a non-sensitive fixture for the AdaptiveTutor "
            "Phase 0 upload, retrieval, tutoring, quiz, and planning baseline.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph("Principal Component Analysis (PCA)", styles["Heading2"]),
        Paragraph(
            "PCA transforms correlated features into orthogonal principal components. "
            "The first component captures the greatest variance; subsequent components "
            "capture the greatest remaining variance under orthogonality constraints.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph("Support Vector Machines (SVM)", styles["Heading2"]),
        Paragraph(
            "An SVM selects a separating hyperplane with the largest margin between "
            "classes. Support vectors are the training examples closest to the decision "
            "boundary. Kernels allow nonlinear decision boundaries in the original feature space.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph("Review prompts", styles["Heading2"]),
        Paragraph(
            "1. Why does PCA require centered features? 2. How does explained variance "
            "guide the number of components? 3. What does the SVM margin represent? "
            "4. When should a nonlinear kernel be considered?",
            styles["BodyText"],
        ),
    ]
    document.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    main()
