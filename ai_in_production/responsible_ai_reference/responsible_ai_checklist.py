# A simple responsible AI checklist for every project:

checklist = {
    "data_audit":         "Have you checked training data for historical bias?",
    "fairness_metrics":   "Have you measured performance across demographic groups?",
    "explainability":     "Can you explain individual predictions to affected users?",
    "human_review":       "Is there a human review process for high-stakes decisions?",
    "feedback_mechanism": "Can users appeal or flag incorrect decisions?",
    "monitoring":         "Is there ongoing monitoring for performance degradation?",
    "documentation":      "Is the model's purpose, limitations, and data documented?",
}

for item, question in checklist.items():
    print(f"[ ] {item}: {question}")
