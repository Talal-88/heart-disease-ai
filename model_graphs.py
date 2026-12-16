import matplotlib.pyplot as plt
import numpy as np

# Model accuracy values from your results
models = ["Logistic Regression", "Random Forest", "Tuned Random Forest"]
accuracies = [96.5, 99.0, 99.5]

# -----------------------------
# FIGURE 4: Model Accuracy Comparison
# -----------------------------
plt.figure()
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(90, 100)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("figure4_model_accuracy.png")
plt.show()


# -----------------------------
# FIGURE 5: Tuned Random Forest Confusion Matrix
# -----------------------------
confusion_matrix = np.array([[82, 1],
                             [0, 117]])

plt.figure()
plt.imshow(confusion_matrix)
plt.title("Confusion Matrix - Tuned Random Forest")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks([0, 1], ["No Disease", "Disease"])
plt.yticks([0, 1], ["No Disease", "Disease"])

for i in range(confusion_matrix.shape[0]):
    for j in range(confusion_matrix.shape[1]):
        plt.text(j, i, confusion_matrix[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("figure5_confusion_matrix.png")
plt.show()

print("Model graphs generated successfully!")