import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from dataset import get_data_loaders

def evaluate_model():
    """
    Loads the trained plant disease model, computes classification metrics,
    and plots a normalized confusion matrix.
    """
    DATA_DIR = "dataset/plantvillage/"
    MODEL_PATH = "model/plant_disease_model.h5"
    
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Trained model not found at '{MODEL_PATH}'. Please run 'train.py' first.")
        return

    print("[INFO] Loading validation dataset for evaluation...")
    _, val_dataset, class_names = get_data_loaders(data_dir=DATA_DIR)
    
    print(f"[INFO] Loading trained model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print("[INFO] Generating predictions on validation dataset...")
    y_true = []
    y_pred = []
    
    for images, labels in val_dataset:
        predictions = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate overall metrics
    print("\n[INFO] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Compute Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot Confusion Matrix Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=False, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=class_names, 
        yticklabels=class_names
    )
    plt.title('Plant Disease Detection - Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('Actual Class', fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    
    # Save confusion matrix figure
    os.makedirs("model", exist_ok=True)
    plot_path = "model/confusion_matrix.png"
    plt.savefig(plot_path, dpi=300)
    print(f"[SUCCESS] Confusion matrix plot saved successfully to '{plot_path}'!")
    plt.show()

if __name__ == "__main__":
    evaluate_model()