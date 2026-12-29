import os
import sys

# Automatically add your project root folder to Python's search path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.dataset import get_data_loaders
from src.model import create_plant_disease_model
def train_model():
    """
    Handles the complete model training pipeline with callbacks for 
    Model Checkpointing, Early Stopping, and Learning Rate Reduction.
    """
    # Configuration parameters
    DATA_DIR = "dataset/plants"
    MODEL_DIR = "model"
    MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "plant_disease_model.h5")
    
    BATCH_SIZE = 32
    IMG_SIZE = (224, 224)
    EPOCHS = 15
    
    # Ensure necessary directories exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    if not os.path.exists(DATA_DIR):
        print(f"[ERROR] Dataset directory not found at '{DATA_DIR}'. Please ensure your PlantVillage dataset is placed there.")
        return

    print("[INFO] Loading and preprocessing dataset...")
    train_dataset, val_dataset, class_names = get_data_loaders(
        data_dir=DATA_DIR, 
        batch_size=BATCH_SIZE, 
        img_size=IMG_SIZE
    )
    
    num_classes = len(class_names)
    print(f"[INFO] Initializing model architecture for {num_classes} classes...")
    
    # Initialize the EfficientNet model
    model = create_plant_disease_model(num_classes=num_classes, img_size=IMG_SIZE, fine_tune=False)
    
    # Setup training callbacks
    callbacks = [
        # Save the model only when validation accuracy improves
        ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        # Stop training early if validation loss stops improving to prevent overfitting
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    print("[INFO] Starting model training loop...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    print(f"[SUCCESS] Training complete! Best model successfully saved to '{MODEL_SAVE_PATH}'.")
    return history

if __name__ == "__main__":
    train_model()