import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory

def get_data_loaders(data_dir, batch_size=32, img_size=(224, 224), validation_split=0.2):
    """
    Creates optimized TensorFlow training and validation data pipelines 
    with automatic data augmentation.
    """
    
    # 1. Training Dataset with Validation Split
    train_dataset = image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="training",
        seed=123,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='categorical'
    )

    # 2. Validation Dataset
    val_dataset = image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="validation",
        seed=123,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='categorical'
    )

    class_names = train_dataset.class_names
    print(f"[INFO] Found {len(class_names)} unique disease/plant classes.")

    # 3. Define Data Augmentation Sequential Model
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ])

    AUTOTUNE = tf.data.AUTOTUNE

    train_dataset = train_dataset.map(
        lambda x, y: (data_augmentation(x, training=True), y), 
        num_parallel_calls=AUTOTUNE
    )

    train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
    val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

    return train_dataset, val_dataset, class_names