import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

def create_plant_disease_model(num_classes, img_size=(224, 224), fine_tune=False):
    """
    Builds a Transfer Learning model using EfficientNet-B3 as the feature extractor
    and a custom classification head for plant disease detection.
    """
    
    # 1. Load the pre-trained EfficientNet-B3 base model (excluding top classification layers)
    base_model = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(img_size[0], img_size[1], 3)
    )

    # 2. Freeze or Unfreeze the base model for fine-tuning
    if fine_tune:
        # Unfreeze the last 20 layers for fine-tuning
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        print("[INFO] Model set to Fine-Tuning mode (last 20 layers unfrozen).")
    else:
        # Freeze all base model layers initially
        base_model.trainable = False
        print("[INFO] Model set to Feature Extraction mode (base layers frozen).")

    # 3. Build the custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='avg_pool')(x)
    x = Dropout(0.4, name='dropout_regularization')(x)
    x = Dense(512, activation='relu', name='dense_hidden')(x)
    x = Dropout(0.3, name='dropout_hidden')(x)
    
    # Final output layer with Softmax activation for multi-class classification
    outputs = Dense(num_classes, activation='softmax', name='output_layer')(x)

    # 4. Combine into final Model
    model = Model(inputs=base_model.input, outputs=outputs, name="PlantDisease_EfficientNetB3")

    # 5. Compile the Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )

    return model

if __name__ == "__main__":
    # Quick test initialization for 38 PlantVillage classes
    dummy_model = create_plant_disease_model(num_classes=38)
    dummy_model.summary()
    print("[SUCCESS] Model architecture compiled successfully!")