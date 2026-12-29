import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model

class GradCAM:
    def __init__(self, model, layer_name):
        """
        Initializes the Grad-CAM generator.
        
        Args:
            model: The trained TensorFlow model.
            layer_name: The name of the convolutional layer to visualize 
                        (usually the last conv layer in the network).
        """
        self.model = model
        self.layer_name = layer_name
        
        # Create a grad-CAM model that maps the input image to the outputs of 
        # the target convolutional layer and the final prediction layer
        self.grad_model = Model(
            inputs=[self.model.inputs],
            outputs=[self.model.get_layer(self.layer_name).output, self.model.output]
        )

    def generate_heatmap(self, img_array, class_index=None):
        """
        Generates the Grad-CAM heatmap for a given image array.
        """
        # Use GradientTape to record operations for automatic differentiation
        with tf.GradientTape() as tape:
            # Get the outputs of the target layer and the model predictions
            conv_outputs, predictions = self.grad_model(img_array)
            
            # If class_index is not specified, use the top predicted class
            if class_index is None:
                class_index = tf.argmax(predictions[0])
                
            # Get the gradient of the output neuron (top predicted class) 
            # with respect to the output feature map of the target layer
            loss = predictions[:, class_index]
            
        # Compute gradients of the loss with respect to the target layer feature map
        grads = tape.gradient(loss, conv_outputs)
        
        # Mean intensity of the gradient over a specific feature map channel
        # obtaining the gradient weights
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Multiply each channel in the feature map array by 'pooled_grads' 
        # and apply ReLU to filter out negative intensities (only positive influence matters)
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        # Convert to numpy for OpenCV processing
        return heatmap.numpy()

    def overlay_heatmap(self, img_path, heatmap, alpha=0.6, colormap=cv2.COLORMAP_JET):
        """
        Overlays the generated heatmap onto the original image.
        """
        # Load original image using OpenCV
        img = cv2.imread(img_path)
        
        # Resize heatmap to original image size
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Normalize heatmap to 0-255 range and convert to uint8
        heatmap = np.uint8(255 * heatmap)
        
        # Apply colormap (JET is standard for heatmaps: Blue=low, Red=high activation)
        heatmap_color = cv2.applyColorMap(heatmap, colormap)
        
        # Create superimposition overlay
        superimposed_img = heatmap_color * alpha + img
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
        
        return superimposed_img

def preprocess_image(img_path, img_size=(224, 224)):
    """
    Loads and preprocesses an image for model prediction.
    """
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=img_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array) # Important for EfficientNet
    return img_array

# --- Helper function to run visualization ---
def visualize_gradcam(img_path, model_path="model/plant_disease_model.h5"):
    """
    Loads model, generates Grad-CAM, and displays result.
    For EfficientNetB3, the last conv layer is usually 'top_conv'.
    """
    if not tf.io.gfile.exists(model_path):
        print(f"[ERROR] Model not found at {model_path}. Please train first.")
        return

    model = tf.keras.models.load_model(model_path)
    
    # Initialize Grad-CAM with the last convolutional layer name for EfficientNetB3
    cam = GradCAM(model, layer_name='top_conv')
    
    # Preprocess image
    img_array = preprocess_image(img_path)
    
    # Generate heatmap
    heatmap = cam.generate_heatmap(img_array)
    
    # Overlay heatmap
    superimposed_img = cam.overlay_heatmap(img_path, heatmap)

    # Display results using matplotlib
    original_img = cv2.imread(img_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(original_img)
    plt.imshow(superimposed_img, alpha=0.5) # Overlay with transparency
    plt.title('Grad-CAM Heatmap')
    plt.axis('off')
    
    plt.show()

if __name__ == "__main__":
    # Example usage: Replace with path to a test image from your dataset
    # e.g., r"dataset\plantvillage\Potato___Early_blight\001187a0-57ab-4327-afa9-fefd2174f2d2___RS_Early.B 8177.JPG"
    SAMPLE_IMAGE_PATH = "path_to_your_test_image.jpg" 
    
    if "path_to_your_test_image" in SAMPLE_IMAGE_PATH:
        print("[NOTE] Please update SAMPLE_IMAGE_PATH in src/gradcam.py with a real image path to test.")
    else:
        visualize_gradcam(SAMPLE_IMAGE_PATH)