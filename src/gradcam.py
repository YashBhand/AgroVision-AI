
import tensorflow as tf
import numpy as np
import cv2


def generate_gradcam(model, image_array):
    """
    Generate a Grad-CAM heatmap using the final
    convolutional layer of the nested MobileNetV2 model.
    """

    # Access the nested MobileNetV2 model
    base_model = model.get_layer("mobilenetv2_1.00_224")

    # Access its final convolutional layer
    last_conv_layer = base_model.get_layer("out_relu")

    # Create a feature extractor inside MobileNetV2
    feature_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    # Get the existing classification layers
    rescaling_layer = model.get_layer("rescaling")
    pooling_layer = model.get_layer("global_average_pooling2d")
    dropout_layer = model.get_layer("dropout")
    dense_layer = model.get_layer("dense")

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        # Apply the same preprocessing as the original model
        preprocessed_image = rescaling_layer(image_tensor)

        # Extract convolutional features
        conv_outputs, base_output = feature_model(
            preprocessed_image,
            training=False
        )

        # Pass features through the original classifier
        x = pooling_layer(base_output)
        x = dropout_layer(x, training=False)
        predictions = dense_layer(x)

        predicted_class = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_class]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients could not be calculated."
        )

    # Average gradients across spatial dimensions
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    # Weight feature maps using gradients
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # Keep positive contributions
    heatmap = tf.maximum(heatmap, 0)

    # Normalize heatmap
    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / max_value,
        tf.zeros_like(heatmap)
    )

    return heatmap.numpy()


def create_gradcam_overlay(original_image, heatmap, alpha=0.4):
    """
    Overlay the Grad-CAM heatmap on the original image.
    """

    original_image = np.array(
        original_image.convert("RGB")
    )

    heatmap_resized = cv2.resize(
        heatmap,
        (original_image.shape[1], original_image.shape[0])
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_image,
        1 - alpha,
        colored_heatmap,
        alpha,
        0
    )

    return overlay
