import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# ==========================================
# 1. LOAD THE MNIST DATASET
# ==========================================

print("\nLoading MNIST Dataset...")

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Training Images:", x_train.shape)
print("Testing Images:", x_test.shape)


# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

print("\nPreprocessing Images...")

x_train = x_train / 255.0
x_test = x_test / 255.0

# Add channel dimension for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)


# ==========================================
# 3. CREATE CNN MODEL
# ==========================================

print("\nCreating CNN Model...")

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        64, activation='relu'
    ),

    tf.keras.layers.Dense(
        10, activation='softmax'
    )

])


# ==========================================
# 4. COMPILE THE MODEL
# ==========================================

model.compile(

    optimizer='adam',

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']

)


# ==========================================
# 5. TRAIN THE MODEL
# ==========================================

print("\n========== MODEL TRAINING ==========\n")

history = model.fit(

    x_train,

    y_train,

    epochs=5,

    batch_size=64

)


# ==========================================
# 6. EVALUATE THE MODEL
# ==========================================

print("\n========== MODEL EVALUATION ==========\n")

loss, accuracy = model.evaluate(
    x_test,
    y_test
)

print("\n========== MODEL PERFORMANCE ==========")

print("Test Accuracy:", accuracy * 100, "%")

print("Test Loss:", loss)


# ==========================================
# 7. SAVE THE TRAINED MODEL
# ==========================================

model.save("mnist_cnn_model.keras")

print("\nModel saved successfully!")



# ==========================================
# 8. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 6),
    history.history['accuracy'],
    marker='o',
    linewidth=2,
    label='Training Accuracy'
)

plt.title("CNN Model Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(range(1, 6))
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("accuracy_graph.png", dpi=300)

plt.show()

plt.close()



# ==========================================
# 9. LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 6),
    history.history['loss'],
    marker='o',
    linewidth=2,
    label='Training Loss'
)

plt.title("CNN Model Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(range(1, 6))
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("loss_graph.png", dpi=300)

plt.show()

plt.close()


# ==========================================
# 10. RANDOM MNIST IMAGE TESTING
# ==========================================

print("\n========== RANDOM IMAGE TESTING ==========\n")

random_indices = np.random.choice(
    len(x_test),
    10,
    replace=False
)

predictions = model.predict(
    x_test[random_indices],
    verbose=0
)

plt.figure(figsize=(12, 6))

correct_predictions = 0

for i in range(10):

    predicted_digit = np.argmax(predictions[i])

    actual_digit = y_test[random_indices[i]]

    if predicted_digit == actual_digit:
        correct_predictions += 1

    plt.subplot(2, 5, i + 1)

    plt.imshow(
        x_test[random_indices[i]].squeeze(),
        cmap='gray'
    )

    plt.title(
        f"Actual: {actual_digit}\nPredicted: {predicted_digit}",
        color='green' if actual_digit == predicted_digit else 'red'
    )

    plt.axis('off')

plt.suptitle("Random MNIST Image Predictions")

plt.tight_layout()

plt.savefig(
    "random_predictions.png",
    dpi=300
)

plt.close()

print("Random prediction graph saved successfully!")

print(
    "Correct predictions:",
    correct_predictions,
    "/ 10"
)


# ==========================================
# 11. CUSTOM IMAGE PREPROCESSING
# ==========================================

def preprocess_custom_image(image_path):

    # Open image and convert to grayscale
    img = Image.open(image_path).convert('L')

    img_array = np.array(img)

    # Invert image if background is white
    if np.mean(img_array) > 127:

        img_array = 255 - img_array

    # Remove light background noise
    img_array[img_array < 30] = 0

    # Find digit boundaries
    coordinates = np.argwhere(img_array > 30)

    if len(coordinates) == 0:

        raise ValueError(
            "No handwritten digit detected!"
        )

    y_min, x_min = coordinates.min(axis=0)

    y_max, x_max = coordinates.max(axis=0)

    # Crop the digit
    digit = img_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    # Resize while maintaining aspect ratio
    digit_img = Image.fromarray(digit)

    digit_img.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Create 28x28 black background
    canvas = Image.new(
        'L',
        (28, 28),
        0
    )

    # Place digit at the centre
    x_offset = (28 - digit_img.width) // 2

    y_offset = (28 - digit_img.height) // 2

    canvas.paste(
        digit_img,
        (x_offset, y_offset)
    )

    # Normalize image
    processed = np.array(canvas) / 255.0

    # Reshape for CNN
    processed = processed.reshape(
        1, 28, 28, 1
    )

    return processed, canvas


# ==========================================
# 12. CUSTOM IMAGE PREDICTION
# ==========================================

print("\n========== CUSTOM IMAGE TESTING ==========\n")

image_path = input(
    "Enter your handwritten digit image path (press Enter to skip): "
).strip().strip('"')

if image_path:

    if os.path.exists(image_path):

        try:

            custom_image, display_image = preprocess_custom_image(
                image_path
            )

            # Predict digit
            prediction = model.predict(
                custom_image,
                verbose=0
            )

            predicted_digit = np.argmax(
                prediction[0]
            )

            confidence = np.max(
                prediction[0]
            ) * 100

            print("\n========== PREDICTION RESULT ==========")

            print(
                "Predicted Digit:",
                predicted_digit
            )

            print(
                "Model Confidence:",
                round(confidence, 2),
                "%"
            )

            # Display and save custom prediction
            plt.figure(figsize=(5, 5))

            plt.imshow(
                display_image,
                cmap='gray'
            )

            plt.title(
                f"Predicted Digit: {predicted_digit}\n"
                f"Confidence: {confidence:.2f}%"
            )

            plt.axis('off')

            plt.tight_layout()

            plt.savefig(
                "custom_prediction.png",
                dpi=300
            )

            plt.close()

            print(
                "Custom prediction image saved successfully!"
            )

        except Exception as e:

            print(
                "Image processing error:",
                e
            )

    else:

        print(
            "Image file not found! Check the image path."
        )

else:

    print("Custom image testing skipped.")


# ==========================================
# 13. FINAL OUTPUT
# ==========================================

print("\n======================================")

print("CNN IMAGE CLASSIFICATION COMPLETED!")

print("======================================")

print("\nGenerated Files:")

print("1. mnist_cnn_model.keras")

print("2. accuracy_graph.png")

print("3. loss_graph.png")

print("4. random_predictions.png")

print("5. custom_prediction.png (if custom image provided)")

print("\nProgram executed successfully!")
