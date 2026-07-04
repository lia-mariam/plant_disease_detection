import os
import matplotlib
# Use a non-interactive backend for matplotlib since it will run in a script
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# Define configuration constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
MODEL_PATH = "plant_disease_model.keras"
PLOT_PATH = os.path.join("static", "img", "training_plot.png")

def check_dataset_exists():
    """Checks if the dataset exists; if not, triggers the synthetic generator."""
    if not os.path.exists("dataset/train") or not os.path.exists("dataset/val"):
        print("Dataset directories not found. Running synthetic generator...")
        import generate_dataset
        generate_dataset.main()

def build_model(num_classes):
    """Builds a Convolutional Neural Network (CNN) model."""
    model = models.Sequential([
        # Standardize pixel values to [0, 1]
        layers.Rescaling(1./255, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        
        # Data augmentation layers (run on CPU/GPU during training)
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense classification head
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def plot_and_save_history(history):
    """Generates charts for accuracy and loss trends during training."""
    # Ensure static/img directory exists
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])
    
    epochs_range = range(len(acc))
    
    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#00d2ff', linewidth=2)
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#00f5a0', linewidth=2)
    plt.legend(loc='lower right')
    plt.title('Training & Validation Accuracy', color='#333333', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#ff6b6b', linewidth=2)
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#ffd166', linewidth=2)
    plt.legend(loc='upper right')
    plt.title('Training & Validation Loss', color='#333333', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Training plots saved successfully at: {PLOT_PATH}")

def main():
    # Make sure we have a dataset to train on
    check_dataset_exists()
    
    print("\nLoading datasets using Keras image_dataset_from_directory...")
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        "dataset/train",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int' # Integer labels matched to folder alphabetically
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        "dataset/val",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )
    
    class_names = train_ds.class_names
    print(f"Detected class mappings: {class_names}")
    
    # Save the order of classes so model inference knows what label corresponds to what index
    with open("class_labels.txt", "w") as f:
        f.write("\n".join(class_names))
        
    num_classes = len(class_names)
    
    # Configure dataset loading for optimal caching and prefetching performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    print("\nBuilding CNN model...")
    model = build_model(num_classes)
    
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    
    model.summary()
    
    print(f"\nStarting model training for {EPOCHS} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )
    
    print(f"\nTraining completed! Saving model to {MODEL_PATH}...")
    model.save(MODEL_PATH)
    
    # Save plots
    plot_and_save_history(history)
    
    print("\nDone. The CNN model has been trained and saved successfully.")

if __name__ == "__main__":
    main()
