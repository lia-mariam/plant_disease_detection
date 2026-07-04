import os
import cv2
import numpy as np
import random
import shutil

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

CLASSES = [
    "Tomato___Healthy",
    "Tomato___Early_Blight",
    "Tomato___Late_Blight",
    "Potato___Healthy",
    "Potato___Early_Blight",
    "Potato___Late_Blight",
    "Corn___Healthy",
    "Corn___Common_Rust",
    "Corn___Gray_Leaf_Spot",
    "Apple___Healthy",
    "Apple___Black_Rot",
    "Apple___Scab",
    "Grape___Healthy",
    "Grape___Black_Rot",
    "Grape___Leaf_Blight"
]

DATASET_DIR = "dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")

def create_background():
    """Generates a textured soil background."""
    bg = np.zeros((224, 224, 3), dtype=np.uint8)
    # Base dark brown soil color (BGR)
    bg[:, :] = [25, 35, 45]
    # Add soil texture noise
    noise = np.random.normal(0, 5, bg.shape).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Add occasional soil pebbles (small brown/gray circles)
    for _ in range(15):
        x = random.randint(0, 223)
        y = random.randint(0, 223)
        r = random.randint(1, 4)
        c = random.randint(40, 80)
        cv2.circle(bg, (x, y), r, (c - 10, c, c + 5), -1)
    return bg

def draw_veins(leaf_mask, color_img, leaf_type, angle):
    """Draws leaf veins on the green leaf surface based on crop type."""
    h, w = leaf_mask.shape
    vein_mask = np.zeros_like(leaf_mask)
    
    # Rotation matrix to rotate veins with the leaf
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    
    # We will draw veins in the unrotated space, then rotate and mask them
    vein_canvas = np.zeros_like(leaf_mask)
    
    if leaf_type == "corn":
        # Parallel venation (long straight lines along leaf)
        for offset in [-12, -6, 0, 6, 12]:
            cv2.line(vein_canvas, (w//2 + offset, 0), (w//2 + offset, h), 255, 1)
    else:
        # Palmate or pinnate venation
        # Main vein down center
        cv2.line(vein_canvas, (w//2, h//2 - 90), (w//2, h//2 + 90), 255, 2)
        # Side veins
        for y_pos in range(h//2 - 60, h//2 + 60, 25):
            # Left side vein
            cv2.line(vein_canvas, (w//2, y_pos), (w//2 - 40, y_pos - 20), 255, 1)
            # Right side vein
            cv2.line(vein_canvas, (w//2, y_pos), (w//2 + 40, y_pos - 20), 255, 1)
            
    # Rotate veins
    rotated_veins = cv2.warpAffine(vein_canvas, M, (w, h))
    # Keep only veins inside the leaf
    leaf_veins = cv2.bitwise_and(rotated_veins, leaf_mask)
    
    # Blend veins with light green/yellow BGR
    vein_color = np.array([60, 200, 100], dtype=np.uint8)
    indices = np.where(leaf_veins > 0)
    color_img[indices[0], indices[1]] = (color_img[indices[0], indices[1]] * 0.6 + vein_color * 0.4).astype(np.uint8)

def generate_leaf_shape(leaf_type, angle):
    """Generates a binary leaf mask based on crop leaf type."""
    mask = np.zeros((224, 224), dtype=np.uint8)
    cx, cy = 112, 112
    
    if leaf_type == "corn":
        # Long, narrow leaf blade
        cv2.ellipse(mask, (cx, cy), (95, 20), 0, 0, 360, 255, -1)
    elif leaf_type == "grape":
        # Lobed leaf (3 large overlapping circles plus side pointy edges)
        cv2.circle(mask, (cx, cy), 45, 255, -1)
        cv2.circle(mask, (cx - 30, cy + 15), 35, 255, -1)
        cv2.circle(mask, (cx + 30, cy + 15), 35, 255, -1)
        cv2.circle(mask, (cx - 20, cy - 30), 35, 255, -1)
        cv2.circle(mask, (cx + 20, cy - 30), 35, 255, -1)
    elif leaf_type == "tomato":
        # Compound/lobed leaflets (main leaf center, and 4 small leaflets on side)
        cv2.ellipse(mask, (cx, cy), (55, 30), 0, 0, 360, 255, -1)
        cv2.ellipse(mask, (cx - 40, cy - 25), (25, 12), -30, 0, 360, 255, -1)
        cv2.ellipse(mask, (cx + 40, cy - 25), (25, 12), 30, 0, 360, 255, -1)
        cv2.ellipse(mask, (cx - 40, cy + 25), (25, 12), 30, 0, 360, 255, -1)
        cv2.ellipse(mask, (cx + 40, cy + 25), (25, 12), -30, 0, 360, 255, -1)
    elif leaf_type == "potato":
        # Oval leaves, slightly wide
        cv2.ellipse(mask, (cx, cy), (65, 45), 0, 0, 360, 255, -1)
    else:  # apple
        # Standard serrated-like oval leaf
        cv2.ellipse(mask, (cx, cy), (60, 38), 0, 0, 360, 255, -1)
        # Add slight bumps for serration
        for angle_deg in range(0, 360, 12):
            rad = np.deg2rad(angle_deg)
            bx = int(cx + 60 * np.cos(rad))
            by = int(cy + 38 * np.sin(rad))
            cv2.circle(mask, (bx, by), 3, 255, -1)
            
    # Rotate the completed leaf mask
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rotated_mask = cv2.warpAffine(mask, M, (224, 224))
    return rotated_mask

def draw_spots(leaf_mask, color_img, disease_type):
    """Draws disease marks on the leaf, masked to the leaf surface."""
    h, w = leaf_mask.shape
    disease_canvas = np.zeros_like(color_img)
    disease_mask = np.zeros((h, w), dtype=np.uint8)
    
    # Find active leaf coordinates to draw spots strictly inside
    y_idx, x_idx = np.where(leaf_mask > 0)
    if len(y_idx) == 0:
        return
        
    num_spots = 0
    if "Early_Blight" in disease_type:
        # Concentric brown spots (target rings)
        num_spots = random.randint(4, 9)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            r = random.randint(8, 14)
            # Outer yellow halo
            cv2.circle(disease_canvas, (sx, sy), r + 4, (40, 180, 200), -1) # Yellow-greenish BGR
            # Dark brown rings
            cv2.circle(disease_canvas, (sx, sy), r, (15, 35, 60), -1) # Brown
            cv2.circle(disease_canvas, (sx, sy), r - 3, (30, 60, 90), -1) # Light brown
            cv2.circle(disease_canvas, (sx, sy), r - 6, (10, 25, 45), -1) # Center dark brown
            cv2.circle(disease_mask, (sx, sy), r + 4, 255, -1)
            
    elif "Late_Blight" in disease_type:
        # Large irregular water-soaked spots (dark/purplish/black)
        num_spots = random.randint(2, 4)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            rx = random.randint(20, 35)
            ry = random.randint(15, 25)
            angle = random.randint(0, 180)
            
            # Fuzzy greyish-white mold border
            cv2.ellipse(disease_canvas, (sx, sy), (rx + 3, ry + 3), angle, 0, 360, (210, 210, 210), -1)
            # Dark necrotic center
            cv2.ellipse(disease_canvas, (sx, sy), (rx, ry), angle, 0, 360, (20, 30, 45), -1)
            cv2.ellipse(disease_mask, (sx, sy), (rx + 3, ry + 3), 255, -1)
            
    elif "Common_Rust" in disease_type:
        # Many small raised reddish-brown pustules
        num_spots = random.randint(25, 45)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            rx = random.randint(2, 4)
            ry = random.randint(1, 2)
            angle = random.randint(-30, 30) # elongated along leaf length
            
            # Yellowish margin
            cv2.ellipse(disease_canvas, (sx, sy), (rx + 2, ry + 2), angle, 0, 360, (30, 150, 190), -1)
            # Rust-red center
            cv2.ellipse(disease_canvas, (sx, sy), (rx, ry), angle, 0, 360, (15, 55, 120), -1)
            cv2.ellipse(disease_mask, (sx, sy), (rx + 2, ry + 2), 255, -1)
            
    elif "Gray_Leaf_Spot" in disease_type:
        # Rectangular, blocky tan/gray lesions parallel to veins
        num_spots = random.randint(8, 15)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            w_box = random.randint(4, 7)
            h_box = random.randint(15, 30)
            
            # Rotate box to align with leaf rotation (we'll just draw axis aligned rectangle if no leaf rotation,
            # but to keep it simple, we draw rotated rectangle)
            rect = ((sx, sy), (w_box, h_box), 0) # aligned with vertical corn veins
            box = cv2.boxPoints(rect)
            box = np.int32(box)
            # Outer yellow thin halo
            cv2.drawContours(disease_canvas, [box], -1, (60, 170, 200), 2)
            # Inner tan/gray fill
            cv2.drawContours(disease_canvas, [box], -1, (100, 125, 140), -1)
            cv2.drawContours(disease_mask, [box], -1, 255, -1)
            
    elif "Black_Rot" in disease_type:
        # Dark necrotic spots with yellow halos, sometimes v-shaped on margins
        num_spots = random.randint(5, 10)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            r = random.randint(5, 12)
            # Yellow halo
            cv2.circle(disease_canvas, (sx, sy), r + 3, (30, 170, 210), -1)
            # Dark decay center
            cv2.circle(disease_canvas, (sx, sy), r, (15, 20, 25), -1)
            cv2.circle(disease_mask, (sx, sy), r + 3, 255, -1)
            
    elif "Scab" in disease_type:
        # Olive green/black velvety irregular spots
        num_spots = random.randint(8, 16)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            r = random.randint(4, 9)
            # Olive/brown-black irregular circles
            cv2.circle(disease_canvas, (sx, sy), r, (25, 45, 35), -1)
            # Dry grayish center
            cv2.circle(disease_canvas, (sx, sy), r - 2, (50, 65, 55), -1)
            cv2.circle(disease_mask, (sx, sy), r, 255, -1)
            
    elif "Leaf_Blight" in disease_type:
        # Large irregular necrotic patches, drying from edge
        num_spots = random.randint(3, 6)
        for _ in range(num_spots):
            idx = random.randint(0, len(y_idx) - 1)
            sx, sy = x_idx[idx], y_idx[idx]
            rx = random.randint(12, 28)
            ry = random.randint(10, 20)
            angle = random.randint(0, 180)
            
            # Yellow-brown margin
            cv2.ellipse(disease_canvas, (sx, sy), (rx + 4, ry + 4), angle, 0, 360, (30, 130, 170), -1)
            # Dead brown tissue
            cv2.ellipse(disease_canvas, (sx, sy), (rx, ry), angle, 0, 360, (25, 50, 75), -1)
            cv2.ellipse(disease_mask, (sx, sy), (rx + 4, ry + 4), 255, -1)
            
    # Mask the spots so they only render on the leaf body
    valid_disease_mask = cv2.bitwise_and(disease_mask, leaf_mask)
    indices = np.where(valid_disease_mask > 0)
    color_img[indices[0], indices[1]] = disease_canvas[indices[0], indices[1]]

def create_synthetic_leaf(class_name):
    """Draws a complete leaf image with soil background, leaf shape, veins, and disease spots."""
    # Split class_name to find crop and condition
    parts = class_name.split("___")
    crop = parts[0].lower()
    condition = parts[1]
    
    # 1. Create textured background
    img = create_background()
    
    # 2. Setup leaf base color
    # Base green: Tomato/Potato is dark forest green; Grape is medium green; Corn is bright grassy green
    if crop == "corn":
        base_color = [25, random.randint(130, 160), random.randint(50, 80)] # Bright green (BGR)
        leaf_type = "corn"
        angle = random.randint(-45, -35) # Corn blade typically tilted diagonally
    elif crop == "grape":
        base_color = [45, random.randint(100, 130), random.randint(35, 60)] # Medium lobed green
        leaf_type = "grape"
        angle = random.randint(-20, 20)
    elif crop == "tomato":
        base_color = [30, random.randint(90, 120), random.randint(20, 45)] # Forest dark green
        leaf_type = "tomato"
        angle = random.randint(-15, 15)
    elif crop == "potato":
        base_color = [35, random.randint(100, 130), random.randint(25, 50)] # Rich green
        leaf_type = "potato"
        angle = random.randint(-25, 25)
    else:  # apple
        base_color = [40, random.randint(110, 140), random.randint(30, 55)] # Waxy green
        leaf_type = "apple"
        angle = random.randint(-30, 30)
        
    # 3. Generate leaf mask
    leaf_mask = generate_leaf_shape(leaf_type, angle)
    
    # Create green leaf overlay
    leaf_color = np.zeros_like(img)
    leaf_color[:, :] = base_color
    
    # Apply minor color variations/gradients across the leaf
    h, w, _ = img.shape
    grad = np.tile(np.linspace(0.85, 1.15, w), (h, 1))
    grad = np.expand_dims(grad, axis=2)
    leaf_color = np.clip(leaf_color * grad, 0, 255).astype(np.uint8)
    
    # Mask green leaf onto the soil background
    indices = np.where(leaf_mask > 0)
    img[indices[0], indices[1]] = leaf_color[indices[0], indices[1]]
    
    # 4. Draw veins
    draw_veins(leaf_mask, img, leaf_type, angle)
    
    # 5. Draw disease lesions if not healthy
    if condition != "Healthy":
        draw_spots(leaf_mask, img, condition)
        
    # 6. Apply mild Gaussian blur to make the edges blend naturally
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img

def setup_directories():
    """Initializes dataset folders, wiping old ones if they exist."""
    if os.path.exists(DATASET_DIR):
        print(f"Cleaning existing directory: {DATASET_DIR}")
        shutil.rmtree(DATASET_DIR)
        
    for cls in CLASSES:
        os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
        os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)
    print("Dataset directory structure initialized.")

def main():
    setup_directories()
    
    # Let's write 40 images per class for training, and 10 images per class for validation
    train_count = 40
    val_count = 10
    
    print("Generating synthetic dataset images...")
    total_imgs = 0
    
    for cls in CLASSES:
        print(f" -> Generating images for class: {cls}")
        
        # Train images
        for i in range(train_count):
            img = create_synthetic_leaf(cls)
            filename = f"leaf_train_{i:03d}.jpg"
            filepath = os.path.join(TRAIN_DIR, cls, filename)
            cv2.imwrite(filepath, img)
            total_imgs += 1
            
        # Validation images
        for i in range(val_count):
            img = create_synthetic_leaf(cls)
            filename = f"leaf_val_{i:03d}.jpg"
            filepath = os.path.join(VAL_DIR, cls, filename)
            cv2.imwrite(filepath, img)
            total_imgs += 1
            
    print(f"\nSuccess! Generated {total_imgs} synthetic leaf images in '{DATASET_DIR}/'.")

if __name__ == "__main__":
    main()
