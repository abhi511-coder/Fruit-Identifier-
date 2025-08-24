import os, shutil, random

DATASET_DIR = "my_fruits"         # original dataset with all fruit folders
OUTPUT_DIR = "fruits_dataset"     # new smaller dataset
TRAIN_RATIO = 0.8                 # 80% training, 20% testing
TRIM_RATIO = 0.1                  # use only 10% of images

os.makedirs(OUTPUT_DIR, exist_ok=True)
train_dir = os.path.join(OUTPUT_DIR, "train")
test_dir = os.path.join(OUTPUT_DIR, "test")
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

for fruit in os.listdir(DATASET_DIR):
    fruit_path = os.path.join(DATASET_DIR, fruit)
    if not os.path.isdir(fruit_path):
        continue

    images = os.listdir(fruit_path)
    random.shuffle(images)

    # ✅ trim dataset to 10%
    limit = max(1, int(len(images) * TRIM_RATIO))
    images = images[:limit]

    # split into train/test
    split_point = int(len(images) * TRAIN_RATIO)
    train_images = images[:split_point]
    test_images = images[split_point:]

    # create fruit folders
    os.makedirs(os.path.join(train_dir, fruit), exist_ok=True)
    os.makedirs(os.path.join(test_dir, fruit), exist_ok=True)

    # copy files
    for img in train_images:
        shutil.copy(os.path.join(fruit_path, img), os.path.join(train_dir, fruit, img))
    for img in test_images:
        shutil.copy(os.path.join(fruit_path, img), os.path.join(test_dir, fruit, img))

    print(f"✅ {fruit}: {len(train_images)} train, {len(test_images)} test (from {len(images)} total)")

print("\n🎉 Dataset trimmed & split completed! Check 'fruits_dataset/train' and 'fruits_dataset/test'")
