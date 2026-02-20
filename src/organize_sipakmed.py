import os
import shutil

# CHANGE THESE PATHS TO MATCH YOUR COMPUTER
SIPAKMED_RAW = r'C:\cervix_project\data\raw\sipakmed'  # Windows
# SIPAKMED_RAW = os.path.expanduser('~/cervix_project/data/raw/sipakmed')  # Mac/Linux

OUTPUT_DIR = r'C:\cervix_project\data\processed'  # Windows
# OUTPUT_DIR = os.path.expanduser('~/cervix_project/data/processed')  # Mac/Linux


def organize_sipakmed():
    """
    Organize SIPaKMeD into train/val/test folders

    Split: 60% train, 20% val, 20% test
    """

    print("=" * 60)
    print("ORGANIZING SIPaKMeD DATASET")
    print("=" * 60)

    # Mapping of folder names from download to standardized names
    category_mapping = {
        'Parabasal': 'parabasal',
        'Superficial-Intermediate': 'superficial',
        'Koilocytotic': 'koilocytotic',
        'Dyskeratotic': 'dyskeratotic',
        'Metaplastic': 'metaplastic'
    }

    # Create output directories
    print("\n1. Creating output directories...")
    for split in ['train', 'val', 'test']:
        for cell_type in category_mapping.values():
            folder_path = os.path.join(OUTPUT_DIR, split, cell_type)
            os.makedirs(folder_path, exist_ok=True)
    print("   Done - Directories created")

    # Process each category
    print("\n2. Organizing images by category...")
    print("-" * 60)

    total_images = 0

    for src_folder_name, dst_folder_name in category_mapping.items():
        src_path = os.path.join(SIPAKMED_RAW, src_folder_name)

        # Check if source folder exists
        if not os.path.exists(src_path):
            print(f"   WARNING: {src_folder_name} folder not found!")
            continue

        # Get all images
        images = [f for f in os.listdir(src_path)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        if len(images) == 0:
            print(f"   WARNING: No images found in {src_folder_name}")
            continue

        # Calculate split sizes
        n = len(images)
        train_count = int(0.6 * n)
        val_count = int(0.2 * n)

        total_images += n

        # Copy files to appropriate folders
        for i, img_file in enumerate(images):
            src_file = os.path.join(src_path, img_file)

            # Determine destination split
            if i < train_count:
                split = 'train'
            elif i < train_count + val_count:
                split = 'val'
            else:
                split = 'test'

            dst_file = os.path.join(OUTPUT_DIR, split, dst_folder_name, img_file)

            # Copy file
            try:
                shutil.copy2(src_file, dst_file)
            except Exception as e:
                print(f"   Error copying {img_file}: {e}")

        # Print summary for this category
        train_n = min(train_count, len(images))
        val_n = len(images) - train_n - (len(images) - train_count - val_count)
        test_n = len(images) - train_n - val_n

        print(f"   {src_folder_name:25} | {len(images):4} images")
        print(f"     train: {train_n:4} | val: {val_n:4} | test: {test_n:4}")

    print("-" * 60)
    print(f"   TOTAL: {total_images} images")

    # Verify organization
    print("\n3. Verifying organization...")
    print("-" * 60)

    for split in ['train', 'val', 'test']:
        split_path = os.path.join(OUTPUT_DIR, split)
        split_total = 0

        for category in sorted(os.listdir(split_path)):
            category_path = os.path.join(split_path, category)
            count = len([f for f in os.listdir(category_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            split_total += count
            print(f"   {split}/{category:15} : {count:4} images")

        print(f"   {split.upper():25} TOTAL: {split_total} images")
        print()

    print("=" * 60)
    print("ORGANIZATION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    # Verify raw data exists
    if not os.path.exists(SIPAKMED_RAW):
        print(f"ERROR: SIPaKMeD raw data not found at: {SIPAKMED_RAW}")
        print("Please check your path and try again.")
        exit(1)

    organize_sipakmed()
