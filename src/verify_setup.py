import os

# UPDATE THESE PATHS
DATA_PATH = r'C:\cervix_project\data\processed'
# DATA_PATH = os.path.expanduser('~/cervix_project/data/processed')  # Mac/Linux


def verify_setup():
    """Check that all data is organized correctly"""

    print("\n" + "=" * 60)
    print("VERIFYING SETUP")
    print("=" * 60)

    all_exists = True
    total_images = 0

    for split in ['train', 'val', 'test']:
        split_path = os.path.join(DATA_PATH, split)

        if not os.path.exists(split_path):
            print(f"  {split.upper()} folder not found!")
            all_exists = False
            continue

        split_total = 0
        print(f"\n{split.upper()}:")

        for category in sorted(os.listdir(split_path)):
            category_path = os.path.join(split_path, category)

            if os.path.isdir(category_path):
                count = len([f for f in os.listdir(category_path)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
                split_total += count
                print(f"  {category:20} : {count:4} images")

        total_images += split_total
        print(f"  {'SUBTOTAL':20} : {split_total:4} images")

    print("\n" + "=" * 60)
    print(f"TOTAL IMAGES: {total_images}")
    print("=" * 60)

    if all_exists and total_images > 3500:
        print("\nSUCCESS! Ready to start training!\n")
        return True
    else:
        print("\nERROR: Setup incomplete or missing data\n")
        return False


if __name__ == "__main__":
    verify_setup()
