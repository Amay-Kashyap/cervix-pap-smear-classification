import os
import cv2
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# UPDATE THESE PATHS
PROCESSED_DATA_PATH = r'C:\cervix_project\data\processed'  # Windows
# PROCESSED_DATA_PATH = os.path.expanduser('~/cervix_project/data/processed')  # Mac/Linux

OUTPUT_PATH = r'C:\cervix_project\data\preprocessed'  # Windows
# OUTPUT_PATH = os.path.expanduser('~/cervix_project/data/preprocessed')  # Mac/Linux

TARGET_SIZE = (512, 512)


class PAPSmearPreprocessor:
    """Preprocess PAP smear images for deep learning"""

    def __init__(self, output_path, target_size=(512, 512)):
        self.output_path = output_path
        self.target_size = target_size
        self.create_output_dirs()

    def create_output_dirs(self):
        """Create output directory structure"""
        for split in ['train', 'val', 'test']:
            for category in ['dyskeratotic', 'koilocytotic', 'metaplastic', 'parabasal', 'superficial']:
                folder = os.path.join(self.output_path, split, category)
                os.makedirs(folder, exist_ok=True)
                print(f"Created: {folder}")

    def stain_normalization(self, img):
        """
        Normalize stain colors using LAB color space with CLAHE.
        This fixes color differences from different labs.
        """
        # Convert to LAB color space (better for stain normalization)
        img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        # Extract channels
        l, a, b = cv2.split(img_lab)

        # Apply CLAHE to L channel only (preserve color information)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)

        # Merge back
        img_lab_enhanced = cv2.merge([l_enhanced, a, b])

        # Convert back to BGR
        img_normalized = cv2.cvtColor(img_lab_enhanced, cv2.COLOR_LAB2BGR)

        return img_normalized

    def remove_background(self, img):
        """
        Remove white background and artifacts.
        PAP smears have white/light background that needs removal.
        """
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # White background: high V (brightness), low S (saturation)
        # Create mask for non-background pixels
        lower = np.array([0, 0, 200])      # Low saturation, high value
        upper = np.array([180, 30, 255])   # Light colors

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.bitwise_not(mask)  # Invert: keep cells, remove background

        # Apply morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Apply mask
        result = cv2.bitwise_and(img, img, mask=mask)

        return result

    def enhance_contrast(self, img):
        """
        Enhance contrast to make cell details clearer.
        Using CLAHE (Contrast Limited Adaptive Histogram Equalization).
        """
        # Convert to LAB (better for preserving colors)
        img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(img_lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)

        # Merge back
        img_lab = cv2.merge([l_enhanced, a, b])
        img_enhanced = cv2.cvtColor(img_lab, cv2.COLOR_LAB2BGR)

        return img_enhanced

    def resize_image(self, img, target_size=(512, 512)):
        """Resize image to standard size"""
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_CUBIC)
        return resized

    def normalize_pixels(self, img):
        """
        Normalize pixel values to 0-1 range.
        Also converts to float32 for neural network.
        """
        normalized = img.astype(np.float32) / 255.0
        return normalized

    def preprocess_image(self, image_path):
        """
        Complete preprocessing pipeline.
        Returns: preprocessed image (normalized, float32)
        """
        try:
            # 1. Load image
            img = cv2.imread(image_path)
            if img is None:
                print(f"ERROR: Could not load {image_path}")
                return None

            # 2. Stain normalization
            img = self.stain_normalization(img)

            # 3. Remove background
            img = self.remove_background(img)

            # 4. Enhance contrast
            img = self.enhance_contrast(img)

            # 5. Resize
            img = self.resize_image(img, self.target_size)

            # 6. Normalize pixels (0-1)
            img = self.normalize_pixels(img)

            return img

        except Exception as e:
            print(f"ERROR processing {image_path}: {e}")
            return None

    def process_dataset(self):
        """Process entire dataset"""

        print("\n" + "="*70)
        print("PREPROCESSING SIPaKMeD DATASET")
        print("="*70)

        total_processed = 0
        total_failed = 0

        # Process each split
        for split in ['train', 'val', 'test']:
            split_path = os.path.join(PROCESSED_DATA_PATH, split)
            print(f"\n{'='*70}")
            print(f"PROCESSING {split.upper()} SET")
            print(f"{'='*70}")

            split_total = 0

            # Process each category
            categories = sorted(os.listdir(split_path))
            for category in categories:
                category_path = os.path.join(split_path, category)

                if not os.path.isdir(category_path):
                    continue

                # Get all images
                images = [f for f in os.listdir(category_path)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

                category_total = 0
                category_failed = 0

                print(f"\nProcessing {category}...")

                for i, img_file in enumerate(images):
                    img_path = os.path.join(category_path, img_file)
                    output_img_path = os.path.join(
                        self.output_path, split, category,
                        img_file.replace('.jpg', '.npy').replace('.png', '.npy')
                                        .replace('.bmp', '.npy').replace('.jpeg', '.npy')
                    )

                    # Preprocess
                    preprocessed = self.preprocess_image(img_path)

                    if preprocessed is not None:
                        # Save as .npy (numpy format - faster to load)
                        np.save(output_img_path, preprocessed)
                        category_total += 1
                        split_total += 1
                        total_processed += 1
                    else:
                        category_failed += 1
                        total_failed += 1

                    # Progress indicator
                    if (i + 1) % 10 == 0:
                        print(f"  Progress: {i+1}/{len(images)} images processed")

                print(f"  {category_total} images saved, {category_failed} failed")

            print(f"\n{split.upper()} TOTAL: {split_total} images")

        print("\n" + "="*70)
        print("PREPROCESSING COMPLETE")
        print("="*70)
        print(f"Total processed: {total_processed}")
        print(f"Total failed: {total_failed}")
        if total_processed + total_failed > 0:
            print(f"Success rate: {100*total_processed/(total_processed+total_failed):.1f}%")
        print(f"Output saved to: {self.output_path}")


def main():
    """Run preprocessing"""
    preprocessor = PAPSmearPreprocessor(OUTPUT_PATH, TARGET_SIZE)
    preprocessor.process_dataset()


if __name__ == "__main__":
    main()
