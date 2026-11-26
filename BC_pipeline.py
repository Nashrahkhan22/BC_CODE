"""BC_CODE - Breast Cancer Classification using Explainable Weighted Deep Learning Features from Multimodal Branches
N. Khan, S. Masood, S. Batool - Diagnostics (diagnostics-4381411), revised version.

Run in Google Colab, top to bottom, section by section. Data and outputs are in Google Drive (MyDrive/datasets, MyDrive/Splits).
Sections and what they produce in the paper:
  0  Reproducibility settings (seeds)
  1  Dataset catalogs and original patient-level split (US, HP)          - Sections 3.1-3.2
  2  Ultrasound preprocessing and DenseNet-121 training                  - Table 8, Fig 4, Table 14 (US), Fig 11 (US)
  3  Histopathology preprocessing, DANN domain analysis, DANN training   - Table 8, Figs 7-9, 12, Table 14 (HP), Figs 19-20
  4  Backbone comparison on 10% of the data; DANN ablation               - Table 10, Table 15
  5  Mammography: CBIS-DDSM catalog, patient-level split, preprocessing   - Tables 3, 5-7, Fig 5
  6  Mammography: add CDD-CESM to TRAINING only; DenseNet-121 ensemble   - Fig 6
  7  Mammography: CC+MLO multi-view combination; error review            - Table 14 (MG), Section 4.1
  8  MG Grad-CAM++                                                        - Figs 17-18
  8b US Grad-CAM++                                                        - Figs 15-16
  9  Feature-level fusion (attention)                                     - Fig 10
 10  Decision-level fusion, confidence intervals, unimodal confusion     - Tables 13, 16, Supplementary S1, Figs 11, 13, 14
 11  Inference time and model size                                        - Table 12
Reported test results are reproduced exactly by running the evaluation sections on the provided trained weights.
"""


# ====================================================================================================
# 0. REPRODUCIBILITY SETTINGS - run first
# ====================================================================================================

# %% [markdown]
# # Reproducibility - run this cell FIRST, before any other cell
# Fixes every source of randomness (Python, NumPy, PyTorch CPU/GPU, cuDNN, DataLoader workers) so that
# re-running a notebook on the same GPU type and library versions gives the same results.

# %% Reproducibility settings
import os, random, numpy as np, torch

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # needed for deterministic GPU matrix operations

def seed_all(seed=SEED):
    """Call once at the top, and again before training each model (e.g. seed_all(SEED + k) for ensemble member k)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True                   # same convolution algorithm every run
torch.backends.cudnn.benchmark = False                      # do not auto-select (possibly different) algorithms
torch.use_deterministic_algorithms(True, warn_only=True)    # warn instead of stopping if an operation has no exact version

def seed_worker(worker_id):
    """Gives every DataLoader worker its own fixed seed (needed when num_workers > 0)."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)

def make_generator(seed=SEED):
    """Fixes the order in which shuffle=True draws the training images."""
    g = torch.Generator(); g.manual_seed(seed); return g

seed_all(SEED)
print(f"Seed {SEED} | torch {torch.__version__} | CUDA {torch.version.cuda} | "
      f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)'}")

# %% [markdown]
# ## How to use it in the training cells
# Every DataLoader that shuffles (training loaders) gets `worker_init_fn` and `generator`:
#
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2,
#                               worker_init_fn=seed_worker, generator=make_generator(SEED))
#
# Validation / test loaders (shuffle=False) need no change.
# Before training each model, call seed_all(...) again, e.g.
#
#     seed_all(SEED)              # US model, HP DANN model
#     seed_all(SEED + k)          # MG ensemble member k = 0, 1, 2 (already done in the MG training notebook)
#
# Also print the library versions once (for requirements.txt):
#
#     !pip freeze | grep -E "torch|numpy|pandas|scikit-learn|opencv|scipy|matplotlib|seaborn"

from google.colab import drive
import os
import shutil

#drive.mount('/content/drive')
drive.mount("/content/drive", force_remount=True)
print("✅ Drive mounted successfully!")


# ====================================================================================================
# 1. DATASET CATALOGS AND ORIGINAL PATIENT-LEVEL SPLIT (US and HP splits used in the paper; the MG rows of this split are replaced in Section 5)
# ====================================================================================================

#Practice final thesis

import os
import pandas as pd
from google.colab import drive
import re

# Mount Google Drive
drive.mount('/content/drive')

def extract_patient_id(filename):
    """Extract patient ID from filename (remove extension and any mask indicators)"""
    # Remove file extension
    patient_id = os.path.splitext(filename)[0]
    # Remove 'mask' if it's part of the filename (case insensitive)
    patient_id = re.sub(r'_mask$| mask$|_mask_| mask_', '', patient_id, flags=re.IGNORECASE)
    return patient_id.strip()

def process_dataset(base_path, dataset_name):
    """
    Process images from benign and malignant folders
    Returns list of dictionaries with image information
    """
    data = []

    # Define the folder structure for each dataset
    dataset_paths = {
        'dataset1': {
            'benign': os.path.join(base_path, 'MyDrive/datasets/ultrasound/Dataset_BUSI_with_GT/benign'),
            'malignant': os.path.join(base_path, 'MyDrive/datasets/ultrasound/Dataset_BUSI_with_GT/malignant')
        },
        'dataset2': {
            'benign': os.path.join(base_path, 'MyDrive/datasets/ultrasound1/bus_uclm_separated/benign'),
            'malignant': os.path.join(base_path, 'MyDrive/datasets/ultrasound1/bus_uclm_separated/malign')
        },
        'dataset3': {
            'benign': os.path.join(base_path, 'MyDrive/datasets/ultrasound2/BUS_UC/BUS_UC/BUS_UC/Benign/images'),
            'malignant': os.path.join(base_path, 'MyDrive/datasets/ultrasound2/BUS_UC/BUS_UC/BUS_UC/Malignant/images')
        }
    }

    # Process each dataset
    for ds_name, paths in dataset_paths.items():
        print(f"\nProcessing {ds_name}...")

        for label, folder_path in paths.items():
            if os.path.exists(folder_path):
                print(f"  Processing {label} folder: {folder_path}")

                # Get all PNG files in the folder
                try:
                    files = [f for f in os.listdir(folder_path)
                            if f.lower().endswith('.png') and 'mask' not in f.lower()]

                    for file in files:
                        full_path = os.path.join(folder_path, file)
                        patient_id = extract_patient_id(file)

                        data.append({
                            'patient_id': patient_id,
                            'path': full_path,
                            'modality': 'ultrasound',
                            'label': label,
                            'dataset_source': ds_name,
                            'original_filename': file
                        })

                    print(f"    Found {len(files)} images")

                except Exception as e:
                    print(f"    Error processing {folder_path}: {str(e)}")
            else:
                print(f"  Warning: {label} folder not found at {folder_path}")

    return data

def main():
    # Base path for Google Drive
    base_path = '/content/drive/'

    # Process all datasets
    print("Starting to process datasets...")
    all_data = process_dataset(base_path, 'all_datasets')

    # Create DataFrame
    df = pd.DataFrame(all_data)

    # Remove any duplicates based on patient_id and label
    df = df.drop_duplicates(subset=['patient_id', 'label'], keep='first')

    # Sort by dataset_source and label
    df = df.sort_values(['dataset_source', 'label', 'patient_id'])

    # Display summary
    print(f"\n{'='*50}")
    print(f"Total images collected: {len(df)}")
    print(f"\nBreakdown by dataset and label:")
    print(df.groupby(['dataset_source', 'label']).size())

    # Save to Excel
    output_path = '/content/drive/MyDrive/datasets/ultrasound_dataset_catalog.xlsx'
    df.to_excel(output_path, index=False)
    print(f"\nExcel file saved to: {output_path}")

    # Also save as CSV for easy viewing
    csv_output_path = '/content/drive/MyDrive/datasets/ultrasound_dataset_catalog.csv'
    df.to_csv(csv_output_path, index=False)
    print(f"CSV file saved to: {csv_output_path}")

    # Display first few rows
    print(f"\nFirst 5 rows of the dataset:")
    print(df.head())

    return df

# Run the main function
df = main()

import os
import pandas as pd
from google.colab import drive
import re

# Mount Google Drive
drive.mount('/content/drive')

def extract_patient_id_from_folder(folder_name):
    """Extract patient ID from folder name like 'SOB_M_PC_15-190EF' -> '15-190EF'"""
    patterns = [
        r'SOB_[A-Z]_[A-Z]+_(\d+-\d+[A-Z]*)',
        r'SOB_[A-Z]_[A-Z]+_(\d+-\d+)',
        r'SOB_[A-Z]_[A-Z]+_(\d+[A-Z]*)',
    ]

    for pattern in patterns:
        match = re.search(pattern, folder_name)
        if match:
            return match.group(1)

    cleaned = re.sub(r'^SOB_[A-Z]_[A-Z]+_', '', folder_name)
    return cleaned

def extract_magnification_from_folder(mag_folder):
    """Extract magnification value from folder names like '400X', '200X', etc."""
    mag = mag_folder.upper()
    if '400' in mag:
        return '400X'
    elif '200' in mag:
        return '200X'
    elif '100' in mag:
        return '100X'
    elif '40' in mag:
        return '40X'
    else:
        return mag_folder

def extract_subtype_from_folder(folder_name):
    """Extract cancer subtype from folder name"""
    folder_lower = folder_name.lower()

    if 'ductal' in folder_lower:
        return 'ductal_carcinoma'
    elif 'lobular' in folder_lower:
        return 'lobular_carcinoma'
    elif 'mucinous' in folder_lower:
        return 'mucinous_carcinoma'
    elif 'papillary' in folder_lower:
        return 'papillary_carcinoma'
    elif 'adenosis' in folder_lower:
        return 'adenosis'
    elif 'fibroadenoma' in folder_lower:
        return 'fibroadenoma'
    elif 'phyllodes' in folder_lower:
        return 'phyllodes_tumor'
    elif 'tubular' in folder_lower:
        return 'tubular_adenoma'
    else:
        return folder_name

def count_images_in_folder(folder_path):
    """Count number of PNG images in a folder"""
    try:
        files = [f for f in os.listdir(folder_path)
                if f.lower().endswith('.png') and os.path.isfile(os.path.join(folder_path, f))]
        return len(files)
    except:
        return 0

def process_breakhis_dataset(base_path):
    """Process BreakHis dataset and return counts per magnification for each subtype"""

    # Initialize counters
    # Benign subtypes
    benign_counts = {
        'adenosis': {'40X': 0, '100X': 0, '200X': 0, '400X': 0},
        'fibroadenoma': {'40X': 0, '100X': 0, '200X': 0, '400X': 0},
        'phyllodes_tumor': {'40X': 0, '100X': 0, '200X': 0, '400X': 0},
        'tubular_adenoma': {'40X': 0, '100X': 0, '200X': 0, '400X': 0}
    }

    # Malignant subtypes
    malignant_counts = {
        'ductal_carcinoma': {'40X': 0, '100X': 0, '200X': 0, '400X': 0},
        'lobular_carcinoma': {'40X': 0, '100X': 0, '200X': 0, '400X': 0},
        'mucinous_carcinoma': {'40X': 0, '100X': 0, '200X': 0, '400X': 0},
        'papillary_carcinoma': {'40X': 0, '100X': 0, '200X': 0, '400X': 0}
    }

    # Base path
    base_histopathology = os.path.join(base_path, 'MyDrive/datasets/histopathology/BreaKHis_v1/BreaKHis_v1/histology_slides/breast')

    # Check both case variations
    malignant_paths = [
        os.path.join(base_histopathology, 'malignant', 'SOB'),
        os.path.join(base_histopathology, 'Malignant', 'SOB')
    ]

    benign_paths = [
        os.path.join(base_histopathology, 'benign', 'SOB'),
        os.path.join(base_histopathology, 'Benign', 'SOB')
    ]

    # Find which paths actually exist
    malignant_base = next((p for p in malignant_paths if os.path.exists(p)), None)
    benign_base = next((p for p in benign_paths if os.path.exists(p)), None)

    print(f"Base histopathology path: {base_histopathology}")
    print(f"Malignant base path found: {malignant_base}")
    print(f"Benign base path found: {benign_base}")

    if not malignant_base and not benign_base:
        print("\n❌ No valid paths found! Please check the dataset location.")
        return None, None

    # Process benign samples
    if benign_base:
        print("\n" + "="*50)
        print("PROCESSING BENIGN SAMPLES")
        print("="*50)

        # Get all subtype folders
        subtype_folders = [f for f in os.listdir(benign_base)
                          if os.path.isdir(os.path.join(benign_base, f))]

        for subtype_folder in subtype_folders:
            subtype_path = os.path.join(benign_base, subtype_folder)
            subtype_name = extract_subtype_from_folder(subtype_folder)

            if subtype_name not in benign_counts:
                continue

            print(f"\nProcessing {subtype_name}...")

            # Get patient folders
            patient_folders = [f for f in os.listdir(subtype_path)
                              if os.path.isdir(os.path.join(subtype_path, f))]

            for patient_folder in patient_folders:
                patient_path = os.path.join(subtype_path, patient_folder)

                # Get magnification folders
                mag_folders = [f for f in os.listdir(patient_path)
                              if os.path.isdir(os.path.join(patient_path, f))]

                for mag_folder in mag_folders:
                    mag_path = os.path.join(patient_path, mag_folder)
                    magnification = extract_magnification_from_folder(mag_folder)

                    # Count images
                    image_count = count_images_in_folder(mag_path)
                    benign_counts[subtype_name][magnification] += image_count

                    if image_count > 0:
                        print(f"  {patient_folder} - {magnification}: {image_count} images")

    # Process malignant samples
    if malignant_base:
        print("\n" + "="*50)
        print("PROCESSING MALIGNANT SAMPLES")
        print("="*50)

        # Get all subtype folders
        subtype_folders = [f for f in os.listdir(malignant_base)
                          if os.path.isdir(os.path.join(malignant_base, f))]

        for subtype_folder in subtype_folders:
            subtype_path = os.path.join(malignant_base, subtype_folder)
            subtype_name = extract_subtype_from_folder(subtype_folder)

            if subtype_name not in malignant_counts:
                continue

            print(f"\nProcessing {subtype_name}...")

            # Get patient folders
            patient_folders = [f for f in os.listdir(subtype_path)
                              if os.path.isdir(os.path.join(subtype_path, f))]

            for patient_folder in patient_folders:
                patient_path = os.path.join(subtype_path, patient_folder)

                # Get magnification folders
                mag_folders = [f for f in os.listdir(patient_path)
                              if os.path.isdir(os.path.join(patient_path, f))]

                for mag_folder in mag_folders:
                    mag_path = os.path.join(patient_path, mag_folder)
                    magnification = extract_magnification_from_folder(mag_folder)

                    # Count images
                    image_count = count_images_in_folder(mag_path)
                    malignant_counts[subtype_name][magnification] += image_count

                    if image_count > 0:
                        print(f"  {patient_folder} - {magnification}: {image_count} images")

    return benign_counts, malignant_counts

def display_counts(benign_counts, malignant_counts):
    """Display the counts in a formatted table"""

    print("\n" + "="*80)
    print("BREAKHIS DATASET COUNTS BY MAGNIFICATION")
    print("="*80)

    magnifications = ['40X', '100X', '200X', '400X']

    # Benign subtypes table
    print("\n" + "-"*80)
    print("BENIGN SUBTYPES:")
    print("-"*80)
    print(f"{'Magnification':<15} {'Adenosis':<12} {'Fibroadenoma':<15} {'Phyllodes':<12} {'Tubular':<12} {'TOTAL':<10}")
    print("-"*80)

    benign_totals_by_mag = {'40X': 0, '100X': 0, '200X': 0, '400X': 0}

    for mag in magnifications:
        row = []
        for subtype in ['adenosis', 'fibroadenoma', 'phyllodes_tumor', 'tubular_adenoma']:
            count = benign_counts[subtype][mag]
            row.append(count)
            benign_totals_by_mag[mag] += count

        total = sum(row)
        print(f"{mag:<15} {row[0]:<12,} {row[1]:<15,} {row[2]:<12,} {row[3]:<12,} {total:<10,}")

    print("-"*80)

    # Totals for benign subtypes
    benign_subtype_totals = []
    for subtype in ['adenosis', 'fibroadenoma', 'phyllodes_tumor', 'tubular_adenoma']:
        total = sum(benign_counts[subtype].values())
        benign_subtype_totals.append(total)

    print(f"{'TOTAL':<15} {benign_subtype_totals[0]:<12,} {benign_subtype_totals[1]:<15,} {benign_subtype_totals[2]:<12,} {benign_subtype_totals[3]:<12,} {sum(benign_subtype_totals):<10,}")

    # Malignant subtypes table
    print("\n" + "-"*80)
    print("MALIGNANT SUBTYPES:")
    print("-"*80)
    print(f"{'Magnification':<15} {'Ductal':<12} {'Lobular':<12} {'Mucinous':<12} {'Papillary':<12} {'TOTAL':<10}")
    print("-"*80)

    malignant_totals_by_mag = {'40X': 0, '100X': 0, '200X': 0, '400X': 0}

    for mag in magnifications:
        row = []
        for subtype in ['ductal_carcinoma', 'lobular_carcinoma', 'mucinous_carcinoma', 'papillary_carcinoma']:
            count = malignant_counts[subtype][mag]
            row.append(count)
            malignant_totals_by_mag[mag] += count

        total = sum(row)
        print(f"{mag:<15} {row[0]:<12,} {row[1]:<12,} {row[2]:<12,} {row[3]:<12,} {total:<10,}")

    print("-"*80)

    # Totals for malignant subtypes
    malignant_subtype_totals = []
    for subtype in ['ductal_carcinoma', 'lobular_carcinoma', 'mucinous_carcinoma', 'papillary_carcinoma']:
        total = sum(malignant_counts[subtype].values())
        malignant_subtype_totals.append(total)

    print(f"{'TOTAL':<15} {malignant_subtype_totals[0]:<12,} {malignant_subtype_totals[1]:<12,} {malignant_subtype_totals[2]:<12,} {malignant_subtype_totals[3]:<12,} {sum(malignant_subtype_totals):<10,}")

    # Grand totals
    print("\n" + "="*80)
    total_benign = sum(benign_subtype_totals)
    total_malignant = sum(malignant_subtype_totals)
    print(f"TOTAL BENIGN IMAGES: {total_benign:,}")
    print(f"TOTAL MALIGNANT IMAGES: {total_malignant:,}")
    print(f"GRAND TOTAL IMAGES: {total_benign + total_malignant:,}")
    print("="*80)

# Main execution
base_path = '/content/drive/'
print("Starting to process BreakHis dataset...")

# Process dataset
benign_counts, malignant_counts = process_breakhis_dataset(base_path)

if benign_counts and malignant_counts:
    # Display the counts
    display_counts(benign_counts, malignant_counts)

    # Create a detailed CSV
    print("\n" + "="*80)
    print("CREATING DETAILED CSV REPORT")
    print("="*80)

    # Prepare data for CSV
    rows = []
    magnifications = ['40X', '100X', '200X', '400X']

    # Add benign data
    for mag in magnifications:
        for subtype in ['adenosis', 'fibroadenoma', 'phyllodes_tumor', 'tubular_adenoma']:
            rows.append({
                'Label': 'Benign',
                'Subtype': subtype.replace('_', ' ').title(),
                'Magnification': mag,
                'Count': benign_counts[subtype][mag]
            })

    # Add malignant data
    for mag in magnifications:
        for subtype in ['ductal_carcinoma', 'lobular_carcinoma', 'mucinous_carcinoma', 'papillary_carcinoma']:
            rows.append({
                'Label': 'Malignant',
                'Subtype': subtype.replace('_', ' ').title(),
                'Magnification': mag,
                'Count': malignant_counts[subtype][mag]
            })

    # Create DataFrame and save
    df = pd.DataFrame(rows)
    output_path = '/content/drive/MyDrive/datasets/breakhis_detailed_counts.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Detailed counts saved to: {output_path}")

    # Also create a pivot table for easier viewing
    pivot = df.pivot_table(index=['Label', 'Subtype'], columns='Magnification', values='Count', fill_value=0)
    pivot['Total'] = pivot.sum(axis=1)

    pivot_output = '/content/drive/MyDrive/datasets/breakhis_pivot_table.csv'
    pivot.to_csv(pivot_output)
    print(f"✅ Pivot table saved to: {pivot_output}")

else:
    print("\n❌ No data found!")



import os
import pandas as pd
from google.colab import drive
import re

# Mount Google Drive
drive.mount('/content/drive')

def extract_patient_id_from_mammography_filename(filename):
    """
    Extract patient ID from mammography image filename
    You may need to customize this based on your filename patterns
    """
    # Remove file extension
    name_without_ext = os.path.splitext(filename)[0]

    # Common patterns for mammography filenames - customize as needed
    patterns = [
        r'^(\d+)',                    # Just numbers at start
        r'^([A-Za-z0-9_]+)',           # Alphanumeric with underscores
        r'(benign|malignant)[-_](\d+)', # Pattern with label in filename
        r'patient_(\d+)',               # patient_123 format
        r'case_(\d+)'                    # case_123 format
    ]

    for pattern in patterns:
        match = re.search(pattern, name_without_ext, re.IGNORECASE)
        if match:
            # Return the first capturing group
            return match.group(1)

    # If no pattern matches, return the filename without extension
    return name_without_ext

def process_mammography_dataset(base_path):
    """
    Process mammography dataset with simple structure:
    - content/drive/MyDrive/datasets/mammography1/CLAHE_images/benign/ (PNG images)
    - content/drive/MyDrive/datasets/mammography1/CLAHE_images/malignant/ (PNG images)
    """
    data = []

    # Define the base path for mammography dataset
    mammography_base = os.path.join(base_path, 'MyDrive/datasets/mammography1/CLAHE_images')

    print(f"\n{'='*60}")
    print("PROCESSING MAMMOGRAPHY DATASET")
    print(f"{'='*60}")
    print(f"Base path: {mammography_base}")
    print(f"Path exists: {os.path.exists(mammography_base)}")

    if not os.path.exists(mammography_base):
        print(f"\n❌ Mammography path not found: {mammography_base}")
        print("Checking alternative paths...")

        # Try alternative paths
        alt_paths = [
            os.path.join(base_path, 'MyDrive/datasets/mammography1/CLAHE_images')
        ]

        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                print(f"Found alternative path: {alt_path}")
                mammography_base = alt_path
                break
        else:
            return data

    # Process benign and malignant folders
    for label in ['benign', 'malignant']:
        label_path = os.path.join(mammography_base, label)

        print(f"\nProcessing {label.upper()} folder:")
        print(f"Path: {label_path}")
        print(f"Exists: {os.path.exists(label_path)}")

        if os.path.exists(label_path):
            try:
                # Get all PNG files in the folder
                all_files = os.listdir(label_path)
                png_files = [f for f in all_files
                           if f.lower().endswith('.png') and
                           os.path.isfile(os.path.join(label_path, f))]

                print(f"Found {len(png_files)} PNG images")

                # Process each image
                for i, filename in enumerate(png_files):
                    full_path = os.path.join(label_path, filename)

                    # Extract patient ID from filename
                    patient_id = extract_patient_id_from_mammography_filename(filename)

                    # Get file size for additional info
                    file_size = os.path.getsize(full_path)

                    data.append({
                        'patient_id': patient_id,
                        'path': full_path,
                        'modality': 'mammography',
                        'label': label,
                        'original_filename': filename,
                        'file_size_bytes': file_size,
                        'dataset_source': 'mammography1',
                        'folder': 'CLAHE_images'
                    })

                    # Show progress for first few files
                    if i < 5:
                        print(f"  Added: {filename} -> Patient ID: {patient_id}")

                print(f"✅ Added {len(png_files)} {label} images")

            except Exception as e:
                print(f"Error processing {label_path}: {str(e)}")
        else:
            print(f"⚠️ {label} folder not found at: {label_path}")

    return data

def explore_mammography_structure(base_path):
    """Explore the mammography dataset structure to help with customization"""

    mammography_paths = [
        os.path.join(base_path, 'MyDrive/datasets/mammography1'),
        os.path.join(base_path, 'MyDrive/datasets/mammography'),
        os.path.join(base_path, 'MyDrive/datasets')
    ]

    print("\n" + "="*60)
    print("EXPLORING MAMMOGRAPHY DATASET STRUCTURE")
    print("="*60)

    for base_mammo_path in mammography_paths:
        if os.path.exists(base_mammo_path):
            print(f"\n📁 Found: {base_mammo_path}")

            # Walk through the directory structure with depth control
            for root, dirs, files in os.walk(base_mammo_path):
                # Calculate depth
                level = root.replace(base_mammo_path, '').count(os.sep)

                # Limit depth to 3 levels
                if level > 3:
                    continue

                indent = ' ' * 2 * level
                print(f"{indent}📂 {os.path.basename(root)}/")

                # Show subdirectories at this level
                if level < 3:  # Only show contents for levels less than 3
                    subindent = ' ' * 2 * (level + 1)

                    # Show first 10 directories
                    for d in dirs[:10]:
                        print(f"{subindent}📁 {d}/")

                    # Show a few sample files if at appropriate depth
                    if level >= 1 and files:
                        sample_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.dcm'))][:5]
                        if sample_files:
                            for f in sample_files:
                                print(f"{subindent}📄 {f}")

                    # If we're at level 3 and there are many directories, show count
                    if level == 3 and len(dirs) > 10:
                        print(f"{subindent}... and {len(dirs) - 10} more directories")
        else:
            print(f"\n❌ Not found: {base_mammo_path}")

def analyze_mammography_dataset(df):
    """Analyze the mammography dataset"""

    if df.empty:
        print("\n❌ No data to analyze")
        return

    print("\n" + "="*60)
    print("MAMMOGRAPHY DATASET ANALYSIS")
    print("="*60)

    # Basic statistics
    print(f"\n📊 BASIC STATISTICS:")
    print(f"   Total images: {len(df)}")
    print(f"   Unique patients: {df['patient_id'].nunique()}")

    # Label distribution
    print(f"\n📊 LABEL DISTRIBUTION:")
    label_counts = df['label'].value_counts()
    for label, count in label_counts.items():
        print(f"   {label.upper()}: {count} images ({count/len(df)*100:.1f}%)")
        print(f"      Unique patients: {df[df['label']==label]['patient_id'].nunique()}")

    # File size statistics
    print(f"\n📊 FILE SIZE STATISTICS:")
    print(f"   Average file size: {df['file_size_bytes'].mean()/1024:.1f} KB")
    print(f"   Median file size: {df['file_size_bytes'].median()/1024:.1f} KB")
    print(f"   Min file size: {df['file_size_bytes'].min()/1024:.1f} KB")
    print(f"   Max file size: {df['file_size_bytes'].max()/1024:.1f} KB")

    # Check for potential issues
    print(f"\n🔍 POTENTIAL ISSUES:")

    # Check for duplicate patient IDs within same label
    duplicates = df.duplicated(subset=['patient_id', 'label'], keep=False)
    if duplicates.any():
        duplicate_count = duplicates.sum()
        print(f"   ⚠️ Found {duplicate_count} images with duplicate patient_id/label combinations")

        # Show examples
        duplicate_examples = df[duplicates].groupby(['patient_id', 'label']).size().reset_index(name='count')
        duplicate_examples = duplicate_examples[duplicate_examples['count'] > 1]
        if not duplicate_examples.empty:
            print(f"   Example: Patient {duplicate_examples.iloc[0]['patient_id']} has {duplicate_examples.iloc[0]['count']} images in {duplicate_examples.iloc[0]['label']} folder")
    else:
        print(f"   ✅ No duplicate patient_id/label combinations found")

    # Check for missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"   ⚠️ Missing values found:")
        for col, count in missing[missing>0].items():
            print(f"      - {col}: {count}")
    else:
        print(f"   ✅ No missing values found")

    # Verify file paths exist
    print(f"\n🔍 VERIFYING FILE PATHS:")
    missing_files = 0
    for idx, row in df.iterrows():
        if not os.path.exists(row['path']):
            missing_files += 1
            if missing_files <= 5:
                print(f"   ⚠️ Missing file: {row['path']}")

    if missing_files > 0:
        print(f"   ⚠️ Total missing files: {missing_files}")
    else:
        print(f"   ✅ All file paths verified!")

def main():
    # Base path for Google Drive
    base_path = '/content/drive/'

    print("Starting to process mammography dataset...")

    # First, explore the structure to help with debugging
    explore_mammography_structure(base_path)

    # Process mammography dataset
    all_data = process_mammography_dataset(base_path)

    # Create DataFrame
    if not all_data:
        print("\n❌ No mammography data found!")
        print("\nPlease check:")
        print("1. Is the path correct? Current path: /content/drive/MyDrive/datasets/mammography1/CLAHE_images/")
        print("2. Does the folder contain 'benign' and 'malignant' subfolders?")
        print("3. Are the images in PNG format?")

        # Try to find any mammography-related folders
        print("\nSearching for any mammography folders...")
        search_base = '/content/drive/MyDrive/datasets/'
        if os.path.exists(search_base):
            try:
                mammo_folders = [f for f in os.listdir(search_base) if 'mammo' in f.lower()]
                if mammo_folders:
                    print(f"Found potential mammography folders: {mammo_folders}")
                    for folder in mammo_folders:
                        folder_path = os.path.join(search_base, folder)
                        print(f"\nContents of {folder}:")
                        try:
                            contents = os.listdir(folder_path)[:10]
                            for item in contents:
                                print(f"  - {item}")
                        except:
                            print(f"  Could not list contents")
            except:
                print(f"  Error accessing {search_base}")

        return None

    df = pd.DataFrame(all_data)

    # Remove any duplicates based on path
    df = df.drop_duplicates(subset=['path'], keep='first')

    # Sort the data
    df = df.sort_values(['label', 'patient_id'])

    # Display summary
    print(f"\n{'='*60}")
    print("MAMMOGRAPHY DATASET SUMMARY")
    print(f"{'='*60}")
    print(f"Total images collected: {len(df)}")

    print(f"\n📊 Breakdown by label:")
    print(df['label'].value_counts())

    # Save to Excel
    output_path = '/content/drive/MyDrive/datasets/mammography_dataset_catalog.xlsx'
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_excel(output_path, index=False)
    print(f"\n✅ Excel file saved to: {output_path}")

    # Also save as CSV
    csv_output_path = '/content/MyDrive/datasets/mammography_dataset_catalog.csv'
    df.to_csv(csv_output_path, index=False)
    print(f"✅ CSV file saved to: {csv_output_path}")

    # Display first few rows
    print(f"\n📊 First 10 rows of the dataset:")
    display_cols = ['patient_id', 'label', 'original_filename', 'file_size_bytes']
    print(df[display_cols].head(10))

    # Run analysis
    analyze_mammography_dataset(df)

    return df

# Run the main function
df = main()

# If you want to customize the patient ID extraction based on your filename patterns,
# you can modify the extract_patient_id_from_mammography_filename function above.

# Example: If your filenames are like "benign_001.png", "malignant_002.png", etc.
def custom_patient_id_extraction(filename):
    """
    Customize this function based on your actual filename patterns
    """
    # Example patterns - uncomment and modify the one that matches your data

    # Pattern 1: If files are named like "patient_001_benign.png"
    # match = re.search(r'patient_(\d+)', filename, re.IGNORECASE)
    # if match:
    #     return match.group(1)

    # Pattern 2: If files are named like "BENIGN_001.png" or "MALIGNANT_001.png"
    # match = re.search(r'(?:benign|malignant)[-_]?(\d+)', filename, re.IGNORECASE)
    # if match:
    #     return match.group(1)

    # Pattern 3: If files are just numbers like "001.png", "002.png"
    # match = re.search(r'^(\d+)', filename)
    # if match:
    #     return match.group(1)

    # Pattern 4: If files have CBIS-DDSM style names
    # match = re.search(r'(Calc|Mass)-(\d+)', filename, re.IGNORECASE)
    # if match:
    #     return match.group(2)

    # If no pattern matches, use the default extraction
    return extract_patient_id_from_mammography_filename(filename)

# To use the custom function, uncomment the line below:
# if df is not None:
#     df['patient_id'] = df['original_filename'].apply(custom_patient_id_extraction)
#     # Save the updated DataFrame
#     df.to_excel('/content/MyDrive/datasets/mammography_dataset_catalog_updated.xlsx', index=False)
#     print("\n✅ Updated Excel file saved with custom patient IDs")

#combining all the files of modalities into one

import pandas as pd
import os
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

# Define the base path
base_path = '/content/drive/MyDrive/datasets/'

# Define the three dataset files
ultrasound_file = os.path.join(base_path, 'ultrasound_dataset_catalog.xlsx')
mammography_file = os.path.join(base_path, 'mammography_dataset_catalog.xlsx')
breakhis_file = os.path.join(base_path, 'breakhis_dataset_catalog.xlsx')

# Define the common columns we want
common_columns = ['patient_id', 'path', 'modality', 'label']

print("="*60)
print("COMBINING MULTI-MODALITY DATASETS")
print("="*60)

# Initialize an empty list to store dataframes
dataframes = []

# Function to check and standardize dataframe
def process_dataframe(df, modality_name, file_name):
    """Process each dataframe to ensure it has the required columns"""

    # Make a copy to avoid warnings
    df = df.copy()

    # Add modality column if it doesn't exist
    if 'modality' not in df.columns:
        df['modality'] = modality_name

    # Check which of our required columns exist
    existing_cols = [col for col in common_columns if col in df.columns]
    missing_cols = [col for col in common_columns if col not in df.columns]

    if missing_cols:
        print(f"\n⚠️  {file_name} is missing columns: {missing_cols}")

        # Try to map alternative column names
        for missing in missing_cols:
            # Look for alternative column names
            if missing == 'patient_id':
                # Try common variations
                for alt in ['patient', 'patientid', 'pid', 'patient ID', 'Patient_ID']:
                    if alt in df.columns:
                        df['patient_id'] = df[alt]
                        print(f"   ✓ Mapped '{alt}' to 'patient_id'")
                        break
                else:
                    df['patient_id'] = f"unknown_{modality_name}_{len(df)}"
                    print(f"   ⚠️  Created placeholder patient_id")

            elif missing == 'path':
                # If path is missing but we have image paths
                for alt in ['image_path', 'filepath', 'file_path', 'image', 'filename']:
                    if alt in df.columns:
                        df['path'] = df[alt]
                        print(f"   ✓ Mapped '{alt}' to 'path'")
                        break
                else:
                    df['path'] = f"/unknown/path/{modality_name}"
                    print(f"   ⚠️  Created placeholder path")

            elif missing == 'label':
                # Try to find label columns
                for alt in ['class', 'diagnosis', 'category', 'type', 'finding']:
                    if alt in df.columns:
                        df['label'] = df[alt]
                        print(f"   ✓ Mapped '{alt}' to 'label'")
                        break
                else:
                    # Check if we have benign/malignant columns
                    if 'benign' in df.columns and 'malignant' in df.columns:
                        df['label'] = df.apply(lambda x: 'malignant' if x['malignant'] == 1 else 'benign', axis=1)
                        print(f"   ✓ Created label from benign/malignant columns")
                    else:
                        df['label'] = 'unknown'
                        print(f"   ⚠️  Created placeholder label")

    # Keep only the columns we need
    keep_cols = [col for col in common_columns if col in df.columns]
    df = df[keep_cols]

    # Add source file information
    df['source_file'] = file_name

    return df

# Load and process each dataset
print("\n📊 PROCESSING ULTRASOUND DATASET...")
if os.path.exists(ultrasound_file):
    try:
        df_ultrasound = pd.read_excel(ultrasound_file)
        print(f"   ✓ Loaded ultrasound dataset with {len(df_ultrasound)} rows")
        df_ultrasound = process_dataframe(df_ultrasound, 'ultrasound', 'ultrasound_dataset_catalog.xlsx')
        dataframes.append(df_ultrasound)
        print(f"   ✓ Processed ultrasound dataset: {len(df_ultrasound)} rows")
    except Exception as e:
        print(f"   ❌ Error loading ultrasound dataset: {e}")
else:
    print(f"   ❌ Ultrasound file not found: {ultrasound_file}")

print("\n📊 PROCESSING MAMMOGRAPHY DATASET...")
if os.path.exists(mammography_file):
    try:
        df_mammography = pd.read_excel(mammography_file)
        print(f"   ✓ Loaded mammography dataset with {len(df_mammography)} rows")
        df_mammography = process_dataframe(df_mammography, 'mammography', 'mammography_dataset_catalog.xlsx')
        dataframes.append(df_mammography)
        print(f"   ✓ Processed mammography dataset: {len(df_mammography)} rows")
    except Exception as e:
        print(f"   ❌ Error loading mammography dataset: {e}")
else:
    print(f"   ❌ Mammography file not found: {mammography_file}")

print("\n📊 PROCESSING BREAKHIS DATASET...")
if os.path.exists(breakhis_file):
    try:
        df_breakhis = pd.read_excel(breakhis_file)
        print(f"   ✓ Loaded BreakHis dataset with {len(df_breakhis)} rows")
        df_breakhis = process_dataframe(df_breakhis, 'histopathology', 'breakhis_dataset_catalog.xlsx')
        dataframes.append(df_breakhis)
        print(f"   ✓ Processed BreakHis dataset: {len(df_breakhis)} rows")
    except Exception as e:
        print(f"   ❌ Error loading BreakHis dataset: {e}")
else:
    print(f"   ❌ BreakHis file not found: {breakhis_file}")

# Combine all dataframes
if dataframes:
    print("\n" + "="*60)
    print("COMBINING DATASETS")
    print("="*60)

    combined_df = pd.concat(dataframes, ignore_index=True)

    # Remove any duplicates based on path (if same image appears in multiple files)
    initial_count = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=['path'], keep='first')
    duplicates_removed = initial_count - len(combined_df)

    if duplicates_removed > 0:
        print(f"✓ Removed {duplicates_removed} duplicate entries based on path")

    # Sort the combined dataframe
    combined_df = combined_df.sort_values(['modality', 'label', 'patient_id']).reset_index(drop=True)

    # Display summary statistics
    print("\n" + "="*60)
    print("COMBINED DATASET SUMMARY")
    print("="*60)

    print(f"\n📊 Total images across all modalities: {len(combined_df):,}")

    print("\n📊 Breakdown by modality:")
    modality_counts = combined_df['modality'].value_counts()
    for modality, count in modality_counts.items():
        print(f"   {modality}: {count:,} images")

    print("\n📊 Breakdown by label:")
    label_counts = combined_df['label'].value_counts()
    for label, count in label_counts.items():
        print(f"   {label}: {count:,} images")

    print("\n📊 Modality × Label Distribution:")
    cross_tab = pd.crosstab(combined_df['modality'], combined_df['label'])
    print(cross_tab)

    # Check for missing values
    print("\n📊 Missing values check:")
    for col in common_columns:
        missing = combined_df[col].isna().sum()
        if missing > 0:
            print(f"   ⚠️ {col}: {missing} missing values")
        else:
            print(f"   ✓ {col}: No missing values")

    # Save the combined dataset
    output_file = os.path.join(base_path, 'combined_multimodality_dataset.xlsx')
    csv_output_file = os.path.join(base_path, 'combined_multimodality_dataset.csv')

    # Save as Excel
    combined_df.to_excel(output_file, index=False)
    print(f"\n✅ Combined Excel file saved to: {output_file}")

    # Save as CSV
    combined_df.to_csv(csv_output_file, index=False)
    print(f"✅ Combined CSV file saved to: {csv_output_file}")

    # Display first few rows
    print("\n📊 First 10 rows of combined dataset:")
    print(combined_df.head(10))

    # Create a summary statistics file
    summary_data = []
    for modality in combined_df['modality'].unique():
        modality_df = combined_df[combined_df['modality'] == modality]
        for label in modality_df['label'].unique():
            count = len(modality_df[modality_df['label'] == label])
            summary_data.append({
                'Modality': modality,
                'Label': label,
                'Count': count
            })

    summary_df = pd.DataFrame(summary_data)
    summary_output = os.path.join(base_path, 'multimodality_summary.xlsx')
    summary_df.to_excel(summary_output, index=False)
    print(f"✅ Summary statistics saved to: {summary_output}")

    # Additional statistics
    print("\n" + "="*60)
    print("ADDITIONAL STATISTICS")
    print("="*60)

    # Unique patients per modality
    print("\n📊 Unique patients per modality:")
    for modality in combined_df['modality'].unique():
        unique_patients = combined_df[combined_df['modality'] == modality]['patient_id'].nunique()
        print(f"   {modality}: {unique_patients} unique patients")

    # Overall unique patients
    total_unique_patients = combined_df['patient_id'].nunique()
    print(f"\n📊 Total unique patients across all modalities: {total_unique_patients}")

else:
    print("\n❌ No dataframes to combine! Please check if the Excel files exist and are readable.")

print("\n" + "="*60)
print("PROCESS COMPLETED")
print("="*60)

#DAtaset splits

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.rcParams['figure.figsize'] = (15, 10)
sns.set_style("whitegrid")
COLORS = ['#2ecc71', '#3498db', '#e74c3c']  # Green, Blue, Red for Train, Val, Test

def hierarchical_stratified_split(df, patient_col='patient_id', modality_col='modality',
                                 label_col='label', train_ratio=0.8, val_ratio=0.1,
                                 test_ratio=0.1, random_state=42, min_patients_per_group=1):
    """
    Perform hierarchical stratified splitting ensuring all modality-label combinations
    appear in all splits.
    """
    print(f"\n{'='*60}")
    print(f"HIERARCHICAL STRATIFIED SPLITTING ({train_ratio*100:.0f}/{val_ratio*100:.0f}/{test_ratio*100:.0f})")
    print('='*60)

    # Create modality-label groups
    df['modality_label'] = df[modality_col] + '_' + df[label_col]
    groups = df['modality_label'].unique()

    print(f"\n📊 Found {len(groups)} modality-label combinations:")
    for group in groups:
        count = len(df[df['modality_label'] == group])
        patients = df[df['modality_label'] == group][patient_col].nunique()
        print(f"   {group}: {count:,} images from {patients} patients")

    # Initialize splits
    train_patients = []
    val_patients = []
    test_patients = []

    # Process each modality-label group separately
    print("\n🔄 Processing each group hierarchically...")

    for group in groups:
        group_df = df[df['modality_label'] == group]
        group_patients = group_df[patient_col].unique()

        if len(group_patients) < 3:
            print(f"   ⚠️ Group {group} has only {len(group_patients)} patients - placing all in training")
            train_patients.extend(group_patients)
            continue

        # Split patients within this group
        n_patients = len(group_patients)
        n_train = max(1, int(n_patients * train_ratio))
        n_val = max(1, int(n_patients * val_ratio))
        n_test = max(1, n_patients - n_train - n_val)

        # Adjust if rounding causes issues
        if n_train + n_val + n_test > n_patients:
            n_test -= 1
        elif n_train + n_val + n_test < n_patients:
            n_test += 1

        # Split patients
        np.random.seed(random_state)
        shuffled_patients = np.random.permutation(group_patients)

        group_train = shuffled_patients[:n_train]
        group_val = shuffled_patients[n_train:n_train + n_val]
        group_test = shuffled_patients[n_train + n_val:]

        train_patients.extend(group_train)
        val_patients.extend(group_val)
        test_patients.extend(group_test)

        print(f"   ✓ {group}: {n_train}/{n_val}/{n_test} patients split")

    # Create final dataframes
    train_df = df[df[patient_col].isin(train_patients)]
    val_df = df[df[patient_col].isin(val_patients)]
    test_df = df[df[patient_col].isin(test_patients)]

    return train_df, val_df, test_df

def evaluate_split_quality(original_df, train_df, val_df, test_df,
                          modality_col='modality', label_col='label'):
    """Evaluate how well the split preserves original distributions"""

    print("\n" + "="*60)
    print("📊 SPLIT QUALITY EVALUATION")
    print("="*60)

    results = []

    # 1. Overall distribution
    print("\n1️⃣ OVERALL DISTRIBUTION:")
    total = len(original_df)
    for name, split_df in [('Train', train_df), ('Validation', val_df), ('Test', test_df)]:
        pct = len(split_df) / total * 100
        print(f"   {name}: {len(split_df):,} images ({pct:.1f}%)")
        results.append({
            'Split': name,
            'Metric': 'Total Images',
            'Value': len(split_df),
            'Percentage': pct
        })

    # 2. Modality distribution
    print("\n2️⃣ MODALITY DISTRIBUTION (% of total):")
    modalities = original_df[modality_col].unique()

    for modality in modalities:
        orig_count = len(original_df[original_df[modality_col] == modality])
        print(f"\n   {modality.upper()}:")

        for name, split_df in [('Train', train_df), ('Validation', val_df), ('Test', test_df)]:
            split_count = len(split_df[split_df[modality_col] == modality])
            pct = (split_count / orig_count * 100) if orig_count > 0 else 0
            print(f"      {name}: {split_count:,} ({pct:.1f}%)")
            results.append({
                'Split': name,
                'Metric': f'{modality}_count',
                'Value': split_count,
                'Percentage': pct
            })

    # 3. Label distribution within each modality
    print("\n3️⃣ LABEL DISTRIBUTION WITHIN MODALITIES:")
    for modality in modalities:
        print(f"\n   {modality.upper()}:")
        for label in ['benign', 'malignant']:
            orig_count = len(original_df[(original_df[modality_col] == modality) &
                                        (original_df[label_col] == label)])
            if orig_count == 0:
                continue

            print(f"      {label.capitalize()}:")
            for name, split_df in [('Train', train_df), ('Validation', val_df), ('Test', test_df)]:
                split_count = len(split_df[(split_df[modality_col] == modality) &
                                          (split_df[label_col] == label)])
                pct = (split_count / orig_count * 100) if orig_count > 0 else 0
                print(f"         {name}: {split_count:,} ({pct:.1f}%)")
                results.append({
                    'Split': name,
                    'Metric': f'{modality}_{label}',
                    'Value': split_count,
                    'Percentage': pct
                })

    # 4. Statistical test for distribution preservation
    print("\n4️⃣ STATISTICAL VALIDATION:")

    # Chi-square test for modality distribution
    orig_modality = original_df[modality_col].value_counts(normalize=True)
    train_modality = train_df[modality_col].value_counts(normalize=True)

    chi2, p_value = stats.chisquare(train_modality.values * len(train_df),
                                     orig_modality.values * len(train_df))

    print(f"   Chi-square test for modality distribution:")
    print(f"      χ² = {chi2:.4f}, p-value = {p_value:.4f}")
    if p_value > 0.05:
        print(f"      ✅ No significant difference (p > 0.05)")
    else:
        print(f"      ⚠️ Significant difference detected (p < 0.05)")

    results.append({
        'Split': 'Validation',
        'Metric': 'chi_square_p_value',
        'Value': p_value,
        'Percentage': 100
    })

    return pd.DataFrame(results)

def plot_split_visualizations(original_df, train_df, val_df, test_df,
                            modality_col='modality', label_col='label'):
    """Create comprehensive visualizations of the splits"""

    fig = plt.figure(figsize=(20, 16))

    # 1. Pie chart of split sizes
    ax1 = plt.subplot(3, 3, 1)
    sizes = [len(train_df), len(val_df), len(test_df)]
    labels = [f'Train\n{len(train_df):,}', f'Validation\n{len(val_df):,}', f'Test\n{len(test_df):,}']
    wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=COLORS,
                                      autopct='%1.1f%%', startangle=90)
    for text in texts:
        text.set_fontsize(11)
        text.set_fontweight('bold')
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax1.set_title('Dataset Split Distribution', fontsize=14, fontweight='bold', pad=20)

    # 2. Modality distribution comparison
    ax2 = plt.subplot(3, 3, 2)
    modalities = original_df[modality_col].unique()
    x = np.arange(len(modalities))
    width = 0.2

    orig_counts = [len(original_df[original_df[modality_col] == m]) for m in modalities]
    train_counts = [len(train_df[train_df[modality_col] == m]) for m in modalities]
    val_counts = [len(val_df[val_df[modality_col] == m]) for m in modalities]
    test_counts = [len(test_df[test_df[modality_col] == m]) for m in modalities]

    ax2.bar(x - 1.5*width, orig_counts, width, label='Original', color='gray', alpha=0.5)
    ax2.bar(x - 0.5*width, train_counts, width, label='Train', color=COLORS[0])
    ax2.bar(x + 0.5*width, val_counts, width, label='Validation', color=COLORS[1])
    ax2.bar(x + 1.5*width, test_counts, width, label='Test', color=COLORS[2])

    ax2.set_xlabel('Modality', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax2.set_title('Modality Distribution Across Splits', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.capitalize() for m in modalities])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Label distribution within each modality (stacked bar)
    ax3 = plt.subplot(3, 3, 3)

    # Prepare data for stacked bars
    labels_data = []
    for modality in modalities:
        for label in ['benign', 'malignant']:
            labels_data.append(f"{modality}\n{label}")

    train_vals = []
    val_vals = []
    test_vals = []

    for modality in modalities:
        for label in ['benign', 'malignant']:
            train_vals.append(len(train_df[(train_df[modality_col] == modality) &
                                          (train_df[label_col] == label)]))
            val_vals.append(len(val_df[(val_df[modality_col] == modality) &
                                      (val_df[label_col] == label)]))
            test_vals.append(len(test_df[(test_df[modality_col] == modality) &
                                        (test_df[label_col] == label)]))

    x = np.arange(len(labels_data))
    ax3.bar(x, train_vals, label='Train', color=COLORS[0])
    ax3.bar(x, val_vals, bottom=train_vals, label='Validation', color=COLORS[1])
    ax3.bar(x, test_vals, bottom=np.array(train_vals) + np.array(val_vals),
            label='Test', color=COLORS[2])

    ax3.set_xlabel('Modality-Label Combination', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax3.set_title('Stacked Distribution by Modality and Label', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels_data, rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Heatmap of class distribution
    ax4 = plt.subplot(3, 3, 4)

    # Create pivot tables
    orig_pivot = pd.crosstab(original_df[modality_col], original_df[label_col])
    train_pivot = pd.crosstab(train_df[modality_col], train_df[label_col])
    val_pivot = pd.crosstab(val_df[modality_col], val_df[label_col])
    test_pivot = pd.crosstab(test_df[modality_col], test_df[label_col])

    # Combine for heatmap
    all_data = pd.concat([orig_pivot, train_pivot, val_pivot, test_pivot],
                        keys=['Original', 'Train', 'Val', 'Test'])
    sns.heatmap(all_data, annot=True, fmt='d', cmap='YlOrRd', ax=ax4)
    ax4.set_title('Class Distribution Heatmap', fontsize=14, fontweight='bold')

    # 5. Patient distribution across splits
    ax5 = plt.subplot(3, 3, 5)

    unique_patients = original_df['patient_id'].unique()
    patient_split_counts = {'Train': 0, 'Validation': 0, 'Test': 0}

    for pid in unique_patients:
        if pid in train_df['patient_id'].values:
            patient_split_counts['Train'] += 1
        elif pid in val_df['patient_id'].values:
            patient_split_counts['Validation'] += 1
        elif pid in test_df['patient_id'].values:
            patient_split_counts['Test'] += 1

    ax5.bar(patient_split_counts.keys(), patient_split_counts.values(), color=COLORS)
    ax5.set_xlabel('Split', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Number of Unique Patients', fontsize=12, fontweight='bold')
    ax5.set_title('Patient Distribution Across Splits', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (k, v) in enumerate(patient_split_counts.items()):
        ax5.text(i, v + 5, f'{v:,}', ha='center', va='bottom', fontweight='bold')

    # 6. Percentage distribution comparison
    ax6 = plt.subplot(3, 3, 6)

    # Calculate percentages for each modality-label combination
    combinations = original_df['modality_label'].value_counts().index

    orig_pcts = []
    train_pcts = []
    val_pcts = []
    test_pcts = []

    for combo in combinations:
        orig_pcts.append(len(original_df[original_df['modality_label'] == combo]) / len(original_df) * 100)
        train_pcts.append(len(train_df[train_df['modality_label'] == combo]) / len(train_df) * 100)
        val_pcts.append(len(val_df[val_df['modality_label'] == combo]) / len(val_df) * 100)
        test_pcts.append(len(test_df[test_df['modality_label'] == combo]) / len(test_df) * 100)

    x = np.arange(len(combinations))
    width = 0.2

    ax6.bar(x - 1.5*width, orig_pcts, width, label='Original', color='gray', alpha=0.5)
    ax6.bar(x - 0.5*width, train_pcts, width, label='Train', color=COLORS[0])
    ax6.bar(x + 0.5*width, val_pcts, width, label='Validation', color=COLORS[1])
    ax6.bar(x + 1.5*width, test_pcts, width, label='Test', color=COLORS[2])

    ax6.set_xlabel('Modality-Label Combination', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax6.set_title('Percentage Distribution Comparison', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels([c.replace('_', '\n') for c in combinations], rotation=45, ha='right')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def compare_split_ratios(file_path, ratios=[(0.8, 0.1, 0.1), (0.7, 0.15, 0.15), (0.6, 0.2, 0.2)]):
    """Compare different split ratios and help choose the best one"""

    print("\n" + "="*70)
    print("COMPARING DIFFERENT SPLIT RATIOS")
    print("="*70)

    # Load data
    df = pd.read_excel(file_path)
    df['modality_label'] = df['modality'] + '_' + df['label']

    results = []

    for train_r, val_r, test_r in ratios:
        print(f"\n{'-'*50}")
        print(f"Testing {train_r*100:.0f}/{val_r*100:.0f}/{test_r*100:.0f} split")
        print('-'*50)

        # Perform split
        train_df, val_df, test_df = hierarchical_stratified_split(
            df, train_ratio=train_r, val_ratio=val_r, test_ratio=test_r,
            random_state=42
        )

        # Evaluate
        eval_df = evaluate_split_quality(df, train_df, val_df, test_df)

        # Calculate metrics
        metrics = {
            'split': f"{train_r*100:.0f}/{val_r*100:.0f}/{test_r*100:.0f}",
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'total': len(df),
            'train_pct': len(train_df)/len(df)*100,
            'val_pct': len(val_df)/len(df)*100,
            'test_pct': len(test_df)/len(df)*100,
            'missing_combos': 0
        }

        # Check if all modality-label combos appear in each split
        for split_df, split_name in [(train_df, 'train'), (val_df, 'test'), (test_df, 'val')]:
            present_combos = set(split_df['modality_label'].unique())
            all_combos = set(df['modality_label'].unique())
            missing = all_combos - present_combos
            metrics[f'missing_in_{split_name}'] = len(missing)
            metrics['missing_combos'] += len(missing)

        results.append(metrics)

        # Plot for this ratio
        plot_split_visualizations(df, train_df, val_df, test_df)

    # Compare results
    print("\n" + "="*70)
    print("📊 SPLIT RATIO COMPARISON SUMMARY")
    print("="*70)

    comparison_df = pd.DataFrame(results)
    print(comparison_df.to_string(index=False))

    # Recommendation
    print("\n" + "="*70)
    print("✅ RECOMMENDATION")
    print("="*70)

    # Find best split (minimize missing combos while maximizing training data)
    best_split = min(results, key=lambda x: (x['missing_combos'], -x['train_pct']))

    print(f"\nBased on the analysis, the recommended split ratio is: {best_split['split']}")
    print(f"\nReasons:")
    print(f"• Missing modality-label combinations: {best_split['missing_combos']}")
    print(f"• Training set size: {best_split['train_size']:,} images ({best_split['train_pct']:.1f}%)")
    print(f"• Validation set size: {best_split['val_size']:,} images ({best_split['val_pct']:.1f}%)")
    print(f"• Test set size: {best_split['test_size']:,} images ({best_split['test_pct']:.1f}%)")

    return comparison_df, best_split

def main():
    # Load the consolidated dataset
    file_path = '/content/drive/MyDrive/datasets/combined_multimodality_dataset.xlsx'

    print("📂 Loading consolidated multi-modality dataset...")
    df = pd.read_excel(file_path)
    print(f"✅ Loaded {len(df):,} images from {df['modality'].nunique()} modalities")
    print(f"   Modalities: {list(df['modality'].unique())}")
    print(f"   Labels: {list(df['label'].unique())}")
    print(f"   Unique patients: {df['patient_id'].nunique():,}")

    # Compare different split ratios
    ratios_to_test = [
        (0.8, 0.1, 0.1),   # 80/10/10
        (0.7, 0.15, 0.15), # 70/15/15
        (0.6, 0.2, 0.2)    # 60/20/20
    ]

    comparison_df, best_split = compare_split_ratios(file_path, ratios_to_test)

    # Generate the final split with best ratio
    print("\n" + "="*70)
    print("📝 GENERATING FINAL SPLIT WITH BEST RATIO")
    print("="*70)

    # Parse the best split ratio
    train_r, val_r, test_r = [float(x)/100 for x in best_split['split'].split('/')]

    # Perform final split
    train_df, val_df, test_df = hierarchical_stratified_split(
        df, train_ratio=train_r, val_ratio=val_r, test_ratio=test_r,
        random_state=42
    )

    # Final evaluation
    eval_df = evaluate_split_quality(df, train_df, val_df, test_df)

    # Final plots
    plot_split_visualizations(df, train_df, val_df, test_df)

    # Save splits
    print("\n💾 Saving final splits to Google Drive...")
    output_base = '/content/drive/MyDrive/datasets/splits/'
    import os
    os.makedirs(output_base, exist_ok=True)

    train_df.to_csv(f'{output_base}train_split.csv', index=False)
    val_df.to_csv(f'{output_base}val_split.csv', index=False)
    test_df.to_csv(f'{output_base}test_split.csv', index=False)

    # Save split metadata
    metadata = {
        'split_ratio': best_split['split'],
        'total_images': len(df),
        'train_images': len(train_df),
        'val_images': len(val_df),
        'test_images': len(test_df),
        'train_patients': train_df['patient_id'].nunique(),
        'val_patients': val_df['patient_id'].nunique(),
        'test_patients': test_df['patient_id'].nunique(),
        'modalities': ', '.join(df['modality'].unique()),
        'random_state': 42
    }

    pd.Series(metadata).to_csv(f'{output_base}split_metadata.csv')

    print(f"✅ Train split: {len(train_df):,} images")
    print(f"✅ Validation split: {len(val_df):,} images")
    print(f"✅ Test split: {len(test_df):,} images")
    print(f"✅ Metadata saved to {output_base}")

    return train_df, val_df, test_df, metadata

# Run the complete analysis
if __name__ == "__main__":
    train_df, val_df, test_df, metadata = main()



# ====================================================================================================
# 2. ULTRASOUND - preprocessing and DenseNet-121 training
# ====================================================================================================

#Preprocessing of Ultrasound/Mammography/Histopathology

#First check on ultrasound

import cv2
import numpy as np
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# =============================================================================
# PREPROCESSOR CLASS
# =============================================================================
class UltrasoundPreprocessor:
    def __init__(self, stats_file: str = None):
        self.stats = {'mean': None, 'std': None}
        if stats_file and os.path.exists(stats_file):
            self.load_statistics(stats_file)

    def compute_global_statistics(self, image_paths, batch_size=500):
        count, mean, M2 = 0, np.zeros(3), np.zeros(3)
        for batch_start in range(0, len(image_paths), batch_size):
            batch_end = min(batch_start + batch_size, len(image_paths))
            batch_pixels = []
            for path in image_paths[batch_start:batch_end]:
                img = cv2.imread(path)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                l,a,b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                l = clahe.apply(l)
                img = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2RGB)
                img = cv2.resize(img, (224,224))
                batch_pixels.append(img.reshape(-1,3))
            if batch_pixels:
                batch_pixels = np.vstack(batch_pixels)
                batch_count = len(batch_pixels)
                batch_mean = np.mean(batch_pixels, axis=0)
                batch_M2 = np.sum((batch_pixels - batch_mean)**2, axis=0)
                delta = batch_mean - mean
                mean += delta * batch_count / (count + batch_count)
                M2 += batch_M2 + delta**2 * count * batch_count / (count + batch_count)
                count += batch_count
        std = np.sqrt(M2 / count) if count > 0 else np.ones(3)
        self.stats['mean'], self.stats['std'] = mean.astype(np.float32), std.astype(np.float32)
        return self.stats['mean'], self.stats['std']

    def preprocess(self, image_path, use_global_stats=True):
        img = cv2.imread(image_path)
        if img is None: return np.zeros((224,224,3), dtype=np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l,a,b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        img = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2RGB)
        img = cv2.resize(img, (224,224), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        if use_global_stats and self.stats['mean'] is not None:
            mean, std = self.stats['mean'], self.stats['std']
            img = (img - mean) / (std + 1e-8)
            img = np.clip(img, -3.5, 3.5)
        else:
            img /= 255.0
        return img

    def save_statistics(self, filepath):
        with open(filepath, 'wb') as f: pickle.dump(self.stats, f)

    def load_statistics(self, filepath):
        with open(filepath, 'rb') as f: self.stats = pickle.load(f)

# =============================================================================
# PATHS
# =============================================================================
BASE = "/content/drive/MyDrive/Splits/Preprocessing"
INPUT_CSVS = {
    "train": f"{BASE}/train_split.csv",
    "val": f"{BASE}/val_split.csv",
    "test": f"{BASE}/test_split.csv"
}
OUTPUT_DIRS = {
    "train": f"{BASE}/Preprocessing/train/images",
    "val": f"{BASE}/Preprocessing/val/images",
    "test": f"{BASE}/Preprocessing/test/images"
}
OUTPUT_CSVS = {
    "train": f"{BASE}/Preprocessing/train_split_processed.csv",
    "val": f"{BASE}/Preprocessing/val_split_processed.csv",
    "test": f"{BASE}/Preprocessing/test_split_processed.csv"
}
STATS_PATH = f"{BASE}/Preprocessing/global_stats.pkl"
FIGURES_DIR = f"{BASE}/Preprocessing/figures"

# =============================================================================
# PIPELINE FUNCTIONS
# =============================================================================
def setup_directories():
    for d in OUTPUT_DIRS.values():
        os.makedirs(d, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

def load_split(csv_path):
    df = pd.read_csv(csv_path)
    if "modality" in df.columns:
        df = df[df["modality"]=="ultrasound"].copy()
    return df

def process_split(df, split, preprocessor, save_format="npy"):
    paths = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{split} split"):
        img = preprocessor.preprocess(row["path"], use_global_stats=True)
        label = row["label"] if "label" in row else "unknown"
        filename = f"{split}_{idx:06d}_{label}.{save_format}"
        filepath = os.path.join(OUTPUT_DIRS[split], filename)
        if save_format=="npy":
            np.save(filepath, img)
        else:
            mean,std = preprocessor.stats["mean"], preprocessor.stats["std"]
            img_uint8 = (img*std+mean).clip(0,255).astype(np.uint8)
            cv2.imwrite(filepath, cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR))
        paths.append(filepath)
    df["processed_path"] = paths
    df.to_csv(OUTPUT_CSVS[split], index=False)
    return df

def run_pipeline():
    setup_directories()
    preprocessor = UltrasoundPreprocessor()
    # compute or load stats
    if os.path.exists(STATS_PATH):
        preprocessor.load_statistics(STATS_PATH)
    else:
        train_df = load_split(INPUT_CSVS["train"])
        mean,std = preprocessor.compute_global_statistics(train_df["path"].tolist())
        preprocessor.save_statistics(STATS_PATH)
    processed = {}
    for split in ["train","val","test"]:
        df = load_split(INPUT_CSVS[split])
        processed[split] = process_split(df, split, preprocessor)
    return processed, preprocessor

# =============================================================================
# VISUALIZATION FOR PAPER FIGURES (COMPLETED)
# =============================================================================

def visualize_pipeline_steps(preprocessor, image_path, label="unknown", save_path=None):
    """
    Figure 1: Shows each step of the preprocessing pipeline
    Use this to demonstrate your methodology
    """
    original = cv2.imread(image_path)
    if original is None: return

    # Step 1: Original
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    # Step 2: Denoised
    denoised = cv2.fastNlMeansDenoisingColored(original_rgb, None, 7, 7, 7, 21)

    # Step 3: CLAHE
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_eq = clahe.apply(l)
    clahe_img = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)

    # Step 4: Resized
    resized = cv2.resize(clahe_img, (224,224), interpolation=cv2.INTER_AREA)

    # Step 5: Final normalized (visualizable form)
    processed = preprocessor.preprocess(image_path)
    mean, std = preprocessor.stats["mean"], preprocessor.stats["std"]
    vis_processed = (processed * std + mean).clip(0, 255).astype(np.uint8)

    # Create figure with 5 subplots
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))

    images = [
        (original_rgb, "Original"),
        (denoised, "Denoised\n(NL-means)"),
        (clahe_img, "CLAHE\n(clip=2.0)"),
        (resized, f"Resized\n(224×224)"),
        (vis_processed, "Normalized\n(Z-score)")
    ]

    for i, (img, title) in enumerate(images):
        axes[i].imshow(img)
        axes[i].set_title(title, fontsize=12, fontweight='bold')
        axes[i].axis('off')

    plt.suptitle(f"Ultrasound Preprocessing Pipeline - {label.capitalize()} Case",
                fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.show()

def visualize_benign_vs_malignant(preprocessor, csv_path, num_samples=3, save_path=None):
    """
    Figure 2: Side-by-side comparison of benign vs malignant cases
    Shows both original and preprocessed images for comparison
    """
    df = pd.read_csv(csv_path)

    # Get samples
    benign_df = df[df["label"] == "benign"].head(num_samples)
    malignant_df = df[df["label"] == "malignant"].head(num_samples)

    n_samples = min(len(benign_df), len(malignant_df), num_samples)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4*n_samples))

    for row in range(n_samples):
        # Benign case
        benign_path = benign_df.iloc[row]["path"]
        benign_img = cv2.imread(benign_path)
        if benign_img is not None:
            benign_rgb = cv2.cvtColor(benign_img, cv2.COLOR_BGR2RGB)
            benign_processed = preprocessor.preprocess(benign_path)
            mean, std = preprocessor.stats["mean"], preprocessor.stats["std"]
            benign_display = (benign_processed * std + mean).clip(0, 255).astype(np.uint8)

            axes[row, 0].imshow(benign_rgb)
            axes[row, 1].imshow(benign_display)

        # Malignant case
        malignant_path = malignant_df.iloc[row]["path"]
        malignant_img = cv2.imread(malignant_path)
        if malignant_img is not None:
            malignant_rgb = cv2.cvtColor(malignant_img, cv2.COLOR_BGR2RGB)
            malignant_processed = preprocessor.preprocess(malignant_path)
            malignant_display = (malignant_processed * std + mean).clip(0, 255).astype(np.uint8)

            axes[row, 2].imshow(malignant_rgb)
            axes[row, 3].imshow(malignant_display)

        # Labels
        axes[row, 0].set_ylabel(f"Benign\nSample {row+1}", fontsize=11, fontweight='bold')
        axes[row, 2].set_ylabel(f"Malignant\nSample {row+1}", fontsize=11, fontweight='bold')

        # Turn off axes
        for col in range(4):
            axes[row, col].axis('off')

    # Column headers
    axes[0, 0].set_title("Benign\nOriginal", fontsize=13, fontweight='bold')
    axes[0, 1].set_title("Benign\nPreprocessed", fontsize=13, fontweight='bold')
    axes[0, 2].set_title("Malignant\nOriginal", fontsize=13, fontweight='bold')
    axes[0, 3].set_title("Malignant\nPreprocessed", fontsize=13, fontweight='bold')

    plt.suptitle("Comparison of Benign and Malignant Cases Before and After Preprocessing",
                fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def visualize_histogram_comparison(preprocessor, csv_path, num_samples=2, save_path=None):
    """
    Figure 3: Histogram comparison showing intensity distribution changes
    Demonstrates the effect of normalization
    """
    df = pd.read_csv(csv_path)

    # Get one benign and one malignant sample
    benign_sample = df[df["label"] == "benign"].iloc[0] if len(df[df["label"] == "benign"]) > 0 else None
    malignant_sample = df[df["label"] == "malignant"].iloc[0] if len(df[df["label"] == "malignant"]) > 0 else None

    samples = []
    if benign_sample is not None:
        samples.append(("Benign", benign_sample))
    if malignant_sample is not None:
        samples.append(("Malignant", malignant_sample))

    fig, axes = plt.subplots(len(samples), 2, figsize=(12, 5*len(samples)))

    for idx, (label, sample) in enumerate(samples):
        # Original image
        original = cv2.imread(sample["path"])
        if original is None: continue
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        # Preprocessed image
        processed = preprocessor.preprocess(sample["path"])
        mean, std = preprocessor.stats["mean"], preprocessor.stats["std"]
        processed_display = (processed * std + mean).clip(0, 255).astype(np.uint8)

        # Plot histograms
        axes[idx, 0].hist(original_rgb.ravel(), bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[idx, 0].set_title(f"{label} - Original Histogram", fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel("Pixel Intensity", fontsize=10)
        axes[idx, 0].set_ylabel("Frequency", fontsize=10)
        axes[idx, 0].grid(True, alpha=0.3)

        axes[idx, 1].hist(processed_display.ravel(), bins=50, alpha=0.7, color='red', edgecolor='black')
        axes[idx, 1].set_title(f"{label} - Preprocessed Histogram", fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel("Pixel Intensity", fontsize=10)
        axes[idx, 1].set_ylabel("Frequency", fontsize=10)
        axes[idx, 1].grid(True, alpha=0.3)

    plt.suptitle("Pixel Intensity Distribution Before and After Preprocessing",
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def visualize_sample_grid(preprocessor, csv_path, label=None, num_samples=9, save_path=None):
    """
    Figure 4: Grid of preprocessed samples
    Shows diversity of preprocessed images
    """
    df = pd.read_csv(csv_path)
    if label and "label" in df.columns:
        df = df[df["label"] == label]

    samples = df.head(num_samples)
    n_samples = len(samples)

    cols = 3
    rows = int(np.ceil(n_samples / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
    axes = axes.flatten() if rows * cols > 1 else [axes]

    mean, std = preprocessor.stats["mean"], preprocessor.stats["std"]

    for idx, (_, row) in enumerate(samples.iterrows()):
        if idx >= len(axes):
            break

        # Load preprocessed image
        if os.path.exists(row["processed_path"]):
            img = np.load(row["processed_path"])
            # Denormalize for display
            img_display = (img * std + mean).clip(0, 255).astype(np.uint8)

            axes[idx].imshow(img_display)
            patient_id = row.get("patient_id", "unknown")
            label_text = row.get("label", "unknown")
            axes[idx].set_title(f"Patient: {patient_id}\nLabel: {label_text}", fontsize=9)
            axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].axis('off')

    title = f"Preprocessed Ultrasound Images - {label.capitalize() if label else 'All'} Cases"
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def visualize_statistics_summary(preprocessor, save_path=None):
    """
    Figure 5: Summary of global statistics
    Bar chart showing mean and std per channel
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    mean = preprocessor.stats["mean"]
    std = preprocessor.stats["std"]
    channels = ['Red', 'Green', 'Blue']
    colors = ['red', 'green', 'blue']

    # Mean plot
    bars1 = ax1.bar(channels, mean, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_title("Global Mean per Channel", fontsize=13, fontweight='bold')
    ax1.set_ylabel("Mean Pixel Value", fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars1, mean):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Std plot
    bars2 = ax2.bar(channels, std, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_title("Global Standard Deviation per Channel", fontsize=13, fontweight='bold')
    ax2.set_ylabel("Standard Deviation", fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars2, std):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.suptitle("Ultrasound Dataset Global Statistics", fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# MAIN EXECUTION WITH VISUALIZATIONS
# =============================================================================

if __name__ == "__main__":
    # Run preprocessing pipeline
    print("🚀 Running ultrasound preprocessing pipeline...")
    processed_dfs, preprocessor = run_pipeline()

    print("\n📊 Generating visualizations for research paper...")

    # Get train dataframe for visualizations
    train_df = pd.read_csv(OUTPUT_CSVS["train"])

    # Figure 1: Pipeline steps (benign and malignant)
    benign_sample = train_df[train_df["label"]=="benign"]["path"].iloc[0] if len(train_df[train_df["label"]=="benign"]) > 0 else None
    malignant_sample = train_df[train_df["label"]=="malignant"]["path"].iloc[0] if len(train_df[train_df["label"]=="malignant"]) > 0 else None

    if benign_sample:
        visualize_pipeline_steps(preprocessor, benign_sample, label="benign",
                                save_path=f"{FIGURES_DIR}/pipeline_benign.png")

    if malignant_sample:
        visualize_pipeline_steps(preprocessor, malignant_sample, label="malignant",
                                save_path=f"{FIGURES_DIR}/pipeline_malignant.png")

    # Figure 2: Benign vs Malignant comparison
    visualize_benign_vs_malignant(preprocessor, OUTPUT_CSVS["train"], num_samples=3,
                                  save_path=f"{FIGURES_DIR}/benign_vs_malignant.png")

    # Figure 3: Histogram comparison
    visualize_histogram_comparison(preprocessor, OUTPUT_CSVS["train"], num_samples=2,
                                  save_path=f"{FIGURES_DIR}/histogram_comparison.png")

    # Figure 4: Sample grids
    visualize_sample_grid(preprocessor, OUTPUT_CSVS["train"], label="benign", num_samples=9,
                         save_path=f"{FIGURES_DIR}/sample_grid_benign.png")
    visualize_sample_grid(preprocessor, OUTPUT_CSVS["train"], label="malignant", num_samples=9,
                         save_path=f"{FIGURES_DIR}/sample_grid_malignant.png")

    # Figure 5: Statistics summary
    visualize_statistics_summary(preprocessor, save_path=f"{FIGURES_DIR}/statistics_summary.png")

    print(f"\n✅ All visualizations saved to: {FIGURES_DIR}/")
    print("\n📁 Output files:")
    print(f"   - Preprocessed images: {BASE}/Preprocessing/[train/val/test]/images/")
    print(f"   - Metadata CSVs: {BASE}/Preprocessing/*_split_processed.csv")
    print(f"   - Statistics: {STATS_PATH}")
    print(f"   - Figures: {FIGURES_DIR}/")

#ultrasound densenet

import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import cv2
warnings.filterwarnings('ignore')

# Check PyTorch version for weights_only compatibility
TORCH_MAJOR, TORCH_MINOR = map(int, torch.__version__.split('.')[:2])
USE_WEIGHTS_ONLY = (TORCH_MAJOR > 2) or (TORCH_MAJOR == 2 and TORCH_MINOR >= 6)

# =============================================================================
# MOUNT GOOGLE DRIVE
# =============================================================================
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# =============================================================================
# CONFIGURATION - STANDARD DENSENET121 MODEL
# =============================================================================
class Config:
    BASE_PATH = "/content/drive/MyDrive/Splits/Preprocessing/USPreprocessing"
    TRAIN_CSV = f"{BASE_PATH}/train_split_processed.csv"
    VAL_CSV = f"{BASE_PATH}/val_split_processed.csv"
    TEST_CSV = f"{BASE_PATH}/test_split_processed.csv"
    GLOBAL_STATS = f"{BASE_PATH}/global_stats.pkl"
    MODEL_SAVE_PATH = f"{BASE_PATH}/models/densenet121_model.pth"
    CHECKPOINT_DIR = f"{BASE_PATH}/checkpoints"
    RESULTS_DIR = f"{BASE_PATH}/results"
    TRAIN_CURVES_DIR = f"{BASE_PATH}/training_curves"
    RESUME_CHECKPOINT = f"{BASE_PATH}/checkpoints/latest_checkpoint.pth"

    # Image directories
    TRAIN_IMG_DIR = f"{BASE_PATH}/train/images"
    VAL_IMG_DIR = f"{BASE_PATH}/val/images"
    TEST_IMG_DIR = f"{BASE_PATH}/test/images"

    # Training parameters
    BATCH_SIZE = 16  # Reduced for CPU
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_CLASSES = 2
    IMG_SIZE = 224
    PATIENCE = 7
    DROP_LAST = True
    SAVE_CHECKPOINT_EVERY = 2

    # Dynamic learning rate parameters
    LR_SCHEDULER_TYPE = 'ReduceLROnPlateau'  # Options: 'ReduceLROnPlateau', 'CosineAnnealing', 'CyclicLR'
    LR_FACTOR = 0.5  # Factor to reduce LR by
    LR_PATIENCE = 3  # Epochs to wait before reducing LR
    MIN_LR = 1e-7  # Minimum learning rate
    COSINE_T_MAX = 10  # For CosineAnnealing scheduler

    # Unfreezing strategy (optional - set to False for standard model)
    USE_GRADUAL_UNFREEZING = False  # Set to True if you want gradual unfreezing

    # Resume training flag
    RESUME_TRAINING = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = Config()

# Create output directories
os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)
os.makedirs(config.TRAIN_CURVES_DIR, exist_ok=True)
os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)

print(f"Using device: {config.device}")
print(f"PyTorch version: {torch.__version__}")
print(f"Using weights_only={USE_WEIGHTS_ONLY} for checkpoint loading")

# =============================================================================
# LOAD GLOBAL STATS FROM PREPROCESSING
# =============================================================================
def load_preprocessing_stats():
    if os.path.exists(config.GLOBAL_STATS):
        with open(config.GLOBAL_STATS, 'rb') as f:
            stats = pickle.load(f)
        mean = stats['mean']
        std = stats['std']
        print(f"Loaded preprocessing stats - Mean: {mean}, Std: {std}")
        return mean, std
    else:
        return np.array([123.0, 123.0, 123.0]), np.array([70.0, 70.0, 70.0])

PREPROCESS_MEAN, PREPROCESS_STD = load_preprocessing_stats()

# =============================================================================
# ULTRASOUND-SPECIFIC AUGMENTATIONS
# =============================================================================
class AddSpeckleNoise:
    def __init__(self, mean=0, std=0.1, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(tensor) * self.std + self.mean
            return tensor + tensor * noise
        return tensor

class ElasticDeformation:
    def __init__(self, alpha=30, sigma=5, p=0.3):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            img = tensor.permute(1, 2, 0).cpu().numpy()
            h, w = img.shape[:2]

            dx = np.random.randn(h, w) * self.sigma
            dy = np.random.randn(h, w) * self.sigma

            dx = cv2.GaussianBlur(dx, (0, 0), self.sigma) * self.alpha
            dy = cv2.GaussianBlur(dy, (0, 0), self.sigma) * self.alpha

            x, y = np.meshgrid(np.arange(w), np.arange(h))
            indices = (y + dy).reshape(-1).astype(np.float32), (x + dx).reshape(-1).astype(np.float32)

            deformed = np.zeros_like(img)
            for c in range(img.shape[2]):
                deformed[:, :, c] = cv2.remap(img[:, :, c],
                                             indices[1].reshape(w, h),
                                             indices[0].reshape(w, h),
                                             cv2.INTER_LINEAR)

            tensor = torch.from_numpy(deformed).permute(2, 0, 1).float()
        return tensor

class AdjustBrightnessContrast:
    def __init__(self, brightness_range=(0.8, 1.2), contrast_range=(0.8, 1.2), p=0.5):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            brightness = torch.empty(1).uniform_(*self.brightness_range).item()
            contrast = torch.empty(1).uniform_(*self.contrast_range).item()
            tensor = tensor * contrast + brightness
            tensor = torch.clamp(tensor, 0, 255)
        return tensor

class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            return torch.flip(tensor, dims=[2])
        return tensor

class RandomVerticalFlip:
    def __init__(self, p=0.3):
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            return torch.flip(tensor, dims=[1])
        return tensor

class RandomRotation:
    def __init__(self, degrees=15, p=0.3):
        self.degrees = degrees
        self.p = p
    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            k = torch.randint(0, 4, (1,)).item()
            return torch.rot90(tensor, k, dims=[1, 2])
        return tensor

# =============================================================================
# STANDARD DENSENET121 MODEL WITH PRETRAINED WEIGHTS
# =============================================================================
class StandardDenseNet121(nn.Module):
    """
    Standard DenseNet-121 model with ImageNet pretrained weights
    Customizable head for binary classification
    """
    def __init__(self, num_classes=2, freeze_backbone=False, dropout_rate=0.5):
        super(StandardDenseNet121, self).__init__()

        # Load pretrained DenseNet-121
        self.backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

        # Optional: Freeze backbone layers
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Get the number of features from the classifier
        num_features = self.backbone.classifier.in_features

        # Replace classifier with custom head for binary classification
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.8),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.6),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

# =============================================================================
# ULTRASOUND DATASET
# =============================================================================
class UltrasoundDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None, is_train=False):
        self.df = dataframe.copy()
        self.img_dir = img_dir
        self.transform = transform
        self.is_train = is_train

        label_map = {'benign': 0, 'malignant': 1}
        self.df['label_encoded'] = self.df['label'].map(label_map)
        self.df = self.df.dropna(subset=['label_encoded'])
        self.df['label_encoded'] = self.df['label_encoded'].astype(int)

        if 'patient_id' in self.df.columns:
            self.df['patient_id_encoded'] = pd.factorize(self.df['patient_id'])[0]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = os.path.basename(row['processed_path'])
        img_path = os.path.join(self.img_dir, img_name)

        img_array = np.load(img_path).astype(np.float32)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)

        if self.transform:
            img_tensor = self.transform(img_tensor)

        return img_tensor, row['label_encoded'], row['label'], row['processed_path']

# =============================================================================
# SAFE CHECKPOINT LOADING
# =============================================================================
def safe_load_checkpoint(checkpoint_path, map_location='cpu'):
    if not os.path.exists(checkpoint_path):
        return None

    try:
        if USE_WEIGHTS_ONLY:
            checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        else:
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
        print(f"✅ Checkpoint loaded from {checkpoint_path}")
        return checkpoint
    except Exception as e:
        print(f"⚠️ Error loading checkpoint: {e}")
        return None

# =============================================================================
# GET PREDICTIONS AS DATAFRAME WITH DETAILED ANALYSIS
# =============================================================================
def get_predictions_dataframe(model, test_loader, config):
    """
    Get predictions and return detailed dataframe with test data rows and predictions
    """
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []
    all_label_names = []
    all_paths = []

    with torch.no_grad():
        for batch_idx, (inputs, label_encoded, label_name, img_path) in enumerate(tqdm(test_loader, desc="Generating predictions")):
            inputs = inputs.to(config.device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            # Extend lists with batch data
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(label_encoded.cpu().numpy())
            all_label_names.extend(label_name)
            all_paths.extend(img_path)

            # Debug print to verify data collection
            if batch_idx == 0:
                print(f"  Batch 0: {len(img_path)} samples collected")

    # Verify we have all samples
    print(f"  Total samples collected: {len(all_paths)}")
    print(f"  Expected samples: {len(test_loader.dataset)}")

    # Create results dataframe
    results_df = pd.DataFrame({
        'image_path': all_paths,
        'true_label': all_label_names,
        'true_label_encoded': all_labels,
        'predicted_label_encoded': all_preds,
        'probability_malignant': all_probs
    })

    # Map labels to names
    label_names = {0: 'Benign', 1: 'Malignant'}
    results_df['predicted_label'] = results_df['predicted_label_encoded'].map(label_names)

    # Determine correctness
    results_df['correct'] = (results_df['true_label_encoded'] == results_df['predicted_label_encoded'])

    # Add confidence (0-1 scale where 1 is high confidence)
    # Confidence formula: 1 - |0.5 - prob| * 2
    results_df['confidence'] = 1 - np.abs(0.5 - results_df['probability_malignant']) * 2

    # Add error type
    results_df['error_type'] = 'correct'
    wrong_mask = ~results_df['correct']
    results_df.loc[wrong_mask & (results_df['predicted_label_encoded'] == 1) & (results_df['true_label_encoded'] == 0), 'error_type'] = 'false_positive'
    results_df.loc[wrong_mask & (results_df['predicted_label_encoded'] == 0) & (results_df['true_label_encoded'] == 1), 'error_type'] = 'false_negative'

    # Extract image filename
    results_df['image_filename'] = results_df['image_path'].apply(lambda x: os.path.basename(x))

    # Reorder columns for better readability
    column_order = ['image_filename', 'image_path', 'true_label', 'predicted_label',
                   'true_label_encoded', 'predicted_label_encoded', 'probability_malignant',
                   'confidence', 'correct', 'error_type']
    results_df = results_df[column_order]

    # Save full results
    results_df.to_csv(os.path.join(config.RESULTS_DIR, 'test_predictions_full.csv'), index=False)
    print(f"✅ Full predictions saved to: {os.path.join(config.RESULTS_DIR, 'test_predictions_full.csv')}")
    print(f"   Dataframe shape: {results_df.shape}")
    print(f"   Columns: {list(results_df.columns)}")

    # Display sample of predictions
    print("\n📊 Sample of predictions (first 5 rows):")
    print(results_df[['image_filename', 'true_label', 'predicted_label', 'probability_malignant', 'confidence']].head())

    return results_df

def show_prediction_summary(predictions_df):
    """
    Print comprehensive summary of predictions including all wrong predictions,
    false positives, and false negatives
    """
    print("\n" + "="*80)
    print(" " * 25 + "PREDICTION SUMMARY")
    print("="*80)

    total = len(predictions_df)
    correct = predictions_df['correct'].sum()
    wrong = total - correct

    print(f"\n📊 TOTAL TEST SAMPLES: {total}")
    print(f"✅ Correct predictions: {correct} ({correct/total*100:.2f}%)")
    print(f"❌ Wrong predictions: {wrong} ({wrong/total*100:.2f}%)")

    print("\n" + "="*80)
    print(" " * 25 + "PERFORMANCE BY CLASS")
    print("="*80)

    # Count samples per class
    benign_count = len(predictions_df[predictions_df['true_label'] == 'Benign'])
    malignant_count = len(predictions_df[predictions_df['true_label'] == 'Malignant'])

    print(f"\n📌 Dataset Distribution:")
    print(f"   Benign samples: {benign_count}")
    print(f"   Malignant samples: {malignant_count}")

    for class_name in ['Benign', 'Malignant']:
        class_df = predictions_df[predictions_df['true_label'] == class_name]
        if len(class_df) > 0:
            class_correct = class_df['correct'].sum()
            class_wrong = len(class_df) - class_correct
            print(f"\n📌 {class_name.upper()}:")
            print(f"   Total samples: {len(class_df)}")
            print(f"   Correct: {class_correct} ({class_correct/len(class_df)*100:.2f}%)")
            print(f"   Wrong: {class_wrong} ({class_wrong/len(class_df)*100:.2f}%)")

            # Show confidence for this class
            avg_conf = class_df['confidence'].mean()
            print(f"   Avg confidence: {avg_conf:.2%}")

    # Show all wrong predictions
    print("\n" + "="*80)
    print(" " * 20 + "ALL WRONG PREDICTIONS")
    print("="*80)

    wrong_predictions = predictions_df[~predictions_df['correct']]
    if len(wrong_predictions) > 0:
        print(f"\nTotal wrong predictions: {len(wrong_predictions)}")
        print("\nDetailed list of all wrong predictions:")
        print("-" * 100)

        # Create a formatted display
        display_cols = ['image_filename', 'true_label', 'predicted_label',
                       'probability_malignant', 'confidence', 'error_type']

        # Convert probability to percentage
        wrong_display = wrong_predictions[display_cols].copy()
        wrong_display['probability_malignant'] = wrong_display['probability_malignant'].apply(lambda x: f"{x:.2%}")
        wrong_display['confidence'] = wrong_display['confidence'].apply(lambda x: f"{x:.2%}")

        # Reset index for better display
        wrong_display = wrong_display.reset_index(drop=True)
        print(wrong_display.to_string(index=True))

        # Save wrong predictions to CSV with all columns
        wrong_predictions.to_csv(os.path.join(config.RESULTS_DIR, 'wrong_predictions.csv'), index=False)
        print(f"\n✅ Wrong predictions saved to: {os.path.join(config.RESULTS_DIR, 'wrong_predictions.csv')}")
    else:
        print("\n🎉 No wrong predictions! Perfect prediction on test set!")

    # Show false positives (Benign predicted as Malignant)
    print("\n" + "="*80)
    print(" " * 20 + "FALSE POSITIVES (Type I Error)")
    print("="*80)
    print("Benign tumors incorrectly classified as Malignant")
    print("-" * 80)

    false_positives = predictions_df[predictions_df['error_type'] == 'false_positive']
    if len(false_positives) > 0:
        print(f"\nTotal false positives: {len(false_positives)}")
        # Check if benign_count > 0 before calculating percentage
        if benign_count > 0:
            print(f"Percentage of benign cases: {len(false_positives)/benign_count*100:.2f}%")
        else:
            print(f"Percentage of benign cases: N/A (no benign cases in test set)")

        display_cols = ['image_filename', 'true_label', 'predicted_label',
                       'probability_malignant', 'confidence']
        fp_display = false_positives[display_cols].copy()
        fp_display['probability_malignant'] = fp_display['probability_malignant'].apply(lambda x: f"{x:.2%}")
        fp_display['confidence'] = fp_display['confidence'].apply(lambda x: f"{x:.2%}")
        fp_display = fp_display.reset_index(drop=True)

        print("\nDetailed false positive predictions:")
        print(fp_display.to_string(index=True))

        # Save false positives to CSV with all columns
        false_positives.to_csv(os.path.join(config.RESULTS_DIR, 'false_positives.csv'), index=False)
        print(f"\n✅ False positives saved to: {os.path.join(config.RESULTS_DIR, 'false_positives.csv')}")
    else:
        print("\n🎉 No false positives! Perfect specificity on test set!")

    # Show false negatives (Malignant predicted as Benign)
    print("\n" + "="*80)
    print(" " * 20 + "FALSE NEGATIVES (Type II Error)")
    print("="*80)
    print("Malignant tumors incorrectly classified as Benign")
    print("-" * 80)

    false_negatives = predictions_df[predictions_df['error_type'] == 'false_negative']
    if len(false_negatives) > 0:
        print(f"\nTotal false negatives: {len(false_negatives)}")
        # Check if malignant_count > 0 before calculating percentage
        if malignant_count > 0:
            print(f"Percentage of malignant cases: {len(false_negatives)/malignant_count*100:.2f}%")
        else:
            print(f"Percentage of malignant cases: N/A (no malignant cases in test set)")

        display_cols = ['image_filename', 'true_label', 'predicted_label',
                       'probability_malignant', 'confidence']
        fn_display = false_negatives[display_cols].copy()
        fn_display['probability_malignant'] = fn_display['probability_malignant'].apply(lambda x: f"{x:.2%}")
        fn_display['confidence'] = fn_display['confidence'].apply(lambda x: f"{x:.2%}")
        fn_display = fn_display.reset_index(drop=True)

        print("\nDetailed false negative predictions:")
        print(fn_display.to_string(index=True))

        # Save false negatives to CSV with all columns
        false_negatives.to_csv(os.path.join(config.RESULTS_DIR, 'false_negatives.csv'), index=False)
        print(f"\n✅ False negatives saved to: {os.path.join(config.RESULTS_DIR, 'false_negatives.csv')}")
    else:
        print("\n🎉 No false negatives! Perfect sensitivity on test set!")

    # Print additional statistics
    print("\n" + "="*80)
    print(" " * 25 + "ADDITIONAL STATISTICS")
    print("="*80)

    # Average confidence for correct vs wrong predictions
    correct_preds = predictions_df[predictions_df['correct'] == True]
    wrong_preds = predictions_df[predictions_df['correct'] == False]

    if len(correct_preds) > 0:
        avg_conf_correct = correct_preds['confidence'].mean()
        print(f"\n📈 Average confidence - Correct predictions: {avg_conf_correct:.2%}")

    if len(wrong_preds) > 0:
        avg_conf_wrong = wrong_preds['confidence'].mean()
        print(f"📉 Average confidence - Wrong predictions: {avg_conf_wrong:.2%}")

    # Confidence distribution for wrong predictions
    if len(wrong_predictions) > 0:
        print(f"\n🎯 Confidence distribution for wrong predictions:")
        low_conf = len(wrong_predictions[wrong_predictions['confidence'] < 0.7])
        med_conf = len(wrong_predictions[(wrong_predictions['confidence'] >= 0.7) & (wrong_predictions['confidence'] < 0.9)])
        high_conf = len(wrong_predictions[wrong_predictions['confidence'] >= 0.9])

        print(f"   Low confidence (<70%): {low_conf} ({low_conf/len(wrong_predictions)*100:.1f}%)")
        print(f"   Medium confidence (70-90%): {med_conf} ({med_conf/len(wrong_predictions)*100:.1f}%)")
        print(f"   High confidence (>90%): {high_conf} ({high_conf/len(wrong_predictions)*100:.1f}%)")

    # Probability distribution
    malignant_preds = predictions_df[predictions_df['predicted_label_encoded'] == 1]['probability_malignant']
    if len(malignant_preds) > 0:
        print(f"\n📊 Probability distribution for malignant predictions:")
        print(f"   Mean probability: {malignant_preds.mean():.2%}")
        print(f"   Std deviation: {malignant_preds.std():.2%}")
        print(f"   Min probability: {malignant_preds.min():.2%}")
        print(f"   Max probability: {malignant_preds.max():.2%}")

    # Create a summary CSV
    summary_stats = {
        'metric': ['Total Samples', 'Benign Samples', 'Malignant Samples',
                   'Correct Predictions', 'Wrong Predictions',
                   'Accuracy', 'False Positives', 'False Negatives'],
        'value': [
            total, benign_count, malignant_count,
            correct, wrong,
            f"{correct/total*100:.2f}%",
            len(false_positives), len(false_negatives)
        ]
    }

    if len(correct_preds) > 0:
        summary_stats['metric'].append('Avg Confidence (Correct)')
        summary_stats['value'].append(f"{avg_conf_correct:.2%}")

    if len(wrong_preds) > 0:
        summary_stats['metric'].append('Avg Confidence (Wrong)')
        summary_stats['value'].append(f"{avg_conf_wrong:.2%}")

    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv(os.path.join(config.RESULTS_DIR, 'prediction_summary_stats.csv'), index=False)
    print(f"\n✅ Summary statistics saved to: {os.path.join(config.RESULTS_DIR, 'prediction_summary_stats.csv')}")

    # Print summary of findings
    print("\n" + "="*80)
    print(" " * 25 + "SUMMARY OF FINDINGS")
    print("="*80)

    print(f"\n🔍 Key Observations:")
    print(f"   • Model correctly classified {correct}/{total} ({correct/total*100:.1f}%) of test cases")
    print(f"   • False Positives (Benign → Malignant): {len(false_positives)} cases")
    print(f"   • False Negatives (Malignant → Benign): {len(false_negatives)} cases")

    if len(false_positives) > 0:
        avg_fp_confidence = false_positives['confidence'].mean()
        print(f"   • Average confidence for false positives: {avg_fp_confidence:.2%}")

    if len(false_negatives) > 0:
        avg_fn_confidence = false_negatives['confidence'].mean()
        print(f"   • Average confidence for false negatives: {avg_fn_confidence:.2%}")

    # Return the dataframes for potential further analysis
    return {
        'all_predictions': predictions_df,
        'wrong_predictions': wrong_predictions,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }

# =============================================================================
# IMPROVED VISUALIZATION FUNCTIONS
# =============================================================================
def plot_training_curves(history, save_dir):
    """
    Plot training curves with Train (Red) and Validation (Blue) on same graphs
    Includes: Accuracy, Loss, F1 Score, AUC, Learning Rate
    """
    epochs = history['epoch']

    # Create figure with 2x3 subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training and Validation Curves', fontsize=16, fontweight='bold', y=1.02)

    # 1. Accuracy (Train vs Val)
    axes[0, 0].plot(epochs, history['train_acc'], 'r-', linewidth=2, label='Train Accuracy', marker='o', markersize=4)
    axes[0, 0].plot(epochs, history['val_acc'], 'b-', linewidth=2, label='Val Accuracy', marker='s', markersize=4)
    axes[0, 0].set_title('Accuracy', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('Accuracy', fontsize=11)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].set_ylim([0, 1])

    # 2. Loss (Train vs Val)
    axes[0, 1].plot(epochs, history['train_loss'], 'r-', linewidth=2, label='Train Loss', marker='o', markersize=4)
    axes[0, 1].plot(epochs, history['val_loss'], 'b-', linewidth=2, label='Val Loss', marker='s', markersize=4)
    axes[0, 1].set_title('Loss', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('Loss', fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc='upper right')

    # 3. F1 Score (Validation only - binary classification)
    axes[0, 2].plot(epochs, history['val_f1'], 'b-', linewidth=2, label='Validation F1', marker='s', markersize=4)
    axes[0, 2].set_title('F1 Score', fontsize=13, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch', fontsize=11)
    axes[0, 2].set_ylabel('F1 Score', fontsize=11)
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend(loc='lower right')
    axes[0, 2].set_ylim([0, 1])

    # 4. AUC (Validation only)
    axes[1, 0].plot(epochs, history['val_auc'], 'b-', linewidth=2, label='Validation AUC', marker='s', markersize=4)
    axes[1, 0].set_title('ROC-AUC Score', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('AUC', fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc='lower right')
    axes[1, 0].set_ylim([0, 1])

    # 5. Learning Rate
    axes[1, 1].plot(epochs, history['lr'], 'purple', linewidth=2, marker='d', markersize=4)
    axes[1, 1].set_title('Learning Rate Schedule', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('Learning Rate', fontsize=11)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_yscale('log')

    # 6. Combined Metrics (Final epoch summary)
    final_metrics = {
        'Accuracy': history['val_acc'][-1],
        'F1 Score': history['val_f1'][-1],
        'AUC': history['val_auc'][-1]
    }
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    bars = axes[1, 2].bar(final_metrics.keys(), final_metrics.values(), color=colors, edgecolor='black', linewidth=1.5)
    axes[1, 2].set_title('Final Validation Metrics', fontsize=13, fontweight='bold')
    axes[1, 2].set_ylabel('Score', fontsize=11)
    axes[1, 2].set_ylim([0, 1])
    axes[1, 2].grid(True, alpha=0.3, axis='y')

    for bar, (key, value) in zip(bars, final_metrics.items()):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{value:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_validation_curves.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Training curves saved to {save_dir}/training_validation_curves.png")

def plot_test_results(results, save_dir):
    """
    Plot test set results including:
    - Confusion Matrix
    - Evaluation Metrics Bar Graph (Accuracy, F1, Sensitivity, Specificity, Precision)
    """
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Test Set Evaluation Results', fontsize=16, fontweight='bold', y=1.02)

    # 1. Confusion Matrix
    cm = results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'],
                annot_kws={'size': 14}, ax=ax1)
    ax1.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax1.set_title('Confusion Matrix', fontsize=13, fontweight='bold')

    # Add text with counts
    tn, fp, fn, tp = cm.ravel()
    ax1.text(0.5, -0.15, f'True Negatives: {tn} | False Positives: {fp}\nFalse Negatives: {fn} | True Positives: {tp}',
             transform=ax1.transAxes, ha='center', fontsize=10, style='italic')

    # 2. Evaluation Metrics Bar Graph
    metrics = ['Accuracy', 'F1 Score', 'Sensitivity', 'Specificity', 'Precision']
    values = [results['accuracy'], results['f1'],
              results['sensitivity'], results['specificity'], results['precision']]

    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
    bars = ax2.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_title('Evaluation Metrics', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax2.set_ylim([0, 1.1])
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_xticklabels(metrics, rotation=15, ha='right')

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'test_results.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Test results saved to {save_dir}/test_results.png")

    # Create additional detailed metrics figure
    fig2, ax = plt.subplots(figsize=(10, 6))

    # Additional metrics including NPV
    all_metrics = ['Accuracy', 'F1 Score', 'Sensitivity', 'Specificity', 'Precision', 'NPV']
    all_values = [results['accuracy'], results['f1'],
                  results['sensitivity'], results['specificity'],
                  results['precision'], results['npv']]

    colors_all = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
    bars_all = ax.bar(all_metrics, all_values, color=colors_all, edgecolor='black', linewidth=1.5)
    ax.set_title('Comprehensive Test Set Metrics', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticklabels(all_metrics, rotation=15, ha='right')

    for bar, val in zip(bars_all, all_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comprehensive_test_metrics.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Comprehensive metrics saved to {save_dir}/comprehensive_test_metrics.png")

# =============================================================================
# CREATE DYNAMIC LEARNING RATE SCHEDULER
# =============================================================================
def create_scheduler(optimizer, config):
    """
    Create dynamic learning rate scheduler based on configuration
    """
    if config.LR_SCHEDULER_TYPE == 'ReduceLROnPlateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',  # Monitor validation accuracy
            factor=config.LR_FACTOR,
            patience=config.LR_PATIENCE,
            min_lr=config.MIN_LR
            # verbose parameter removed (deprecated in newer PyTorch versions)
        )
        print(f"📉 Using ReduceLROnPlateau scheduler (factor={config.LR_FACTOR}, patience={config.LR_PATIENCE})")
    elif config.LR_SCHEDULER_TYPE == 'CosineAnnealing':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.COSINE_T_MAX,
            eta_min=config.MIN_LR
        )
        print(f"📉 Using CosineAnnealing scheduler (T_max={config.COSINE_T_MAX}, min_lr={config.MIN_LR})")
    elif config.LR_SCHEDULER_TYPE == 'CyclicLR':
        scheduler = optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=config.MIN_LR,
            max_lr=config.LEARNING_RATE,
            step_size_up=5,
            mode='triangular2'
            # verbose parameter removed
        )
        print(f"📉 Using CyclicLR scheduler (base_lr={config.MIN_LR}, max_lr={config.LEARNING_RATE})")
    else:
        scheduler = None
        print(f"⚠️ Unknown scheduler type: {config.LR_SCHEDULER_TYPE}. No scheduler used.")

    return scheduler

# =============================================================================
# TRAINING FUNCTION WITH DYNAMIC LR
# =============================================================================
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, config, start_epoch=0, history=None):
    best_val_acc = 0.0
    best_val_f1 = 0.0
    patience_counter = 0

    if history is None:
        history = {
            'epoch': [],
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': [],
            'lr': []
        }

    val_acc_history = []

    if len(history['val_acc']) > 0:
        best_val_acc = max(history['val_acc'])
        best_idx = history['val_acc'].index(best_val_acc)
        best_val_f1 = history['val_f1'][best_idx]
        print(f"Resuming from epoch {start_epoch}")
        print(f"Previous best validation accuracy: {best_val_acc:.4f} (F1: {best_val_f1:.4f})")

    print(f"\n{'='*60}")
    print(f"Training DenseNet121 Model")
    print(f"LR Scheduler: {config.LR_SCHEDULER_TYPE}")
    print(f"{'='*60}")
    print(f"Starting from epoch: {start_epoch + 1}")
    print(f"Early stopping patience: {config.PATIENCE}")

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")

        for inputs, labels, _, _ in progress_bar:
            inputs, labels = inputs.to(config.device), labels.to(config.device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels).item()
            train_total += labels.size(0)

            progress_bar.set_postfix({
                'loss': f"{train_loss/(progress_bar.n+1):.4f}",
                'acc': f"{100*train_correct/train_total:.2f}%"
            })

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_val_preds, all_val_labels, all_val_probs = [], [], []

        with torch.no_grad():
            for inputs, labels, _, _ in val_loader:
                inputs, labels = inputs.to(config.device), labels.to(config.device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                probs = torch.softmax(outputs, dim=1)

                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels).item()
                val_total += labels.size(0)

                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())
                all_val_probs.extend(probs[:, 1].cpu().numpy())

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        val_f1 = f1_score(all_val_labels, all_val_preds, average='binary')
        val_auc = roc_auc_score(all_val_labels, all_val_probs) if len(set(all_val_labels)) > 1 else 0.5

        val_acc_history.append(val_acc)

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss/len(train_loader))
        history['val_loss'].append(val_loss/len(val_loader))
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}:")
        print(f"  Train - Loss: {train_loss/len(train_loader):.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   - Loss: {val_loss/len(val_loader):.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")

        # Update learning rate based on scheduler type
        if scheduler is not None:
            if config.LR_SCHEDULER_TYPE == 'ReduceLROnPlateau':
                scheduler.step(val_acc)
            else:
                scheduler.step()

            # Log new learning rate
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != history['lr'][-1]:
                print(f"  📉 Learning rate updated to: {new_lr:.2e}")

        # Save checkpoint
        latest_checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'history': history,
            'lr_scheduler_type': config.LR_SCHEDULER_TYPE
        }
        torch.save(latest_checkpoint, config.RESUME_CHECKPOINT)

        if (epoch + 1) % config.SAVE_CHECKPOINT_EVERY == 0:
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save(latest_checkpoint, checkpoint_path)
            print(f"  ✓ Checkpoint saved")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc,
                'history': history
            }, config.MODEL_SAVE_PATH)
            print(f"  ✓ New best model saved! (Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  ✗ No improvement. Patience: {patience_counter}/{config.PATIENCE}")
            if patience_counter >= config.PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(config.TRAIN_CURVES_DIR, 'training_history.csv'), index=False)
    return history

# =============================================================================
# TEST EVALUATION FUNCTIONS
# =============================================================================
def evaluate_model(model, test_loader, criterion, config):
    model.eval()
    test_loss, test_correct, test_total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels, _, _ in tqdm(test_loader, desc="Testing"):
            inputs, labels = inputs.to(config.device), labels.to(config.device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            test_loss += loss.item()
            test_correct += torch.sum(preds == labels).item()
            test_total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    accuracy = test_correct / test_total
    f1 = f1_score(all_labels, all_preds, average='binary')
    roc_auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    return {
        'accuracy': accuracy,
        'f1': f1,
        'roc_auc': roc_auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'npv': npv,
        'confusion_matrix': cm,
        'labels': all_labels,
        'probabilities': all_probs,
        'predictions': all_preds,
        'test_loss': test_loss / len(test_loader)
    }

# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    print("="*60)
    print("DENSENET121 MODEL WITH PRETRAINED IMAGENET WEIGHTS")
    print("Dynamic Learning Rate: " + config.LR_SCHEDULER_TYPE)
    print("="*60)
    print(f"Device: {config.device}")

    # Load data
    print("\n📂 Loading data...")
    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")

    # Class weights
    print("\n⚖️ Computing class weights...")
    class_weights = compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
    class_weights = torch.FloatTensor(class_weights).to(config.device)
    print(f"  Benign: {class_weights[0]:.3f}, Malignant: {class_weights[1]:.3f}")

    # Augmentations
    train_transform = transforms.Compose([
        RandomHorizontalFlip(p=0.5),
        RandomVerticalFlip(p=0.3),
        RandomRotation(degrees=15, p=0.3),
        AddSpeckleNoise(mean=0, std=0.1, p=0.4),
        ElasticDeformation(alpha=30, sigma=5, p=0.3),
        AdjustBrightnessContrast(brightness_range=(0.8, 1.2), contrast_range=(0.8, 1.2), p=0.4),
    ])
    val_transform = transforms.Compose([])

    # Datasets
    print("\n📊 Creating datasets...")
    train_dataset = UltrasoundDataset(train_df, config.TRAIN_IMG_DIR, transform=train_transform, is_train=True)
    val_dataset = UltrasoundDataset(val_df, config.VAL_IMG_DIR, transform=val_transform, is_train=False)
    test_dataset = UltrasoundDataset(test_df, config.TEST_IMG_DIR, transform=val_transform, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=config.DROP_LAST)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, drop_last=False)

    # Create model
    print("\n🧠 Creating model...")
    model = StandardDenseNet121(num_classes=config.NUM_CLASSES, freeze_backbone=False, dropout_rate=0.5).to(config.device)
    print("  Using StandardDenseNet121 with pretrained ImageNet weights")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total: {total_params:,}, Trainable: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=config.LEARNING_RATE,
                          weight_decay=config.WEIGHT_DECAY)
    scheduler = create_scheduler(optimizer, config)

    # Resume training
    start_epoch = 0
    history = None

    if config.RESUME_TRAINING and os.path.exists(config.RESUME_CHECKPOINT):
        print(f"\n🔄 Resuming from checkpoint...")
        checkpoint = safe_load_checkpoint(config.RESUME_CHECKPOINT, map_location=config.device)
        if checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if checkpoint.get('scheduler_state_dict') and scheduler:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
            history = checkpoint['history']
            print(f"✅ Resumed from epoch {start_epoch}")

    # Train
    print("\n🚀 Starting training...")
    history = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, config, start_epoch, history)

    # Plot training curves
    print("\n📈 Plotting training curves...")
    plot_training_curves(history, config.TRAIN_CURVES_DIR)

    # Load best model and evaluate
    print("\n🔄 Loading best model for evaluation...")
    checkpoint = safe_load_checkpoint(config.MODEL_SAVE_PATH, map_location=config.device)
    if checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Best model from epoch {checkpoint['epoch']} with val_acc={checkpoint['val_acc']:.4f}")

    # Evaluate on test set
    print("\n📊 Evaluating on test set...")
    results = evaluate_model(model, test_loader, criterion, config)

    # Plot test results
    print("\n🎨 Plotting test results...")
    plot_test_results(results, config.RESULTS_DIR)

    # Get detailed predictions dataframe
    print("\n📝 Generating detailed predictions dataframe...")
    predictions_df = get_predictions_dataframe(model, test_loader, config)

    # Show comprehensive prediction summary with all wrong predictions, FPs, and FNs
    print("\n📊 Generating comprehensive prediction summary...")
    summary_data = show_prediction_summary(predictions_df)

    # Print final results
    print("\n" + "="*60)
    print("FINAL TEST RESULTS")
    print("="*60)
    print(f"Test Loss:      {results['test_loss']:.4f}")
    print(f"Accuracy:       {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"F1 Score:       {results['f1']:.4f}")
    print(f"ROC-AUC:        {results['roc_auc']:.4f}")
    print(f"Sensitivity:    {results['sensitivity']:.4f}")
    print(f"Specificity:    {results['specificity']:.4f}")
    print(f"Precision:      {results['precision']:.4f}")
    print(f"NPV:            {results['npv']:.4f}")
    print("="*60)
    print("\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"               Benign  Malignant")
    print(f"True Benign     {results['confusion_matrix'][0,0]:4d}     {results['confusion_matrix'][0,1]:4d}")
    print(f"True Malignant  {results['confusion_matrix'][1,0]:4d}     {results['confusion_matrix'][1,1]:4d}")

    # Save results
    results_df = pd.DataFrame([{
        'test_loss': results['test_loss'],
        'accuracy': results['accuracy'],
        'f1_score': results['f1'],
        'roc_auc': results['roc_auc'],
        'sensitivity': results['sensitivity'],
        'specificity': results['specificity'],
        'precision': results['precision'],
        'npv': results['npv'],
        'tn': results['confusion_matrix'][0,0],
        'fp': results['confusion_matrix'][0,1],
        'fn': results['confusion_matrix'][1,0],
        'tp': results['confusion_matrix'][1,1]
    }])
    results_df.to_csv(os.path.join(config.RESULTS_DIR, 'test_results.csv'), index=False)
    print(f"\n✅ All results saved to {config.RESULTS_DIR}")

# =============================================================================
# QUICK TEST
# =============================================================================
def quick_test():
    print("="*60)
    print("QUICK TEST")
    print("="*60)

    train_df = pd.read_csv(config.TRAIN_CSV).head(32)
    val_df = pd.read_csv(config.VAL_CSV).head(16)

    train_transform = transforms.Compose([
        RandomHorizontalFlip(p=0.5),
        RandomVerticalFlip(p=0.3),
        RandomRotation(degrees=15, p=0.3),
    ])

    train_dataset = UltrasoundDataset(train_df, config.TRAIN_IMG_DIR, transform=train_transform)
    val_dataset = UltrasoundDataset(val_df, config.VAL_IMG_DIR)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)

    # Test standard model
    model = StandardDenseNet121(num_classes=config.NUM_CLASSES).to(config.device)

    sample_batch, sample_labels, _, _ = next(iter(train_loader))
    sample_batch = sample_batch.to(config.device)

    with torch.no_grad():
        output = model(sample_batch)

    print(f"✓ Forward pass successful: {sample_batch.shape} -> {output.shape}")
    print(f"✓ Model loaded with ImageNet pretrained weights")
    print("\n✅ Quick test passed!")
    return True

if __name__ == "__main__":
    quick_test()
    main()



# ====================================================================================================
# 3. HISTOPATHOLOGY - preprocessing, DANN domain analysis, DenseNet-121 + DANN training
# ====================================================================================================

#Histopathology

import cv2
import numpy as np
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import gc
import time
from pathlib import Path

# =============================================================================
# HISTOPATHOLOGY PREPROCESSOR CLASS (MINIMALIST FOR DENSENET/DANN)
# =============================================================================
class HistopathologyPreprocessor:
    """
    Minimalist preprocessor for histopathology images.
    Designed for DenseNet backbone in DANN architecture.
    - Direct resize to 224x224 (no padding)
    - Simple and fast
    """
    def __init__(self, stats_file: str = None):
        """
        Args:
            stats_file: Path to saved statistics pickle file
        """
        self.stats = {'mean': None, 'std': None}
        self.target_shape = (224, 224)  # DenseNet standard input

        if stats_file and os.path.exists(stats_file):
            self.load_statistics(stats_file)

    def compute_global_statistics(self, image_paths, batch_size=1000):
        """Compute global RGB statistics for histopathology images"""
        print(f"Computing global histopathology statistics...")

        count = 0
        mean = np.zeros(3, dtype=np.float64)
        M2 = np.zeros(3, dtype=np.float64)

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_pixels = []

            for path in batch_paths:
                try:
                    img = cv2.imread(path)
                    if img is not None:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        # DIRECT RESIZE - no padding
                        resized = cv2.resize(img_rgb, self.target_shape)
                        normalized = resized.astype(np.float32) / 255.0
                        batch_pixels.append(normalized.reshape(-1, 3))
                except Exception:
                    continue

            if batch_pixels:
                batch_pixels = np.vstack(batch_pixels)
                batch_count = len(batch_pixels)
                batch_mean = np.mean(batch_pixels, axis=0)
                batch_M2 = np.sum((batch_pixels - batch_mean) ** 2, axis=0)

                delta = batch_mean - mean
                mean += delta * batch_count / (count + batch_count)
                M2 += batch_M2 + delta**2 * count * batch_count / (count + batch_count)
                count += batch_count

                del batch_pixels, batch_mean, batch_M2
                gc.collect()

            print(f"  Processed {min(i+batch_size, len(image_paths))}/{len(image_paths)}")

        if count == 0:
            # Default ImageNet-like statistics for histopathology
            self.stats['mean'] = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            self.stats['std'] = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            print("  ⚠️ No images processed, using default ImageNet statistics")
        else:
            self.stats['mean'] = mean.astype(np.float32)
            self.stats['std'] = (np.sqrt(M2 / count)).astype(np.float32)

        print(f"  Global mean (0-1 scale): {self.stats['mean']}")
        print(f"  Global std (0-1 scale): {self.stats['std']}")
        return self.stats['mean'], self.stats['std']

    def preprocess(self, image_path, use_global_stats=True):
        """
        Minimal preprocessing pipeline for histopathology:
        1. Load and convert to RGB
        2. DIRECT resize to 224x224 (no padding)
        3. Normalize to [0,1]
        4. Z-score with global stats (for DenseNet)
        """
        try:
            # 1. Load image
            img = cv2.imread(image_path)
            if img is None:
                return np.zeros((*self.target_shape, 3), dtype=np.float32)

            # 2. Convert to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 3. DIRECT resize to target shape (no padding)
            resized = cv2.resize(img_rgb, self.target_shape)

            # 4. Normalize to [0,1] and apply z-score
            final_img = resized.astype(np.float32) / 255.0

            if use_global_stats and self.stats['mean'] is not None:
                final_img = (final_img - self.stats['mean']) / (self.stats['std'] + 1e-8)

            return final_img

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return np.zeros((*self.target_shape, 3), dtype=np.float32)

    def save_statistics(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.stats, f)

    def load_statistics(self, filepath):
        with open(filepath, 'rb') as f:
            self.stats = pickle.load(f)


# =============================================================================
# PATHS (Update these for your histopathology dataset)
# =============================================================================
BASE = "/content/drive/MyDrive/Splits/Preprocessing"
INPUT_CSVS = {
    "train": f"{BASE}/train_split.csv",
    "val": f"{BASE}/val_split.csv",
    "test": f"{BASE}/test_split.csv"
}
OUTPUT_DIRS = {
    "train": f"{BASE}/HistoPreprocessing/train/images",
    "val": f"{BASE}/HistoPreprocessing/val/images",
    "test": f"{BASE}/HistoPreprocessing/test/images"
}
OUTPUT_CSVS = {
    "train": f"{BASE}/HistoPreprocessing/train_split_processed.csv",
    "val": f"{BASE}/HistoPreprocessing/val_split_processed.csv",
    "test": f"{BASE}/HistoPreprocessing/test_split_processed.csv"
}
STATS_PATH = f"{BASE}/HistoPreprocessing/global_stats.pkl"
FIGURES_DIR = f"{BASE}/HistoPreprocessing/figures"


# =============================================================================
# MINIMAL PIPELINE FUNCTIONS
# =============================================================================
def setup_directories():
    """Create necessary directories"""
    for d in OUTPUT_DIRS.values():
        os.makedirs(d, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

def load_split(csv_path):
    """Load split CSV and filter for histopathology"""
    df = pd.read_csv(csv_path)
    if "modality" in df.columns:
        df = df[df["modality"] == "histopathology"].copy()
    return df

def process_split(df, split, preprocessor):
    """
    Process all images in a split and save as .npy files
    """
    paths = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{split}"):
        img = preprocessor.preprocess(row["path"])

        # Create filename with label for easy filtering
        label = row.get("label", "unknown")
        filename = f"{split}_{idx:06d}_{label}.npy"
        filepath = os.path.join(OUTPUT_DIRS[split], filename)

        # Save as numpy array (fastest for DANN loading)
        np.save(filepath, img.astype(np.float32))
        paths.append(filepath)

    df["processed_path"] = paths
    df.to_csv(OUTPUT_CSVS[split], index=False)
    return df


# =============================================================================
# VISUALIZATIONS
# =============================================================================
def visualize_pipeline_steps(preprocessor, image_path, label="unknown", save_path=None):
    """
    Show each step of the pipeline for one image
    Now shows direct resize without black padding
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load image: {image_path}")
        return

    # Original RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    # Direct resize (no padding)
    resized = cv2.resize(img_rgb, preprocessor.target_shape)

    # Final normalized
    processed = preprocessor.preprocess(image_path)
    if preprocessor.stats['mean'] is not None:
        mean = preprocessor.stats['mean']
        std = preprocessor.stats['std']
        display_final = (processed * std + mean) * 255
    else:
        display_final = processed * 255
    display_final = np.clip(display_final, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_rgb)
    axes[0].set_title(f"1. Original\n({w}x{h})", fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(resized)
    axes[1].set_title(f"2. Direct Resize\n(224x224)", fontsize=12)
    axes[1].axis('off')

    axes[2].imshow(display_final)
    axes[2].set_title(f"3. Normalized\n(Ready for DenseNet)", fontsize=12)
    axes[2].axis('off')

    plt.suptitle(f"Histopathology Preprocessing - {label}\n(Direct Resize - No Padding)",
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

def visualize_samples(preprocessor, csv_path, num_samples=4, save_path=None):
    """
    Show original vs preprocessed samples
    """
    df = load_split(csv_path)
    samples = df.head(num_samples)

    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 3*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx, (_, row) in enumerate(samples.iterrows()):
        # Original
        img = cv2.imread(row["path"])
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Show original with aspect ratio preserved for display
            h, w = img_rgb.shape[:2]
            display_h = 150
            display_w = int(w * display_h / h)
            display_orig = cv2.resize(img_rgb, (display_w, display_h))
            axes[idx, 0].imshow(display_orig)

        # Preprocessed
        processed = preprocessor.preprocess(row["path"])
        if preprocessor.stats['mean'] is not None:
            mean = preprocessor.stats['mean']
            std = preprocessor.stats['std']
            display_img = (processed * std + mean) * 255
        else:
            display_img = processed * 255
        display_img = np.clip(display_img, 0, 255).astype(np.uint8)
        axes[idx, 1].imshow(display_img)

        # Labels
        label = row.get("label", "unknown")
        axes[idx, 0].set_ylabel(f"{label}\nOriginal", fontsize=10)
        axes[idx, 1].set_ylabel("Processed\n(224x224)", fontsize=10)

        for ax in axes[idx, :]:
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_title("Original Images\n(various sizes)", fontsize=12, fontweight='bold')
    axes[0, 1].set_title("Preprocessed\n(224x224, normalized)", fontsize=12, fontweight='bold')

    plt.suptitle("Histopathology Preprocessing - Direct Resize", fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

def visualize_statistics(preprocessor, save_path=None):
    """Statistics visualization"""
    if preprocessor.stats['mean'] is None:
        print("No statistics to visualize")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    mean = preprocessor.stats['mean'] * 255
    std = preprocessor.stats['std'] * 255
    channels = ['R', 'G', 'B']
    colors = ['red', 'green', 'blue']

    bars1 = ax1.bar(channels, mean, color=colors, alpha=0.7)
    ax1.set_title("Channel Means", fontsize=12)
    ax1.set_ylabel("Pixel Value")
    ax1.grid(True, alpha=0.3)

    for bar, val in zip(bars1, mean):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    bars2 = ax2.bar(channels, std, color=colors, alpha=0.7)
    ax2.set_title("Channel Std Dev", fontsize=12)
    ax2.set_ylabel("Std Deviation")
    ax2.grid(True, alpha=0.3)

    for bar, val in zip(bars2, std):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle("Dataset Statistics (0-255 scale)", fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def run_pipeline():
    """
    Run complete histopathology preprocessing pipeline
    Direct resize to 224x224 - no padding
    """
    print("="*60)
    print("HISTOPATHOLOGY PREPROCESSING PIPELINE")
    print("="*60)
    print("✓ Direct resize to 224x224 (no padding)")
    print("✓ Target shape: 224x224 (DenseNet compatible)")
    print(f"✓ Output: {BASE}/HistoPreprocessing/")
    print("="*60)

    start_time = time.time()

    # Setup
    setup_directories()

    # Initialize preprocessor
    preprocessor = HistopathologyPreprocessor()

    # Compute or load statistics
    if os.path.exists(STATS_PATH):
        preprocessor.load_statistics(STATS_PATH)
        print("\n📊 Loaded existing statistics")
    else:
        print("\n📊 Computing global statistics...")
        train_df = load_split(INPUT_CSVS["train"])
        preprocessor.compute_global_statistics(train_df["path"].tolist())
        preprocessor.save_statistics(STATS_PATH)
        print("✓ Statistics computed and saved")

    # Generate visualizations
    print("\n🖼️ Generating visualizations...")
    train_df = load_split(INPUT_CSVS["train"])

    # Pipeline steps visualization
    if len(train_df) > 0:
        sample_path = train_df.iloc[0]["path"]
        sample_label = train_df.iloc[0].get("label", "unknown")
        visualize_pipeline_steps(preprocessor, sample_path, sample_label,
                               save_path=f"{FIGURES_DIR}/pipeline_steps.png")

    # Sample grid
    visualize_samples(preprocessor, INPUT_CSVS["train"],
                     save_path=f"{FIGURES_DIR}/verification_samples.png")

    # Statistics
    visualize_statistics(preprocessor,
                        save_path=f"{FIGURES_DIR}/statistics.png")

    # Process all splits
    print("\n🚀 Processing splits...")
    processed = {}
    for split in ["train", "val", "test"]:
        print(f"\n📁 {split.upper()}")
        df = load_split(INPUT_CSVS[split])
        processed[split] = process_split(df, split, preprocessor)
        print(f"  ✓ {len(df)} images processed")

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETE")
    print("="*60)
    print(f"⏱️  Time: {elapsed/60:.1f} minutes")
    print(f"📂 Output directory: {BASE}/HistoPreprocessing/")
    print(f"   - Images: train/val/test/images/*.npy")
    print(f"   - CSVs: *_split_processed.csv")
    print(f"   - Statistics: global_stats.pkl")
    print(f"   - Figures: figures/")

    print("\n📊 Dataset summary:")
    for split, df in processed.items():
        if "label" in df.columns:
            benign = len(df[df["label"]=="benign"]) if "benign" in df["label"].values else 0
            malignant = len(df[df["label"]=="malignant"]) if "malignant" in df["label"].values else 0
            print(f"  {split:5}: {len(df):4} total (benign: {benign:3}, malignant: {malignant:3})")
        else:
            print(f"  {split:5}: {len(df):4} total")

    return processed, preprocessor


if __name__ == "__main__":
    # Pure minimalist pipeline - direct resize to 224x224
    # No padding, no stain normalization
    processed_dfs, preprocessor = run_pipeline()

    print("\n💡 Next steps for DANN training:")
    print("   1. Use the .npy files in your DANN data loader")
    print("   2. Example loader code:")
    print("      data = np.load(path)  # shape: (224, 224, 3)")
    print("      tensor = torch.from_numpy(data).permute(2,0,1)  # to (C,H,W)")

"""Domain Accuracy dann"""

import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import re
import warnings
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# =============================================================================
# CONFIGURATION
# =============================================================================
class Config:
    BASE_PATH = "/content/drive/MyDrive/Splits/Preprocessing/HistoPreprocessing"
    TRAIN_CSV = f"{BASE_PATH}/train_split_processed.csv"
    VAL_CSV = f"{BASE_PATH}/val_split_processed.csv"
    TEST_CSV = f"{BASE_PATH}/test_split_processed.csv"

    BEST_MODEL_PATH = f"{BASE_PATH}/models_sec/dann_magnification_best.pth"
    FIGURES_DIR = f"{BASE_PATH}/modelfigures_sec/dann_magnification"
    RESULTS_DIR = f"{BASE_PATH}/results_sec"

    TRAIN_IMG_DIR = f"{BASE_PATH}/train/images"
    VAL_IMG_DIR = f"{BASE_PATH}/val/images"
    TEST_IMG_DIR = f"{BASE_PATH}/test/images"

    # Magnification domains
    LOW_MAGNIFICATIONS = ['40X', '100X']
    HIGH_MAGNIFICATIONS = ['200X', '400X']

    # DANN settings
    DOMAIN_HIDDEN_DIM = 256
    DOMAIN_DROPOUT = 0.3
    DOMAIN_NOISE_STD = 0.05
    DOMAIN_LOSS_WEIGHT = 0.1

    # Training
    BATCH_SIZE = 4
    NUM_EPOCHS = 20
    FEATURE_LR = 1e-4
    LABEL_LR = 1e-4
    DOMAIN_LR = 1e-5
    WEIGHT_DECAY = 1e-4
    GRADIENT_CLIP = 1.0
    PATIENCE = 10

    INITIAL_ALPHA = 0.001
    FINAL_ALPHA = 0.5
    ALPHA_RAMP_EPOCHS = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = Config()

# Create directories
os.makedirs(config.FIGURES_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)

print("="*60)
print("MAGNIFICATION-BASED DOMAIN ADAPTATION DANN")
print("="*60)
print(f"Domain 0 (Low Mag): {config.LOW_MAGNIFICATIONS}")
print(f"Domain 1 (High Mag): {config.HIGH_MAGNIFICATIONS}")
print("="*60)

# =============================================================================
# FIXED: EXTRACT MAGNIFICATION FROM PATH COLUMN
# =============================================================================
def extract_magnification_from_path(path):
    """
    Extract magnification from file path.
    Works with: /100X/, /200X/, /40X/, /400X/
    """
    if not isinstance(path, str):
        path = str(path)

    # Pattern: /XXX/ where XXX is digits followed by X
    pattern = r'/(\d+X)/'
    match = re.search(pattern, path)
    if match:
        return match.group(1)

    # If not found, try pattern with -XXX-
    pattern2 = r'-(\d+X)-'
    match2 = re.search(pattern2, path)
    if match2:
        return match2.group(1)

    # Try pattern with _XXX_
    pattern3 = r'_(\d+X)_'
    match3 = re.search(pattern3, path)
    if match3:
        return match3.group(1)

    return None

def get_domain_label_from_path(path):
    """Assign domain based on magnification from path"""
    mag = extract_magnification_from_path(path)

    if mag is None:
        # Fallback: check path string
        path_str = str(path)
        if '40X' in path_str or '100X' in path_str:
            return 0
        elif '200X' in path_str or '400X' in path_str:
            return 1
        else:
            return 0  # Default

    if mag in config.LOW_MAGNIFICATIONS:
        return 0
    elif mag in config.HIGH_MAGNIFICATIONS:
        return 1
    else:
        return 0

# =============================================================================
# DATASET CLASS - USING PATH COLUMN FOR DOMAIN
# =============================================================================
class DANDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

        # Map labels
        label_map = {'benign': 0, 'malignant': 1}
        self.df['label'] = self.df['label'].map(label_map)
        self.df = self.df.dropna()
        self.df['label'] = self.df['label'].astype(int)

        # ============================================================
        # IMPORTANT: Extract domain from 'path' column (not processed_path)
        # ============================================================
        self.df['domain'] = self.df['path'].apply(get_domain_label_from_path)

        # Remove invalid samples (if any)
        self.df = self.df[self.df['domain'].notna()]

        # Print distribution
        print(f"\n📊 Dataset: {len(self.df)} samples")
        if len(self.df) > 0:
            domain_0 = (self.df['domain'] == 0).sum()
            domain_1 = (self.df['domain'] == 1).sum()
            print(f"  Domain 0 ({config.LOW_MAGNIFICATIONS}): {domain_0} ({domain_0/len(self.df)*100:.1f}%)")
            print(f"  Domain 1 ({config.HIGH_MAGNIFICATIONS}): {domain_1} ({domain_1/len(self.df)*100:.1f}%)")

            # Show sample paths with their domain
            print(f"\n  Sample paths and their domains:")
            for i in range(min(3, len(self.df))):
                path = self.df['path'].iloc[i]
                domain = self.df['domain'].iloc[i]
                mag = extract_magnification_from_path(path)
                print(f"    Path: {path}")
                print(f"      → Magnification: {mag}, Domain: {domain}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = os.path.basename(row['processed_path'])
        img_path = os.path.join(self.img_dir, img_name)

        img = np.load(img_path).astype(np.float32)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)

        if self.transform:
            img_tensor = self.transform(img_tensor)

        return img_tensor, row['label'], int(row['domain'])

# =============================================================================
# AUGMENTATION
# =============================================================================
class EnhancedAugmentation:
    def __init__(self, color_strength=0.3):
        self.color_jitter = transforms.ColorJitter(
            brightness=color_strength,
            contrast=color_strength,
            saturation=color_strength,
            hue=min(0.1, color_strength)
        )

    def __call__(self, tensor):
        if torch.rand(1) < 0.5:
            tensor = torch.flip(tensor, dims=[2])
        if torch.rand(1) < 0.3:
            tensor = torch.flip(tensor, dims=[1])
        if torch.rand(1) < 0.3:
            k = torch.randint(0, 4, (1,)).item()
            tensor = torch.rot90(tensor, k, dims=[1, 2])
        tensor = self.color_jitter(tensor)
        return tensor

# =============================================================================
# GRADIENT REVERSAL LAYER
# =============================================================================
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

def grad_reverse(x, alpha):
    return GradientReversalFunction.apply(x, alpha)

# =============================================================================
# DOMAIN CLASSIFIER
# =============================================================================
class DomainClassifier(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=256, output_dim=2, noise_std=0.05):
        super().__init__()
        self.noise_std = noise_std
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        return self.classifier(x)

# =============================================================================
# DANN MODEL
# =============================================================================
class DANN_Magnification(nn.Module):
    def __init__(self, num_classes=2, num_domains=2):
        super().__init__()
        densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = densenet.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze batchnorm
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

        self.label_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

        self.domain_classifier = DomainClassifier(
            input_dim=1024,
            hidden_dim=config.DOMAIN_HIDDEN_DIM,
            output_dim=num_domains,
            noise_std=config.DOMAIN_NOISE_STD
        )

    def forward(self, x, alpha=0.0):
        f = self.features(x)
        f = self.gap(f)
        f = f.view(f.size(0), -1)

        y = self.label_classifier(f)
        f_rev = grad_reverse(f, alpha)
        d = self.domain_classifier(f_rev)

        return y, d

# =============================================================================
# ALPHA SCHEDULE
# =============================================================================
def get_alpha(epoch, ramp_epochs=10, initial_alpha=0.001, final_alpha=0.5):
    if epoch < ramp_epochs:
        p = epoch / ramp_epochs
        return initial_alpha + (final_alpha - initial_alpha) * (1 - np.exp(-5 * p))
    return final_alpha

# =============================================================================
# EVALUATION FUNCTION
# =============================================================================
def evaluate_model(model, data_loader, config, dataset_name="Test"):
    model.eval()

    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    domain_correct = {0: 0, 1: 0}
    domain_total = {0: 0, 1: 0}

    with torch.no_grad():
        for inputs, labels, domains in tqdm(data_loader, desc=f"Evaluating {dataset_name}"):
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)
            domains = domains.to(config.device)

            label_out, domain_out = model(inputs, alpha=0.0)
            probs = torch.softmax(label_out, dim=1)
            _, preds = torch.max(label_out, 1)
            _, domain_preds = torch.max(domain_out, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

            for i, domain in enumerate(domains.cpu().numpy()):
                domain_total[domain] += 1
                if domain_preds[i].item() == domain:
                    domain_correct[domain] += 1

    accuracy = correct / total if total > 0 else 0
    f1 = f1_score(all_labels, all_preds, average='binary') if len(all_labels) > 0 else 0
    auc = roc_auc_score(all_labels, all_probs) if len(all_labels) > 0 else 0
    cm = confusion_matrix(all_labels, all_preds) if len(all_labels) > 0 else np.zeros((2, 2))

    overall_domain_acc = sum(domain_correct.values()) / sum(domain_total.values()) if sum(domain_total.values()) > 0 else 0
    domain_acc = {d: domain_correct[d] / domain_total[d] if domain_total[d] > 0 else 0 for d in [0, 1]}

    return {
        'accuracy': accuracy,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'domain_acc': domain_acc,
        'overall_domain_acc': overall_domain_acc
    }

# =============================================================================
# VISUALIZATION: DOMAIN CONFUSION MATRIX
# =============================================================================
def plot_domain_confusion_matrix(model, data_loader, config):
    model.eval()
    all_true = []
    all_pred = []

    with torch.no_grad():
        for inputs, _, domains in data_loader:
            inputs = inputs.to(config.device)
            _, domain_out = model(inputs, alpha=0.0)
            _, domain_preds = torch.max(domain_out, 1)
            all_true.extend(domains.cpu().numpy())
            all_pred.extend(domain_preds.cpu().numpy())

    cm = confusion_matrix(all_true, all_pred)
    acc = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdBu_r',
                xticklabels=[f'Low Mag\n{config.LOW_MAGNIFICATIONS}',
                            f'High Mag\n{config.HIGH_MAGNIFICATIONS}'],
                yticklabels=[f'Low Mag\n{config.LOW_MAGNIFICATIONS}',
                            f'High Mag\n{config.HIGH_MAGNIFICATIONS}'])
    plt.title(f'Domain Confusion Matrix\n(Domain Accuracy: {acc:.1%} | Chance: 50%)',
              fontsize=14, fontweight='bold')
    plt.ylabel('True Domain', fontsize=12)
    plt.xlabel('Predicted Domain', fontsize=12)

    status = "✅" if acc < 0.65 else "⚠️" if acc < 0.75 else "❌"
    plt.text(0.5, -0.15, f'Domain Accuracy: {acc:.1%} {status} - {"Successful" if acc < 0.65 else "Needs Improvement"}',
             transform=plt.gca().transAxes, ha='center', fontsize=12,
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_DIR}/domain_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

    return cm, acc

# =============================================================================
# VISUALIZATION: MAGNIFICATION DISTRIBUTION
# =============================================================================
def plot_magnification_distribution(df, title):
    """Plot distribution of magnifications from path column"""
    mags = df['path'].apply(extract_magnification_from_path).dropna()
    counts = mags.value_counts()

    if len(counts) == 0:
        print(f"⚠️ No magnification data for {title}")
        return

    plt.figure(figsize=(10, 6))
    bars = plt.bar(counts.index, counts.values, color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'][:len(counts)])
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Magnification', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)

    for bar, v in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(v), ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_DIR}/{title.replace(' ', '_').lower()}.png", dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# TRAINING FUNCTION
# =============================================================================
def train_dann(model, train_loader, val_loader, config):
    optimizer = optim.Adam([
        {'params': model.features.parameters(), 'lr': config.FEATURE_LR},
        {'params': model.label_classifier.parameters(), 'lr': config.LABEL_LR},
        {'params': model.domain_classifier.parameters(), 'lr': config.DOMAIN_LR}
    ], weight_decay=config.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    criterion_label = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()

    history = {'train_acc': [], 'val_acc': [], 'domain_acc': [], 'loss': [], 'val_f1': [], 'val_auc': []}
    best_val_acc = 0
    patience_counter = 0

    for epoch in range(config.NUM_EPOCHS):
        alpha = get_alpha(epoch, config.ALPHA_RAMP_EPOCHS, config.INITIAL_ALPHA, config.FINAL_ALPHA)

        # Training
        model.train()
        train_correct = 0
        train_total = 0
        domain_correct = 0
        domain_total = 0
        total_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS} [α={alpha:.3f}]")
        for inputs, labels, domains in pbar:
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)
            domains = domains.to(config.device)

            label_out, domain_out = model(inputs, alpha)

            loss = criterion_label(label_out, labels) + config.DOMAIN_LOSS_WEIGHT * criterion_domain(domain_out, domains)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            optimizer.step()

            _, preds = torch.max(label_out, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            _, domain_preds = torch.max(domain_out, 1)
            domain_correct += (domain_preds == domains).sum().item()
            domain_total += domains.size(0)

            total_loss += loss.item()
            pbar.set_postfix({'acc': f'{100*train_correct/train_total:.1f}%',
                            'dom': f'{100*domain_correct/domain_total:.1f}%'})

        # Validation
        val_results = evaluate_model(model, val_loader, config, "Validation")

        train_acc = train_correct / train_total
        train_domain_acc = domain_correct / domain_total

        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_results['accuracy'])
        history['domain_acc'].append(val_results['overall_domain_acc'])
        history['loss'].append(total_loss / len(train_loader))
        history['val_f1'].append(val_results['f1'])
        history['val_auc'].append(val_results['auc'])

        print(f"\nEpoch {epoch+1}:")
        print(f"  Train Acc: {train_acc:.4f}, Val Acc: {val_results['accuracy']:.4f}")
        print(f"  Domain Acc: {val_results['overall_domain_acc']:.4f} (Low: {val_results['domain_acc'][0]:.4f}, High: {val_results['domain_acc'][1]:.4f})")
        print(f"  F1: {val_results['f1']:.4f}, AUC: {val_results['auc']:.4f}")

        scheduler.step()

        if val_results['accuracy'] > best_val_acc:
            best_val_acc = val_results['accuracy']
            torch.save(model.state_dict(), config.BEST_MODEL_PATH)
            patience_counter = 0
            print(f"  ✓ Best model saved!")
        else:
            patience_counter += 1

        if patience_counter >= config.PATIENCE:
            print(f"⚠️ Early stopping at epoch {epoch+1}")
            break

    return history

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)

    # Load data
    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Check columns
    print(f"\n📋 CSV Columns: {train_df.columns.tolist()}")

    # Check if 'path' column exists
    if 'path' not in train_df.columns:
        print("\n⚠️ WARNING: 'path' column not found!")
        print("Available columns:", train_df.columns.tolist())
        print("\nTrying to use 'processed_path' as fallback...")
        path_column = 'processed_path'
    else:
        path_column = 'path'
        print(f"\n✅ Using '{path_column}' column for magnification extraction")

    # Show sample data
    print(f"\n📋 Sample data (first 3 rows) from '{path_column}' column:")
    print(train_df[['label', path_column]].head(3))

    # Test magnification extraction on sample paths
    print(f"\n🔍 Testing magnification extraction from '{path_column}' column:")
    for i in range(min(3, len(train_df))):
        path = train_df[path_column].iloc[i]
        mag = extract_magnification_from_path(path)
        domain = get_domain_label_from_path(path)
        print(f"  Path: {path}")
        print(f"    → Magnification: {mag}, Domain: {domain}")

    # Plot magnification distributions
    print("\n📊 Plotting magnification distributions...")
    plot_magnification_distribution(train_df, "Training Set Magnification Distribution")
    plot_magnification_distribution(val_df, "Validation Set Magnification Distribution")
    plot_magnification_distribution(test_df, "Test Set Magnification Distribution")

    # Create datasets - using the correct path column
    print("\n📊 Creating datasets...")
    transform = EnhancedAugmentation(color_strength=0.3)

    train_dataset = DANDataset(train_df, config.TRAIN_IMG_DIR, transform)
    val_dataset = DANDataset(val_df, config.VAL_IMG_DIR)
    test_dataset = DANDataset(test_df, config.TEST_IMG_DIR)

    # Create balanced sampler for training
    domain_labels = [train_dataset.df['domain'].iloc[i] for i in range(len(train_dataset))]
    class_counts = np.bincount(domain_labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[d] for d in domain_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n✅ Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    # Create model
    print("\n🔧 Creating model...")
    model = DANN_Magnification(num_classes=2, num_domains=2).to(config.device)

    # Train
    print("\n🚀 Starting training...")
    history = train_dann(model, train_loader, val_loader, config)

    # Load best model
    if os.path.exists(config.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(config.BEST_MODEL_PATH))
        print(f"\n✅ Loaded best model from {config.BEST_MODEL_PATH}")
    else:
        print(f"\n⚠️ No best model found, using current model")

    # Final evaluation
    print("\n📊 FINAL EVALUATION")
    print("="*60)

    val_results = evaluate_model(model, val_loader, config, "Validation")
    test_results = evaluate_model(model, test_loader, config, "Test")

    print("\n📊 VALIDATION SET RESULTS:")
    print(f"  Accuracy:  {val_results['accuracy']:.4f} ({val_results['accuracy']*100:.2f}%)")
    print(f"  F1 Score:  {val_results['f1']:.4f}")
    print(f"  ROC-AUC:   {val_results['auc']:.4f}")
    print(f"  Domain Acc: {val_results['overall_domain_acc']:.4f} ({val_results['overall_domain_acc']*100:.2f}%)")
    print(f"    - Low Mag ({config.LOW_MAGNIFICATIONS}): {val_results['domain_acc'][0]:.4f}")
    print(f"    - High Mag ({config.HIGH_MAGNIFICATIONS}): {val_results['domain_acc'][1]:.4f}")

    print("\n📊 TEST SET RESULTS:")
    print(f"  Accuracy:  {test_results['accuracy']:.4f} ({test_results['accuracy']*100:.2f}%)")
    print(f"  F1 Score:  {test_results['f1']:.4f}")
    print(f"  ROC-AUC:   {test_results['auc']:.4f}")
    print(f"  Domain Acc: {test_results['overall_domain_acc']:.4f} ({test_results['overall_domain_acc']*100:.2f}%)")
    print(f"    - Low Mag ({config.LOW_MAGNIFICATIONS}): {test_results['domain_acc'][0]:.4f}")
    print(f"    - High Mag ({config.HIGH_MAGNIFICATIONS}): {test_results['domain_acc'][1]:.4f}")

    # Domain adaptation status
    if test_results['overall_domain_acc'] < 0.65:
        print("\n✅ EXCELLENT: Magnification-based domain adaptation successful!")
        print(f"   Domain accuracy ({test_results['overall_domain_acc']:.1%}) is near chance level (50%)")
    elif test_results['overall_domain_acc'] < 0.75:
        print("\n⚠️ MODERATE: Domain adaptation partially working")
    else:
        print("\n❌ POOR: Domain adaptation needs improvement")

    # Domain confusion matrix
    print("\n📊 Generating domain confusion matrix...")
    plot_domain_confusion_matrix(model, test_loader, config)

    # Save results
    results = {
        'val_accuracy': val_results['accuracy'],
        'val_f1': val_results['f1'],
        'val_auc': val_results['auc'],
        'val_domain_acc': val_results['overall_domain_acc'],
        'test_accuracy': test_results['accuracy'],
        'test_f1': test_results['f1'],
        'test_auc': test_results['auc'],
        'test_domain_acc': test_results['overall_domain_acc'],
        'domain_0_acc': test_results['domain_acc'][0],
        'domain_1_acc': test_results['domain_acc'][1]
    }

    pd.DataFrame([results]).to_csv(f"{config.RESULTS_DIR}/magnification_results.csv", index=False)
    print(f"\n✅ Results saved to {config.RESULTS_DIR}/magnification_results.csv")
    print(f"✅ Figures saved to {config.FIGURES_DIR}")

if __name__ == "__main__":
    main()



import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import glob
import warnings
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# =============================================================================
# CONFIGURATION - STABILITY OPTIMIZED
# =============================================================================
class Config:
    BASE_PATH = "/content/drive/MyDrive/Splits/Preprocessing/HistoPreprocessing"
    TRAIN_CSV = f"{BASE_PATH}/train_split_processed.csv"
    VAL_CSV = f"{BASE_PATH}/val_split_processed.csv"
    TEST_CSV = f"{BASE_PATH}/test_split_processed.csv"
    GLOBAL_STATS = f"{BASE_PATH}/global_stats.pkl"

    MODEL_SAVE_PATH = f"{BASE_PATH}/models_sec/dann_final_fixed.pth"
    BEST_MODEL_PATH = f"{BASE_PATH}/models_sec/dann_final_fixed_best.pth"
    CHECKPOINT_PATH = f"{BASE_PATH}/models_sec/dann_final_fixed_checkpoint.pth"

    # THIS IS WHERE YOUR EXISTING CHECKPOINTS ARE
    CHECKPOINT_DIR = f"{BASE_PATH}/models_sec/checkpointsDANN"  # Your existing checkpoints

    FIGURES_DIR = f"{BASE_PATH}/modelfigures_sec/dann_final_fixed"
    RESULTS_DIR = f"{BASE_PATH}/results_sec"
    HISTORY_PATH = f"{BASE_PATH}/models_sec/training_history_fixed.pkl"

    TRAIN_IMG_DIR = f"{BASE_PATH}/train/images"
    VAL_IMG_DIR = f"{BASE_PATH}/val/images"
    TEST_IMG_DIR = f"{BASE_PATH}/test/images"

    # FIX 1: Separate learning rates
    FEATURE_LR = 1e-4
    LABEL_LR = 1e-4
    DOMAIN_LR = 1e-6  # Very low for domain head

    # FIX 2: Domain classifier with noise and high dropout
    DOMAIN_HIDDEN_DIM = 8  # Small, matches checkpoints
    DOMAIN_DROPOUT = 0.8    # Very high
    DOMAIN_NOISE_STD = 0.1  # Add Gaussian noise

    # FIX 3: Domain loss weight - keep small for stability
    DOMAIN_LOSS_WEIGHT = 0.01  # Reduce to 0.005 if still unstable

    # FIX 4: Alpha schedule - conservative ramp for stability
    INITIAL_ALPHA = 0.0001     # Start extremely small
    FINAL_ALPHA = 0.3          # Lower cap to prevent overwhelming label classifier
    ALPHA_RAMP_EPOCHS = 15     # Ramp over full training duration (matches NUM_EPOCHS)

    # Training - Reduced epochs for faster iteration with stability
    BATCH_SIZE = 4
    ACCUMULATION_STEPS = 4
    NUM_EPOCHS = 15            # Reduced from 20 for faster, more stable training
    NUM_WORKERS = 0
    WEIGHT_DECAY = 1e-4
    NUM_CLASSES = 2
    GRADIENT_CLIP = 0.5        # Tighter clipping for stability
    PATIENCE = 7               # Early stopping after 7 epochs without improvement
    SAVE_CHECKPOINT_EVERY_N_EPOCHS = 1
    RESUME_TRAINING = True     # Set to True to resume from last checkpoint
    KEEP_N_CHECKPOINTS = 0     # Set to 0 to keep ALL checkpoints

    # Augmentation with color jitter
    COLOR_JITTER_STRENGTH = 0.3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Track learning rates
    current_lr = FEATURE_LR

config = Config()

# Create directories
os.makedirs(config.FIGURES_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)
os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)

print("="*60)
print("STABILITY-OPTIMIZED DANN WITH COMPREHENSIVE MONITORING")
print("="*60)
print(f"Training Settings:")
print(f"  NUM_EPOCHS: {config.NUM_EPOCHS}")
print(f"  PATIENCE: {config.PATIENCE} (Early stopping)")
print(f"  GRADIENT_CLIP: {config.GRADIENT_CLIP}")
print(f"\nDomain Adaptation Settings:")
print(f"  DOMAIN_LOSS_WEIGHT: {config.DOMAIN_LOSS_WEIGHT}")
print(f"  Domain LR: {config.DOMAIN_LR}")
print(f"  Domain hidden dim: {config.DOMAIN_HIDDEN_DIM}")
print(f"  Domain dropout: {config.DOMAIN_DROPOUT}")
print(f"  Domain noise: {config.DOMAIN_NOISE_STD}")
print(f"\nAlpha Schedule:")
print(f"  INITIAL_ALPHA: {config.INITIAL_ALPHA}")
print(f"  FINAL_ALPHA: {config.FINAL_ALPHA} (capped lower for stability)")
print(f"  ALPHA_RAMP_EPOCHS: {config.ALPHA_RAMP_EPOCHS} (over full training)")
print(f"\nCheckpoint Settings:")
print(f"  Resume training: {config.RESUME_TRAINING}")
print(f"  Checkpoint dir: {config.CHECKPOINT_DIR}")
print(f"  Keep all checkpoints: YES")
print("="*60)

# =============================================================================
# CHECKPOINT MANAGER
# =============================================================================
class CheckpointManager:
    """Manages saving and loading of training checkpoints"""

    def __init__(self, config):
        self.config = config
        self.checkpoint_path = config.CHECKPOINT_PATH
        self.best_model_path = config.BEST_MODEL_PATH
        self.history_path = config.HISTORY_PATH
        self.checkpoint_dir = config.CHECKPOINT_DIR

    def get_latest_checkpoint(self):
        """Get the latest checkpoint file - returns (filepath, epoch) or (None, None)"""
        checkpoint_files = glob.glob(f"{self.checkpoint_dir}/checkpoint_epoch_*.pth")

        if not checkpoint_files:
            print(f"  No checkpoint files found in {self.checkpoint_dir}")
            return None, None

        print(f"  Found {len(checkpoint_files)} checkpoint(s):")
        for cf in checkpoint_files:
            print(f"    - {os.path.basename(cf)}")

        def get_epoch_num(filename):
            try:
                basename = os.path.basename(filename)
                epoch_str = basename.split('_')[-1].split('.')[0]
                return int(epoch_str)
            except:
                return 0

        checkpoint_files.sort(key=get_epoch_num)
        latest_file = checkpoint_files[-1]
        latest_epoch = get_epoch_num(latest_file)

        print(f"  Latest checkpoint: {os.path.basename(latest_file)} (epoch {latest_epoch})")
        return latest_file, latest_epoch

    def save_checkpoint(self, epoch, model, optimizer, scheduler, history,
                        best_val_acc, best_val_f1, patience_counter,
                        current_alpha, is_best=False, save_separately=True):
        """Save complete training state"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_val_acc': best_val_acc,
            'best_val_f1': best_val_f1,
            'patience_counter': patience_counter,
            'history': history,
            'current_alpha': current_alpha,
            'config': {
                'domain_loss_weight': self.config.DOMAIN_LOSS_WEIGHT,
                'feature_lr': self.config.FEATURE_LR,
                'domain_lr': self.config.DOMAIN_LR,
                'num_epochs': self.config.NUM_EPOCHS
            }
        }

        # Save main checkpoint
        torch.save(checkpoint, self.checkpoint_path)

        # Save epoch-specific checkpoint
        if save_separately:
            epoch_checkpoint = f"{self.checkpoint_dir}/checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, epoch_checkpoint)
            print(f"  ✓ Saved checkpoint: checkpoint_epoch_{epoch+1}.pth")

        # Save history separately
        with open(self.history_path, 'wb') as f:
            pickle.dump(history, f)

        print(f"  ✓ Checkpoint saved at epoch {epoch+1}")

        # Save best model separately
        if is_best:
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': best_val_acc,
                'val_f1': best_val_f1,
                'epoch': epoch,
                'history': history
            }, self.best_model_path)
            print(f"  ✓ Best model saved! (Acc: {best_val_acc:.4f}, F1: {best_val_f1:.4f})")

    def load_checkpoint(self, model, optimizer=None, scheduler=None):
        """Load training state if exists"""
        print(f"\n🔍 Looking for checkpoints in: {self.checkpoint_dir}")

        if not os.path.exists(self.checkpoint_dir):
            print(f"  Checkpoint directory does not exist")
            return 0, 0.0, 0.0, 0, self._init_history(), 0.0

        checkpoint_files = glob.glob(f"{self.checkpoint_dir}/checkpoint_epoch_*.pth")
        if checkpoint_files:
            print(f"  Found checkpoint files:")
            for cf in checkpoint_files:
                print(f"    - {os.path.basename(cf)}")

        latest_checkpoint, latest_epoch = self.get_latest_checkpoint()

        if latest_checkpoint and os.path.exists(latest_checkpoint):
            print(f"\n🔄 Loading latest checkpoint from epoch {latest_epoch}")
            checkpoint_path = latest_checkpoint
        elif os.path.exists(self.checkpoint_path):
            print(f"\n🔄 Loading checkpoint from {self.checkpoint_path}")
            checkpoint_path = self.checkpoint_path
        else:
            print("\n🔄 No checkpoint found. Starting from scratch.")
            return 0, 0.0, 0.0, 0, self._init_history(), 0.0

        try:
            checkpoint = torch.load(checkpoint_path,
                                   map_location=self.config.device,
                                   weights_only=False)

            model.load_state_dict(checkpoint['model_state_dict'])

            if optimizer and 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict']:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(self.config.device)
                print("  ✓ Optimizer state loaded")

            if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                print("  ✓ Scheduler state loaded")

            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint['best_val_acc']
            best_val_f1 = checkpoint['best_val_f1']
            patience_counter = checkpoint['patience_counter']
            history = checkpoint['history']
            current_alpha = checkpoint.get('current_alpha', 0.0)

            print(f"\n  ✓ Successfully resumed from epoch {start_epoch}/{self.config.NUM_EPOCHS}")
            print(f"  ✓ Best val acc: {best_val_acc:.4f}, Best val f1: {best_val_f1:.4f}")
            print(f"  ✓ Patience counter: {patience_counter}")
            print(f"  ✓ Current alpha: {current_alpha:.4f}")

            return start_epoch, best_val_acc, best_val_f1, patience_counter, history, current_alpha

        except Exception as e:
            print(f"  ⚠️ Error loading checkpoint: {e}")
            import traceback
            traceback.print_exc()
            print("  Starting from scratch...")
            return 0, 0.0, 0.0, 0, self._init_history(), 0.0

    def _init_history(self):
        """Initialize empty history dictionary"""
        return {
            'train_acc': [], 'val_acc': [],
            'domain_acc': [], 'alpha': [],
            'loss': [], 'val_f1': [], 'val_auc': [],
            'learning_rates': []
        }

    def load_best_model(self, model):
        """Load the best saved model"""
        if os.path.exists(self.best_model_path):
            print(f"\n🔄 Loading best model from {self.best_model_path}")
            checkpoint = torch.load(self.best_model_path,
                                   map_location=self.config.device,
                                   weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  ✓ Best model from epoch {checkpoint['epoch']+1}")
            print(f"  ✓ Val acc: {checkpoint['val_acc']:.4f}, F1: {checkpoint['val_f1']:.4f}")
            return True
        return False

# =============================================================================
# GRADIENT REVERSAL LAYER
# =============================================================================
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

def grad_reverse(x, alpha):
    return GradientReversalFunction.apply(x, alpha)

# =============================================================================
# DOMAIN CLASSIFIER WITH NOISE
# =============================================================================
class NoisyDomainClassifier(nn.Module):
    """Domain classifier with input noise and high dropout"""
    def __init__(self, input_dim=1024, hidden_dim=8, output_dim=2, noise_std=0.1):
        super().__init__()
        self.noise_std = noise_std

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.8),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.7),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        return self.classifier(x)

# =============================================================================
# DANN MODEL WITH FEATURE EXTRACTION FOR XAI
# =============================================================================
class DANN_Fixed(nn.Module):
    def __init__(self, num_classes=2, num_domains=2):
        super().__init__()

        densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = densenet.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self._freeze_batchnorm()

        self.label_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

        self.domain_classifier = NoisyDomainClassifier(
            input_dim=1024,
            hidden_dim=config.DOMAIN_HIDDEN_DIM,
            output_dim=num_domains,
            noise_std=config.DOMAIN_NOISE_STD
        )

        print("\n" + "="*60)
        print("STABILITY-OPTIMIZED DANN MODEL")
        print("="*60)
        print("✓ BatchNorm layers FROZEN (prevents domain leakage)")
        print(f"✓ Domain classifier: 1024→{config.DOMAIN_HIDDEN_DIM}→{config.DOMAIN_HIDDEN_DIM//2}→{num_domains}")
        print(f"✓ Domain noise: {config.DOMAIN_NOISE_STD}")
        print(f"✓ Domain dropout: {config.DOMAIN_DROPOUT}")
        print(f"✓ Domain loss weight: {config.DOMAIN_LOSS_WEIGHT}")
        print(f"✓ Gradient clipping: {config.GRADIENT_CLIP}")
        print("="*60)

    def _freeze_batchnorm(self):
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
        print("✓ BatchNorm layers frozen in feature extractor")

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.features.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, x, alpha=0.0, return_features=False):
        f = self.features(x)
        f_gap = self.gap(f)
        f_flat = f_gap.view(f_gap.size(0), -1)

        y = self.label_classifier(f_flat)
        f_rev = grad_reverse(f_flat, alpha)
        d = self.domain_classifier(f_rev)

        if return_features:
            return y, d, f  # Return feature maps for XAI
        return y, d

# =============================================================================
# STABILITY-OPTIMIZED ALPHA SCHEDULE
# =============================================================================
def get_alpha(epoch, ramp_epochs=15, initial_alpha=0.0001, final_alpha=0.3):
    """
    Conservative alpha schedule for stability.
    Starts tiny, ramps smoothly over full training duration.
    Cap at 0.3 to prevent overwhelming label classifier.
    """
    if epoch < ramp_epochs:
        # Smooth sigmoid-like ramp
        p = epoch / ramp_epochs
        alpha = initial_alpha + (final_alpha - initial_alpha) * (1 - np.exp(-5 * p))
        return alpha
    else:
        return final_alpha

# =============================================================================
# ENHANCED AUGMENTATION
# =============================================================================
class EnhancedAugmentation:
    def __init__(self, color_strength=0.3):
        self.color_jitter = transforms.ColorJitter(
            brightness=color_strength,
            contrast=color_strength,
            saturation=color_strength,
            hue=min(0.1, color_strength)
        )

    def __call__(self, tensor):
        if torch.rand(1) < 0.5:
            tensor = torch.flip(tensor, dims=[2])
        if torch.rand(1) < 0.3:
            tensor = torch.flip(tensor, dims=[1])
        if torch.rand(1) < 0.3:
            k = torch.randint(0, 4, (1,)).item()
            tensor = torch.rot90(tensor, k, dims=[1, 2])

        tensor = self.color_jitter(tensor)
        return tensor

# =============================================================================
# DATASET
# =============================================================================
class DANDataset(Dataset):
    def __init__(self, dataframe, img_dir, domain_label, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.domain_label = domain_label
        self.transform = transform

        label_map = {'benign': 0, 'malignant': 1}
        self.df['label'] = self.df['label'].map(label_map)
        self.df = self.df.dropna()
        self.df['label'] = self.df['label'].astype(int)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = os.path.basename(row['processed_path'])
        img_path = os.path.join(self.img_dir, img_name)

        img = np.load(img_path).astype(np.float32)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)

        if self.transform:
            img_tensor = self.transform(img_tensor)

        return img_tensor, row['label'], self.domain_label, row['processed_path']

# =============================================================================
# COMPREHENSIVE PLOTTING FUNCTION - ALL METRICS TOGETHER
# =============================================================================
def plot_comprehensive_training_curves(history, save_dir):
    """Create comprehensive plots showing all training dynamics together"""

    epochs = range(1, len(history['train_acc']) + 1)

    # Create figure with subplots (3 rows, 2 columns)
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))

    # 1. Accuracy Curves (Training vs Validation)
    ax1 = axes[0, 0]
    ax1.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Training Accuracy', marker='o', markersize=5)
    ax1.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy', marker='s', markersize=5)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Accuracy: Training vs Validation', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    # Add best value annotation
    best_val_acc = max(history['val_acc'])
    best_epoch = np.argmax(history['val_acc']) + 1
    ax1.annotate(f'Best: {best_val_acc:.3f} (Epoch {best_epoch})',
                xy=(best_epoch, best_val_acc), xytext=(best_epoch, best_val_acc-0.1),
                arrowprops=dict(arrowstyle='->', color='green', lw=1),
                fontsize=9, color='green', fontweight='bold')

    # 2. Loss Curves
    ax2 = axes[0, 1]
    ax2.plot(epochs, history['loss'], 'brown', linewidth=2, label='Training Loss', marker='x', markersize=5)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Training Loss Curve', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    # Add trend line
    z = np.polyfit(epochs, history['loss'], 1)
    p = np.poly1d(z)
    ax2.plot(epochs, p(epochs), 'b--', alpha=0.5, label=f'Trend (slope={z[0]:.4f})')
    ax2.legend(fontsize=9)

    # 3. F1 Score Curves (Training vs Validation)
    ax3 = axes[1, 0]
    ax3.plot(epochs, history['val_f1'], 'purple', linewidth=2, label='Validation F1 Score', marker='D', markersize=5)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('F1 Score', fontsize=12)
    ax3.set_title('F1 Score Performance', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1])
    best_f1 = max(history['val_f1'])
    best_f1_epoch = np.argmax(history['val_f1']) + 1
    ax3.annotate(f'Best: {best_f1:.3f} (Epoch {best_f1_epoch})',
                xy=(best_f1_epoch, best_f1), xytext=(best_f1_epoch, best_f1-0.1),
                arrowprops=dict(arrowstyle='->', color='green', lw=1),
                fontsize=9, color='green', fontweight='bold')

    # 4. Domain Classifier Behavior (Most important for DANN)
    ax4 = axes[1, 1]
    ax4.plot(epochs, history['domain_acc'], 'g-', linewidth=2, label='Domain Accuracy', marker='^', markersize=5)
    ax4.axhline(y=0.5, linestyle='--', color='gray', alpha=0.7, linewidth=1.5, label='Chance Level (50%)')
    ax4.axhline(y=0.65, linestyle='--', color='orange', alpha=0.7, linewidth=1.5, label='Good Adaptation (<65%)')
    ax4.axhline(y=0.75, linestyle='--', color='red', alpha=0.7, linewidth=1.5, label='Warning (>75%)')

    # Fill regions
    ax4.fill_between(epochs, 0.5, [min(0.65, d) for d in history['domain_acc']],
                      alpha=0.2, color='green', label='Ideal Region')
    ax4.fill_between(epochs, 0.65, history['domain_acc'],
                      alpha=0.2, color='red', label='Needs Improvement')

    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Domain Accuracy', fontsize=12)
    ax4.set_title('Domain Classifier: Patient Fingerprint Removal', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=9, loc='upper left')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0.4, 1.0])

    # 5. Learning Rate Schedule
    ax5 = axes[2, 0]
    if 'learning_rates' in history and len(history['learning_rates']) > 0:
        ax5.plot(epochs, history['learning_rates'], 'teal', linewidth=2, label='Learning Rate', marker='h', markersize=5)
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('Learning Rate', fontsize=12)
        ax5.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3)
        ax5.set_yscale('log')
    else:
        # Alternative: Show Alpha schedule if LR not tracked
        ax5.plot(epochs, history['alpha'], 'teal', linewidth=2, label='Alpha (GRL Strength)', marker='h', markersize=5)
        ax5.axhline(y=config.FINAL_ALPHA, linestyle='--', color='red', alpha=0.5, label=f'Cap: {config.FINAL_ALPHA}')
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('Alpha Value', fontsize=12)
        ax5.set_title('Domain Adaptation Strength (α)', fontsize=14, fontweight='bold')
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3)

    # 6. Combined Performance Metrics
    ax6 = axes[2, 1]
    # Plot validation accuracy and F1 on same graph
    ax6.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy', marker='s', markersize=5)
    ax6.plot(epochs, history['val_f1'], 'purple', linewidth=2, label='Validation F1', marker='D', markersize=5)
    ax6.plot(epochs, history['val_auc'], 'orange', linewidth=2, label='Validation AUC', marker='*', markersize=5)
    ax6.set_xlabel('Epoch', fontsize=12)
    ax6.set_ylabel('Score', fontsize=12)
    ax6.set_title('Combined Validation Metrics', fontsize=14, fontweight='bold')
    ax6.legend(fontsize=9, loc='center right')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim([0, 1])

    plt.suptitle('DANN Training Dynamics: Complete Performance Overview',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/complete_training_curves.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Additional summary plot: Domain vs Label performance
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Domain Accuracy vs Validation Accuracy correlation
    axes2[0].scatter(history['domain_acc'], history['val_acc'], c=epochs, cmap='viridis',
                     s=100, alpha=0.6, edgecolors='black', linewidth=1.5)
    axes2[0].set_xlabel('Domain Accuracy (Lower = Better Adaptation)', fontsize=12)
    axes2[0].set_ylabel('Validation Accuracy', fontsize=12)
    axes2[0].set_title('Domain Adaptation vs Label Performance', fontsize=14, fontweight='bold')
    axes2[0].axvline(x=0.65, linestyle='--', color='green', alpha=0.7, label='Good Adaptation Threshold')
    axes2[0].axvline(x=0.75, linestyle='--', color='red', alpha=0.7, label='Poor Adaptation Threshold')
    cbar = plt.colorbar(axes2[0].collections[0], ax=axes2[0])
    cbar.set_label('Epoch', fontsize=10)
    axes2[0].legend(fontsize=9)
    axes2[0].grid(True, alpha=0.3)

    # Right: Domain Confusion (1 - Domain Acc) vs F1 Score
    domain_confusion = [1 - d for d in history['domain_acc']]
    axes2[1].plot(epochs, domain_confusion, 'g-', linewidth=2, label='Domain Confusion (1 - Domain Acc)', marker='^', markersize=5)
    axes2[1].plot(epochs, history['val_f1'], 'purple', linewidth=2, label='Validation F1 Score', marker='D', markersize=5)
    axes2[1].set_xlabel('Epoch', fontsize=12)
    axes2[1].set_ylabel('Score', fontsize=12)
    axes2[1].set_title('Domain Confusion vs F1 Score (Higher Confusion = Better)', fontsize=14, fontweight='bold')
    axes2[1].legend(fontsize=10)
    axes2[1].grid(True, alpha=0.3)
    axes2[1].set_ylim([0, 1])

    plt.suptitle('Domain Adaptation Effectiveness Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/domain_adaptation_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Print summary statistics
    print("\n" + "="*60)
    print("TRAINING SUMMARY STATISTICS")
    print("="*60)
    print(f"Best Validation Accuracy: {max(history['val_acc']):.4f} (Epoch {np.argmax(history['val_acc'])+1})")
    print(f"Best Validation F1 Score: {max(history['val_f1']):.4f} (Epoch {np.argmax(history['val_f1'])+1})")
    print(f"Best Validation AUC: {max(history['val_auc']):.4f} (Epoch {np.argmax(history['val_auc'])+1})")
    print(f"Final Domain Accuracy: {history['domain_acc'][-1]:.4f}")
    print(f"Initial Domain Accuracy: {history['domain_acc'][0]:.4f}")
    print(f"Domain Adaptation Improvement: {history['domain_acc'][0] - history['domain_acc'][-1]:.4f}")
    print(f"Max Alpha Reached: {max(history['alpha']):.4f} (Capped at {config.FINAL_ALPHA})")

    # Calculate and print convergence metrics
    if len(history['val_acc']) >= 5:
        last_5_acc = np.mean(history['val_acc'][-5:])
        print(f"Last 5 epochs avg accuracy: {last_5_acc:.4f}")

    if history['domain_acc'][-1] < 0.65:
        print("\n✅ DOMAIN ADAPTATION: SUCCESSFUL")
        print("   The model has learned domain-invariant features!")
    elif history['domain_acc'][-1] < 0.75:
        print("\n⚠️ DOMAIN ADAPTATION: PARTIAL")
        print("   Consider further reducing DOMAIN_LR or DOMAIN_LOSS_WEIGHT")
    else:
        print("\n❌ DOMAIN ADAPTATION: NEEDS IMPROVEMENT")
        print("   Try: DOMAIN_LOSS_WEIGHT = 0.005 or lower FINAL_ALPHA = 0.2")

# =============================================================================
# COMPREHENSIVE EVALUATION METRICS
# =============================================================================
def compute_detailed_metrics(y_true, y_pred, y_prob):
    """Compute comprehensive evaluation metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
        'specificity': recall_score(y_true, y_pred, average='binary', pos_label=0, zero_division=0),
        'f1': f1_score(y_true, y_pred, average='binary', zero_division=0),
        'auc': roc_auc_score(y_true, y_prob)
    }

    # Calculate sensitivity and specificity manually
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

    return metrics

# =============================================================================
# EXPLAINABLE AI: ATTENTION VISUALIZATION
# =============================================================================
def visualize_attention_maps(model, dataloader, config, num_samples=2):
    """Visualize attention maps from DenseNet block features (7x7x1024)"""
    model.eval()

    # Get 2 benign and 2 malignant samples
    benign_samples = []
    malignant_samples = []

    for images, labels, domains, paths in dataloader:
        for i in range(len(labels)):
            if labels[i].item() == 0 and len(benign_samples) < num_samples:
                benign_samples.append((images[i], labels[i], paths[i]))
            elif labels[i].item() == 1 and len(malignant_samples) < num_samples:
                malignant_samples.append((images[i], labels[i], paths[i]))

        if len(benign_samples) >= num_samples and len(malignant_samples) >= num_samples:
            break

    fig, axes = plt.subplots(2, num_samples * 2, figsize=(16, 8))

    all_samples = benign_samples + malignant_samples
    titles = ['Benign'] * num_samples + ['Malignant'] * num_samples

    for idx, (image, label, path) in enumerate(all_samples):
        # Prepare image for visualization
        img_display = image.cpu().numpy().transpose(1, 2, 0)
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min() + 1e-8)

        # Forward pass with feature extraction
        with torch.no_grad():
            image_batch = image.unsqueeze(0).to(config.device)
            output, domain, feature_maps = model(image_batch, alpha=0.0, return_features=True)

            # feature_maps shape: [1, 1024, 7, 7] - DenseNet block4 output
            attention_map = feature_maps[0].mean(dim=0).cpu().numpy()  # Mean across channels: [7, 7]

            # Get prediction
            prob = torch.softmax(output, dim=1)[0, 1].item()
            pred_class = 1 if prob >= 0.5 else 0

        # Upsample attention map to image size (224x224)
        from scipy.ndimage import zoom
        zoom_factor = 224 / 7
        attention_upsampled = zoom(attention_map, zoom_factor)

        # Normalize attention map
        attention_norm = (attention_upsampled - attention_upsampled.min()) / (attention_upsampled.max() - attention_upsampled.min() + 1e-8)

        # Plot original image
        row = 0 if idx < num_samples else 1
        col = (idx % num_samples) * 2

        axes[row, col].imshow(img_display)
        color = 'green' if pred_class == label.item() else 'red'
        axes[row, col].set_title(f'{titles[idx]} (True)\nPred: {pred_class} | Prob: {prob:.3f}',
                                  fontsize=10, color=color, fontweight='bold')
        axes[row, col].axis('off')

        # Plot attention overlay
        axes[row, col + 1].imshow(img_display)
        im = axes[row, col + 1].imshow(attention_norm, cmap='jet', alpha=0.5)
        axes[row, col + 1].set_title(f'Attention Map - {titles[idx]}', fontsize=10)
        axes[row, col + 1].axis('off')
        plt.colorbar(im, ax=axes[row, col + 1], fraction=0.046, pad=0.04)

    plt.suptitle('Explainable AI: DenseNet Block4 (7x7x1024) Feature Attention Maps\nBenign vs Malignant ROI Visualization',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_DIR}/attention_maps.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Create additional visualization: Attention distribution across patches
    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))

    for idx, (image, label, path) in enumerate(all_samples):
        with torch.no_grad():
            image_batch = image.unsqueeze(0).to(config.device)
            output, domain, feature_maps = model(image_batch, alpha=0.0, return_features=True)
            attention_map = feature_maps[0].mean(dim=0).cpu().numpy()

        row = 0 if idx < num_samples else 1
        col = idx % num_samples

        # Create attention distribution plot
        attention_flat = attention_map.flatten()
        attention_sorted = np.sort(attention_flat)[::-1]

        axes2[row, col].bar(range(1, len(attention_sorted[:20]) + 1), attention_sorted[:20])
        axes2[row, col].set_xlabel('Patch Index', fontsize=10)
        axes2[row, col].set_ylabel('Attention Weight', fontsize=10)
        axes2[row, col].set_title(f'{titles[idx]} - Top 20 Attended Patches\n(7x7 grid = 49 total patches)', fontsize=10)
        axes2[row, col].grid(True, alpha=0.3)

    plt.suptitle('Attention Distribution Analysis: Top 20 Most Important Regions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_DIR}/attention_distribution.png", dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# ENHANCED EVALUATION WITH DETAILED METRICS
# =============================================================================
def evaluate_detailed(model, test_loader, config):
    """Enhanced evaluation with comprehensive metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_paths = []

    with torch.no_grad():
        for inputs, labels, domains, paths in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)

            label_out, _ = model(inputs, alpha=0.0)
            probs = torch.softmax(label_out, dim=1)
            _, preds = torch.max(label_out, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_paths.extend(paths)

    # Compute comprehensive metrics
    metrics = compute_detailed_metrics(all_labels, all_preds, all_probs)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    return metrics, cm, all_labels, all_preds, all_probs, all_paths

# =============================================================================
# TRAINING FUNCTION WITH COMPREHENSIVE TRACKING
# =============================================================================
def train_dann(model, train_loader, val_loader, config, checkpoint_manager):
    optimizer = optim.Adam([
        {'params': model.features.parameters(), 'lr': config.FEATURE_LR},
        {'params': model.label_classifier.parameters(), 'lr': config.LABEL_LR},
        {'params': model.domain_classifier.parameters(), 'lr': config.DOMAIN_LR}
    ], weight_decay=config.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    criterion_label = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()

    if config.RESUME_TRAINING:
        start_epoch, best_val_acc, best_val_f1, patience_counter, history, last_alpha = checkpoint_manager.load_checkpoint(
            model, optimizer, scheduler
        )
    else:
        start_epoch = 0
        best_val_acc = 0.0
        best_val_f1 = 0.0
        patience_counter = 0
        history = checkpoint_manager._init_history()
        last_alpha = 0.0

    print("\n" + "="*60)
    print("STABILITY-OPTIMIZED TRAINING WITH COMPREHENSIVE MONITORING")
    print(f"Starting from epoch: {start_epoch + 1}/{config.NUM_EPOCHS}")
    print(f"Feature LR: {config.FEATURE_LR}, Label LR: {config.LABEL_LR}, Domain LR: {config.DOMAIN_LR}")
    print(f"Domain weight: {config.DOMAIN_LOSS_WEIGHT}")
    print(f"Gradient clip: {config.GRADIENT_CLIP}")
    print(f"Alpha schedule: {config.INITIAL_ALPHA} → {config.FINAL_ALPHA} over {config.ALPHA_RAMP_EPOCHS} epochs")
    print(f"Best so far - Acc: {best_val_acc:.4f}, F1: {best_val_f1:.4f}")
    print(f"Patience: {config.PATIENCE} epochs for early stopping")
    print("="*60 + "\n")

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        alpha = get_alpha(epoch, config.ALPHA_RAMP_EPOCHS,
                         config.INITIAL_ALPHA, config.FINAL_ALPHA)

        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)

        # Training
        model.train()
        train_correct = 0
        train_total = 0
        domain_correct = 0
        domain_total = 0
        total_loss = 0
        train_all_preds = []
        train_all_labels = []
        train_all_probs = []

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS} [α={alpha:.4f}]")

        for batch_idx, (inputs, labels, domains, _) in enumerate(progress_bar):
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)
            domains = domains.to(config.device)

            label_out, domain_out = model(inputs, alpha)

            loss_label = criterion_label(label_out, labels)
            loss_domain = criterion_domain(domain_out, domains)
            loss = loss_label + config.DOMAIN_LOSS_WEIGHT * loss_domain

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            optimizer.step()

            _, preds = torch.max(label_out, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            probs = torch.softmax(label_out, dim=1)
            train_all_preds.extend(preds.cpu().numpy())
            train_all_labels.extend(labels.cpu().numpy())
            train_all_probs.extend(probs[:, 1].cpu().numpy())

            _, domain_preds = torch.max(domain_out, 1)
            domain_correct += (domain_preds == domains).sum().item()
            domain_total += domains.size(0)

            total_loss += loss.item()

            progress_bar.set_postfix({
                'loss': f'{total_loss/(batch_idx+1):.3f}',
                'acc': f'{100*train_correct/train_total:.1f}',
                'dom': f'{100*domain_correct/domain_total:.1f}'
            })

        # Compute training metrics
        train_acc = train_correct / train_total
        train_f1 = f1_score(train_all_labels, train_all_preds, average='binary')
        train_auc = roc_auc_score(train_all_labels, train_all_probs)
        train_domain_acc = domain_correct / domain_total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_domain_correct = 0
        val_domain_total = 0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for inputs, labels, domains, _ in val_loader:
                inputs = inputs.to(config.device)
                labels = labels.to(config.device)
                domains = domains.to(config.device)

                label_out, domain_out = model(inputs, alpha=0.0)
                probs = torch.softmax(label_out, dim=1)

                _, preds = torch.max(label_out, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                _, domain_preds = torch.max(domain_out, 1)
                val_domain_correct += (domain_preds == domains).sum().item()
                val_domain_total += domains.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        val_acc = val_correct / val_total
        val_domain_acc = val_domain_correct / val_domain_total
        val_f1 = f1_score(all_labels, all_preds, average='binary')
        val_auc = roc_auc_score(all_labels, all_probs)

        # Store history
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['domain_acc'].append(val_domain_acc)
        history['alpha'].append(alpha)
        history['loss'].append(total_loss/len(train_loader))
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)

        print(f"\nEpoch {epoch+1}:")
        print(f"  Label - Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
        print(f"  Label - Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, Val AUC: {val_auc:.4f}")
        print(f"  Domain - Train: {train_domain_acc:.4f}, Val: {val_domain_acc:.4f}")
        print(f"  Alpha: {alpha:.4f}, LR: {current_lr:.2e}, Patience: {patience_counter}/{config.PATIENCE}")

        if val_domain_acc > 0.75:
            print(f"  ⚠️ Domain accuracy {val_domain_acc:.2%} > 75% - Still too high")
        elif val_domain_acc < 0.65:
            print(f"  ✅ GOOD: Domain accuracy {val_domain_acc:.2%} - Adaptation working!")
        elif val_domain_acc < 0.55:
            print(f"  🌟 EXCELLENT: Domain accuracy near chance ({val_domain_acc:.2%})!")

        scheduler.step()

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            patience_counter = 0
            print(f"  ✓ New best model! (Acc: {best_val_acc:.4f}, F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1

        if (epoch + 1) % config.SAVE_CHECKPOINT_EVERY_N_EPOCHS == 0 or is_best:
            checkpoint_manager.save_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                best_val_acc=best_val_acc,
                best_val_f1=best_val_f1,
                patience_counter=patience_counter,
                current_alpha=alpha,
                is_best=is_best,
                save_separately=True
            )

        if patience_counter >= config.PATIENCE:
            print(f"\n⚠️ Early stopping triggered at epoch {epoch+1}")
            print(f"   Best validation accuracy: {best_val_acc:.4f}")
            break

        if val_domain_acc > 0.85 and epoch > 10:
            print(f"\n❌ Domain accuracy too high ({val_domain_acc:.2%}) - Stopping")
            break

    return history

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("="*60)
    print("STABILITY-OPTIMIZED DANN - COMPREHENSIVE MONITORING")
    print("="*60)

    print(f"\n📁 Checking for existing checkpoints in: {config.CHECKPOINT_DIR}")
    if os.path.exists(config.CHECKPOINT_DIR):
        checkpoint_files = glob.glob(f"{config.CHECKPOINT_DIR}/checkpoint_epoch_*.pth")
        if checkpoint_files:
            print(f"\n✅ Found {len(checkpoint_files)} existing checkpoint(s):")
            for cf in sorted(checkpoint_files):
                epoch_num = cf.split('_')[-1].split('.')[0]
                file_size = os.path.getsize(cf) / (1024 * 1024)
                print(f"  - Epoch {epoch_num}: {os.path.basename(cf)} ({file_size:.2f} MB)")

            if config.RESUME_TRAINING:
                print("\n✅ Resume training is ENABLED - will continue from the latest checkpoint")
            else:
                print("\n⚠️ Resume training is DISABLED - will start from scratch")
        else:
            print("\n📁 No checkpoint files found - starting fresh training")
    else:
        print(f"\n📁 Checkpoint directory does not exist: {config.CHECKPOINT_DIR}")

    print("\n📂 Loading data...")
    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    print("\n📊 Creating domain split...")
    benign = train_df[train_df['label'] == 'benign']
    malignant = train_df[train_df['label'] == 'malignant']

    n_source_benign = int(len(benign) * 0.7)
    n_source_malignant = int(len(malignant) * 0.7)

    source_benign = benign.sample(n_source_benign, random_state=42)
    source_malignant = malignant.sample(n_source_malignant, random_state=42)

    source_df = pd.concat([source_benign, source_malignant])
    target_df = train_df.drop(source_df.index)

    print(f"  Source: {len(source_df)}, Target: {len(target_df)}")

    transform = EnhancedAugmentation(color_strength=config.COLOR_JITTER_STRENGTH)

    source_dataset = DANDataset(source_df, config.TRAIN_IMG_DIR, 0, transform)
    target_dataset = DANDataset(target_df, config.TRAIN_IMG_DIR, 1, transform)

    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset([source_dataset, target_dataset])
    val_dataset = DANDataset(val_df, config.VAL_IMG_DIR, 0)
    test_dataset = DANDataset(test_df, config.TEST_IMG_DIR, 0)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=0)

    model = DANN_Fixed(num_classes=2, num_domains=2).to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nParameter stats:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")

    checkpoint_manager = CheckpointManager(config)
    history = train_dann(model, train_loader, val_loader, config, checkpoint_manager)

    print("\n📊 Generating comprehensive training plots...")
    plot_comprehensive_training_curves(history, config.FIGURES_DIR)

    checkpoint_manager.load_best_model(model)

    # Enhanced evaluation with detailed metrics
    print("\n📊 Detailed Test Set Evaluation...")
    test_metrics, cm, all_labels, all_preds, all_probs, all_paths = evaluate_detailed(model, test_loader, config)

    print("\n" + "="*60)
    print("DETAILED TEST SET RESULTS")
    print("="*60)
    print(f"Accuracy:     {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"Precision:    {test_metrics['precision']:.4f} ({test_metrics['precision']*100:.2f}%)")
    print(f"Recall/Sensitivity: {test_metrics['recall']:.4f} ({test_metrics['recall']*100:.2f}%)")
    print(f"Specificity:  {test_metrics['specificity']:.4f} ({test_metrics['specificity']*100:.2f}%)")
    print(f"F1 Score:     {test_metrics['f1']:.4f}")
    print(f"ROC-AUC:      {test_metrics['auc']:.4f}")
    print("="*60)

    # Print per-class performance
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion Matrix Breakdown:")
    print(f"  True Negatives (Benign correct):  {tn}")
    print(f"  False Positives (Benign→Malignant): {fp}")
    print(f"  False Negatives (Malignant→Benign): {fn}")
    print(f"  True Positives (Malignant correct): {tp}")

    # Confusion matrix visualization
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    plt.title('Confusion Matrix - Stability-Optimized DANN', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.savefig(f"{config.FIGURES_DIR}/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

    # ROC Curve
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC-AUC = {test_metrics["auc"]:.4f}')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title('ROC Curve - Test Set Performance', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{config.FIGURES_DIR}/roc_curve.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Explainable AI: Visualize attention maps
    print("\n📊 Generating Explainable AI Visualizations...")
    print("   Visualizing DenseNet Block4 (7x7x1024) feature attention maps...")
    visualize_attention_maps(model, test_loader, config, num_samples=2)

    # Save detailed results
    results_summary = {
        'test_accuracy': test_metrics['accuracy'],
        'test_precision': test_metrics['precision'],
        'test_recall_sensitivity': test_metrics['recall'],
        'test_specificity': test_metrics['specificity'],
        'test_f1': test_metrics['f1'],
        'test_auc': test_metrics['auc'],
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp,
        'final_domain_accuracy': history['domain_acc'][-1] if history['domain_acc'] else 1.0,
        'domain_adaptation_improvement': (history['domain_acc'][0] - history['domain_acc'][-1]) if len(history['domain_acc']) > 1 else 0,
        'epochs_completed': len(history['train_acc']),
        'best_val_acc': max(history['val_acc']) if history['val_acc'] else 0,
        'best_val_f1': max(history['val_f1']) if history['val_f1'] else 0,
        'best_val_auc': max(history['val_auc']) if history['val_auc'] else 0,
        'max_alpha_used': max(history['alpha']) if history['alpha'] else 0,
        'domain_loss_weight': config.DOMAIN_LOSS_WEIGHT,
        'gradient_clip': config.GRADIENT_CLIP
    }

    results_df = pd.DataFrame([results_summary])
    results_df.to_csv(f"{config.RESULTS_DIR}/final_results.csv", index=False)

    print(f"\n✓ Results saved to {config.RESULTS_DIR}/final_results.csv")
    print(f"✓ All checkpoints preserved in {config.CHECKPOINT_DIR}")
    print(f"✓ Comprehensive plots saved to {config.FIGURES_DIR}")
    print(f"✓ Explainable AI attention maps saved to {config.FIGURES_DIR}")

if __name__ == "__main__":
    main()



# ====================================================================================================
# 4. BACKBONE COMPARISON (Table 10, 10% of the data, revised data) AND DANN ABLATION (Table 15)
# ====================================================================================================

# %% [markdown]
# # Table 10 - Backbone comparison on 10% of the data (revised: mammography = CBIS-DDSM, MGPreprocessing1)
# Complete, stand-alone notebook. Run the cells top to bottom in Google Colab (GPU recommended).
#
# What it does
#   1. Takes a 10% label-stratified subset (inside the patient-level splits) of the train / validation / test sets of EACH modality
#      (US and HP: their .npy files; MG: the CBIS-DDSM PNGs in MGPreprocessing1) and pools the three modalities.
#   2. Trains four ImageNet-pretrained backbones under the SAME protocol: backbone frozen, new head
#      (features -> 128 -> ReLU -> Dropout 0.3 -> 2) trained with Adam (lr 1e-4), batch 16, 5 epochs.
#   3. Keeps the epoch with the best VALIDATION accuracy, then evaluates the TEST set once.
#   4. Reports validation accuracy / AUROC and test accuracy / AUROC with a 95% bootstrap CI (1000 resamples).
# Output: /content/drive/MyDrive/BreastCancerModeling_v2/  (new folder - earlier results are not touched)
#   table10_backbone_comparison.csv, table10_latex.txt, log.txt, checkpoints/
# Time on a T4 GPU: about 20-40 minutes.

# %% 1. Setup and reproducibility
import os, time, json, random, datetime, numpy as np, pandas as pd, cv2, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm.auto import tqdm
from google.colab import drive
drive.mount("/content/drive")

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED); os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
seed_all()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRE = "/content/drive/MyDrive/Splits/Preprocessing"
MODALITIES = {   # name: (folder, csv name pattern, file type)
    "Ultrasound":     (f"{PRE}/USPreprocessing",    "{s}_split_processed.csv",  "npy"),
    "Mammography":    (f"{PRE}/MGPreprocessing1",   "{s}_split1_processed.csv", "png"),
    "Histopathology": (f"{PRE}/HistoPreprocessing", "{s}_split_processed.csv",  "npy"),
}
SUBSET, IMG, BATCH, EPOCHS, LR, BOOT_B = 0.10, 224, 16, 5, 1e-4, 1000
BACKBONES = ["ResNet-50", "EfficientNet-B0", "ViT-B/16", "DenseNet-121"]
OUT = "/content/drive/MyDrive/BreastCancerModeling_v2"; CKPT = f"{OUT}/checkpoints"
os.makedirs(CKPT, exist_ok=True)
LOG = f"{OUT}/log.txt"
def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(line)
    open(LOG, "a").write(line + "\n")
log("=" * 70); log("Table 10 backbone comparison v2 | device", device, "| torch", torch.__version__)

# %% 2. 10% label-stratified subset of every modality (inside the patient-level splits), loaded into memory
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

def subset(df, frac=SUBSET, seed=SEED):
    """10% of the images of this set, stratified by label. Patient isolation between train / val / test
    is already guaranteed by the patient-level split, so sampling images inside a set cannot leak patients."""
    idx = [g.sample(max(1, int(round(len(g) * frac))), random_state=seed).index for _, g in df.groupby("y")]
    return df.loc[np.concatenate(idx)].reset_index(drop=True)

def load_image(path, kind):
    if kind == "npy":                                     # US / HP: already normalised 224 x 224 x 3 float arrays
        x = np.load(path).astype(np.float32)
        if x.ndim == 2: x = np.stack([x] * 3, -1)
        if x.shape[:2] != (IMG, IMG): x = cv2.resize(x, (IMG, IMG), interpolation=cv2.INTER_AREA)
        return x
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)            # MG: 8-bit PNG -> 224 x 224 -> ImageNet normalisation (as the MG model)
    g = cv2.resize(g, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return (np.stack([g] * 3, -1) - MEAN) / STD

data = {s: {"X": [], "y": [], "mod": []} for s in ["train", "val", "test"]}
for name, (folder, pattern, kind) in MODALITIES.items():
    for s in ["train", "val", "test"]:
        df = pd.read_csv(f"{folder}/{pattern.format(s=s)}")
        lab = df.label.astype(str).str.lower()
        df["y"] = (lab.isin(["malignant", "1"])).astype(int)               # works for text or 0/1 labels
        sub = subset(df)
        X = [load_image(p if kind == "png" else os.path.join(folder, s, "images", os.path.basename(p)), kind)
             for p in tqdm(sub.processed_path, desc=f"{name} {s}", leave=False)]
        data[s]["X"] += X; data[s]["y"] += sub.y.tolist(); data[s]["mod"] += [name] * len(X)
        log(f"{name:15s} {s:5s}: {len(sub):5d} of {len(df):5d} images "
            f"({sub.patient_id.nunique()} patients; benign {int((sub.y == 0).sum())} / malignant {int((sub.y == 1).sum())})")
for s in data:
    data[s]["X"] = torch.from_numpy(np.stack(data[s]["X"])).permute(0, 3, 1, 2).contiguous()
    data[s]["y"] = torch.tensor(data[s]["y"]); log(f"pooled {s}: {len(data[s]['y'])} images")

def loader(s, shuffle):
    g = torch.Generator(); g.manual_seed(SEED)
    return DataLoader(TensorDataset(data[s]["X"], data[s]["y"]), batch_size=BATCH, shuffle=shuffle, generator=g)

# %% 3. Backbones (ImageNet weights, frozen) with the same new head
def head(n_in):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 2))
def build(name):
    if name == "ResNet-50":
        m = models.resnet50(weights="IMAGENET1K_V1"); m.fc = head(m.fc.in_features); h = m.fc
    elif name == "EfficientNet-B0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1"); m.classifier = nn.Sequential(nn.Dropout(0.3), head(1280)); h = m.classifier
    elif name == "ViT-B/16":
        m = models.vit_b_16(weights="IMAGENET1K_V1"); m.heads = head(m.heads.head.in_features); h = m.heads
    elif name == "DenseNet-121":
        m = models.densenet121(weights="IMAGENET1K_V1"); m.classifier = head(m.classifier.in_features); h = m.classifier
    for p in m.parameters(): p.requires_grad = False       # backbone frozen
    for p in h.parameters(): p.requires_grad = True        # only the head is trained
    return m.to(device), h

@torch.no_grad()
def predict(m, s):
    m.eval(); P = []
    for x, _ in loader(s, False): P.append(torch.softmax(m(x.to(device)), 1)[:, 1].cpu())
    return torch.cat(P).numpy()

def boot_ci(y, p, B=BOOT_B, seed=SEED):
    r = np.random.default_rng(seed); acc, auc = [], []
    for _ in range(B):
        i = r.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        acc.append(accuracy_score(y[i], p[i] > 0.5)); auc.append(roc_auc_score(y[i], p[i]))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(auc, [2.5, 97.5])

# %% 4. Train (best epoch on validation), test once
rows = []
yv, yt = data["val"]["y"].numpy(), data["test"]["y"].numpy()
for name in BACKBONES:
    seed_all(); m, h = build(name)
    opt, crit = torch.optim.Adam(h.parameters(), lr=LR), nn.CrossEntropyLoss()
    ck = f"{CKPT}/{name.replace('/', '_')}_best.pth"; best, t0 = -1, time.time()
    for ep in range(EPOCHS):
        m.train()
        for x, y in tqdm(loader("train", True), desc=f"{name} epoch {ep + 1}", leave=False):
            x, y = x.to(device), y.to(device); opt.zero_grad(); crit(m(x), y).backward(); opt.step()
        va = accuracy_score(yv, predict(m, "val") > 0.5)
        log(f"{name} epoch {ep + 1}: validation accuracy {va:.4f}")
        if va > best: best = va; torch.save(m.state_dict(), ck)
    m.load_state_dict(torch.load(ck, map_location=device))
    pv, pt = predict(m, "val"), predict(m, "test")
    (a_lo, a_hi), (u_lo, u_hi) = boot_ci(yt, pt)
    rows.append(dict(Model=name, Params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
                     Val_Accuracy=round(accuracy_score(yv, pv > 0.5), 3), Val_AUROC=round(roc_auc_score(yv, pv), 3),
                     Test_Accuracy=round(accuracy_score(yt, pt > 0.5), 3), Test_Acc_CI=f"{a_lo:.3f}-{a_hi:.3f}",
                     Test_AUROC=round(roc_auc_score(yt, pt), 3), Test_AUROC_CI=f"{u_lo:.3f}-{u_hi:.3f}",
                     Train_time_s=round(time.time() - t0, 1)))
    log(rows[-1]); del m; torch.cuda.empty_cache()

# %% 5. Table 10 (CSV + LaTeX rows)
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/table10_backbone_comparison.csv", index=False)
print(tab.to_string(index=False))
best_model = tab.loc[tab.Val_AUROC.idxmax(), "Model"]
lines = [f"{r.Model}{'*' if r.Model == best_model else ''} & {r.Params_M} & {r.Val_Accuracy:.3f} & {r.Val_AUROC:.3f} & "
         f"{r.Test_Accuracy:.3f} & {r.Test_AUROC:.3f} ({r.Test_AUROC_CI.replace('-', '--')}) \\\\" for r in tab.itertuples()]
open(f"{OUT}/table10_latex.txt", "w").write("\n".join(lines)); print("\nLaTeX rows:\n" + "\n".join(lines))
log(f"best backbone on VALIDATION AUROC: {best_model} | saved to {OUT}")



"""The Baseline Model (Without DANN): You take the exact same architecture (DenseNet-121) and train it on the same training data, but without the Gradient Reversal Layer (GRL) or the Domain Discriminator head. It only learns to classify the images as benign vs. malignant."""

import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import glob
import warnings
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# =============================================================================
# CONFIGURATION - BASELINE MODEL (NO DANN)
# =============================================================================
class BaselineConfig:
    BASE_PATH = "/content/drive/MyDrive/Splits/Preprocessing/HistoPreprocessing"
    TRAIN_CSV = f"{BASE_PATH}/train_split_processed.csv"
    VAL_CSV = f"{BASE_PATH}/val_split_processed.csv"
    TEST_CSV = f"{BASE_PATH}/test_split_processed.csv"
    GLOBAL_STATS = f"{BASE_PATH}/global_stats.pkl"

    # Model save paths
    MODEL_SAVE_PATH = f"{BASE_PATH}/models_sec/baseline_model.pth"
    BEST_MODEL_PATH = f"{BASE_PATH}/models_sec/baseline_best.pth"
    CHECKPOINT_PATH = f"{BASE_PATH}/models_sec/baseline_checkpoint.pth"
    CHECKPOINT_DIR = f"{BASE_PATH}/models_sec/checkpoints_baseline"

    FIGURES_DIR = f"{BASE_PATH}/modelfigures_sec/baseline"
    RESULTS_DIR = f"{BASE_PATH}/results_sec"
    HISTORY_PATH = f"{BASE_PATH}/models_sec/baseline_history.pkl"

    TRAIN_IMG_DIR = f"{BASE_PATH}/train/images"
    VAL_IMG_DIR = f"{BASE_PATH}/val/images"
    TEST_IMG_DIR = f"{BASE_PATH}/test/images"

    # Training parameters (same as DANN but without domain-specific params)
    BATCH_SIZE = 4
    ACCUMULATION_STEPS = 4
    NUM_EPOCHS = 15
    NUM_WORKERS = 0
    WEIGHT_DECAY = 1e-4
    NUM_CLASSES = 2
    GRADIENT_CLIP = 0.5
    PATIENCE = 7
    SAVE_CHECKPOINT_EVERY_N_EPOCHS = 1
    RESUME_TRAINING = True
    KEEP_N_CHECKPOINTS = 0

    # Learning rate (unified for baseline)
    LEARNING_RATE = 1e-4

    # Augmentation
    COLOR_JITTER_STRENGTH = 0.3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = BaselineConfig()

# Create directories
os.makedirs(config.FIGURES_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)
os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)

print("="*60)
print("BASELINE MODEL (NO DOMAIN ADAPTATION)")
print("="*60)
print(f"Training Settings:")
print(f"  NUM_EPOCHS: {config.NUM_EPOCHS}")
print(f"  PATIENCE: {config.PATIENCE} (Early stopping)")
print(f"  GRADIENT_CLIP: {config.GRADIENT_CLIP}")
print(f"  LEARNING_RATE: {config.LEARNING_RATE}")
print(f"  Batch Size: {config.BATCH_SIZE}")
print(f"\nCheckpoint Settings:")
print(f"  Resume training: {config.RESUME_TRAINING}")
print(f"  Checkpoint dir: {config.CHECKPOINT_DIR}")
print("="*60)

# =============================================================================
# CHECKPOINT MANAGER (Simplified for Baseline)
# =============================================================================
class BaselineCheckpointManager:
    """Manages saving and loading of training checkpoints for baseline model"""

    def __init__(self, config):
        self.config = config
        self.checkpoint_path = config.CHECKPOINT_PATH
        self.best_model_path = config.BEST_MODEL_PATH
        self.history_path = config.HISTORY_PATH
        self.checkpoint_dir = config.CHECKPOINT_DIR

    def get_latest_checkpoint(self):
        """Get the latest checkpoint file - returns (filepath, epoch) or (None, None)"""
        checkpoint_files = glob.glob(f"{self.checkpoint_dir}/checkpoint_epoch_*.pth")

        if not checkpoint_files:
            print(f"  No checkpoint files found in {self.checkpoint_dir}")
            return None, None

        def get_epoch_num(filename):
            try:
                basename = os.path.basename(filename)
                epoch_str = basename.split('_')[-1].split('.')[0]
                return int(epoch_str)
            except:
                return 0

        checkpoint_files.sort(key=get_epoch_num)
        latest_file = checkpoint_files[-1]
        latest_epoch = get_epoch_num(latest_file)

        print(f"  Latest checkpoint: {os.path.basename(latest_file)} (epoch {latest_epoch})")
        return latest_file, latest_epoch

    def save_checkpoint(self, epoch, model, optimizer, scheduler, history,
                        best_val_acc, best_val_f1, patience_counter,
                        is_best=False, save_separately=True):
        """Save complete training state"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_val_acc': best_val_acc,
            'best_val_f1': best_val_f1,
            'patience_counter': patience_counter,
            'history': history,
            'config': {
                'learning_rate': self.config.LEARNING_RATE,
                'num_epochs': self.config.NUM_EPOCHS
            }
        }

        # Save main checkpoint
        torch.save(checkpoint, self.checkpoint_path)

        # Save epoch-specific checkpoint
        if save_separately:
            epoch_checkpoint = f"{self.checkpoint_dir}/checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, epoch_checkpoint)
            print(f"  ✓ Saved checkpoint: checkpoint_epoch_{epoch+1}.pth")

        # Save history separately
        with open(self.history_path, 'wb') as f:
            pickle.dump(history, f)

        print(f"  ✓ Checkpoint saved at epoch {epoch+1}")

        # Save best model separately
        if is_best:
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': best_val_acc,
                'val_f1': best_val_f1,
                'epoch': epoch,
                'history': history
            }, self.best_model_path)
            print(f"  ✓ Best model saved! (Acc: {best_val_acc:.4f}, F1: {best_val_f1:.4f})")

    def load_checkpoint(self, model, optimizer=None, scheduler=None):
        """Load training state if exists"""
        print(f"\n🔍 Looking for checkpoints in: {self.checkpoint_dir}")

        if not os.path.exists(self.checkpoint_dir):
            print(f"  Checkpoint directory does not exist")
            return 0, 0.0, 0.0, 0, self._init_history()

        latest_checkpoint, latest_epoch = self.get_latest_checkpoint()

        if latest_checkpoint and os.path.exists(latest_checkpoint):
            print(f"\n🔄 Loading latest checkpoint from epoch {latest_epoch}")
            checkpoint_path = latest_checkpoint
        elif os.path.exists(self.checkpoint_path):
            print(f"\n🔄 Loading checkpoint from {self.checkpoint_path}")
            checkpoint_path = self.checkpoint_path
        else:
            print("\n🔄 No checkpoint found. Starting from scratch.")
            return 0, 0.0, 0.0, 0, self._init_history()

        try:
            checkpoint = torch.load(checkpoint_path,
                                   map_location=self.config.device,
                                   weights_only=False)

            model.load_state_dict(checkpoint['model_state_dict'])

            if optimizer and 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict']:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(self.config.device)
                print("  ✓ Optimizer state loaded")

            if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                print("  ✓ Scheduler state loaded")

            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint['best_val_acc']
            best_val_f1 = checkpoint['best_val_f1']
            patience_counter = checkpoint['patience_counter']
            history = checkpoint['history']

            print(f"\n  ✓ Successfully resumed from epoch {start_epoch}/{self.config.NUM_EPOCHS}")
            print(f"  ✓ Best val acc: {best_val_acc:.4f}, Best val f1: {best_val_f1:.4f}")
            print(f"  ✓ Patience counter: {patience_counter}")

            return start_epoch, best_val_acc, best_val_f1, patience_counter, history

        except Exception as e:
            print(f"  ⚠️ Error loading checkpoint: {e}")
            import traceback
            traceback.print_exc()
            print("  Starting from scratch...")
            return 0, 0.0, 0.0, 0, self._init_history()

    def _init_history(self):
        """Initialize empty history dictionary"""
        return {
            'train_acc': [], 'val_acc': [],
            'loss': [], 'val_f1': [], 'val_auc': []
        }

    def load_best_model(self, model):
        """Load the best saved model"""
        if os.path.exists(self.best_model_path):
            print(f"\n🔄 Loading best model from {self.best_model_path}")
            checkpoint = torch.load(self.best_model_path,
                                   map_location=self.config.device,
                                   weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  ✓ Best model from epoch {checkpoint['epoch']+1}")
            print(f"  ✓ Val acc: {checkpoint['val_acc']:.4f}, F1: {checkpoint['val_f1']:.4f}")
            return True
        return False

# =============================================================================
# BASELINE MODEL (DenseNet-121 without DANN components)
# =============================================================================
class BaselineModel(nn.Module):
    """Simple DenseNet-121 classifier without domain adaptation"""

    def __init__(self, num_classes=2):
        super().__init__()

        # Load pretrained DenseNet-121 (same as DANN model)
        densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = densenet.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze batch norm for consistency with DANN model
        self._freeze_batchnorm()

        # Classifier head (similar architecture to DANN's label classifier)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

        print("\n" + "="*60)
        print("BASELINE MODEL (No Domain Adaptation)")
        print("="*60)
        print("✓ DenseNet-121 backbone with frozen BatchNorm")
        print("✓ Simple classifier head: 1024→512→2")
        print("✓ No GRL, No domain discriminator")
        print("="*60)

    def _freeze_batchnorm(self):
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
        print("✓ BatchNorm layers frozen in feature extractor")

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.features.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, x):
        # Extract features (same as DANN without GRL)
        f = self.features(x)
        f = self.gap(f)
        f = f.view(f.size(0), -1)

        # Label classification only
        y = self.classifier(f)

        return y

# =============================================================================
# ENHANCED AUGMENTATION (Same as DANN)
# =============================================================================
class EnhancedAugmentation:
    def __init__(self, color_strength=0.3):
        self.color_jitter = transforms.ColorJitter(
            brightness=color_strength,
            contrast=color_strength,
            saturation=color_strength,
            hue=min(0.1, color_strength)
        )

    def __call__(self, tensor):
        if torch.rand(1) < 0.5:
            tensor = torch.flip(tensor, dims=[2])
        if torch.rand(1) < 0.3:
            tensor = torch.flip(tensor, dims=[1])
        if torch.rand(1) < 0.3:
            k = torch.randint(0, 4, (1,)).item()
            tensor = torch.rot90(tensor, k, dims=[1, 2])

        tensor = self.color_jitter(tensor)
        return tensor

# =============================================================================
# DATASET (Simplified - no domain labels needed for baseline)
# =============================================================================
class BaselineDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

        label_map = {'benign': 0, 'malignant': 1}
        self.df['label'] = self.df['label'].map(label_map)
        self.df = self.df.dropna()
        self.df['label'] = self.df['label'].astype(int)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = os.path.basename(row['processed_path'])
        img_path = os.path.join(self.img_dir, img_name)

        img = np.load(img_path).astype(np.float32)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)

        if self.transform:
            img_tensor = self.transform(img_tensor)

        return img_tensor, row['label']

# =============================================================================
# COMPREHENSIVE PLOTTING FUNCTION (Simplified for Baseline)
# =============================================================================
def plot_baseline_results(history, save_dir):
    """Create comprehensive plots for baseline model training"""

    fig = plt.figure(figsize=(16, 10))

    # 1. Training and Validation Accuracy
    ax1 = plt.subplot(2, 2, 1)
    epochs = range(1, len(history['train_acc']) + 1)
    ax1.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Train Accuracy', marker='o', markersize=4)
    ax1.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy', marker='s', markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Model Performance - Baseline', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])

    # 2. Validation Metrics (F1 and AUC)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(epochs, history['val_f1'], 'purple', linewidth=2, label='Validation F1 Score', marker='D', markersize=4)
    ax2.plot(epochs, history['val_auc'], 'orange', linewidth=2, label='Validation ROC-AUC', marker='*', markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('Validation Performance Metrics', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])

    # 3. Training Loss
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(epochs, history['loss'], 'brown', linewidth=2, label='Training Loss', marker='x', markersize=4)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Loss', fontsize=12)
    ax3.set_title('Training Loss Curve', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    # 4. Combined metrics
    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy')
    ax4.plot(epochs, history['val_f1'], 'purple', linewidth=2, label='F1 Score')
    ax4.plot(epochs, history['val_auc'], 'orange', linewidth=2, label='ROC-AUC')
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Score', fontsize=12)
    ax4.set_title('Validation Metrics Comparison', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 1])

    plt.suptitle('Baseline Model Training (No Domain Adaptation)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/baseline_training_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Print summary statistics
    print("\n" + "="*60)
    print("BASELINE TRAINING SUMMARY STATISTICS")
    print("="*60)
    print(f"Best Validation Accuracy: {max(history['val_acc']):.4f} (Epoch {np.argmax(history['val_acc'])+1})")
    print(f"Best Validation F1 Score: {max(history['val_f1']):.4f} (Epoch {np.argmax(history['val_f1'])+1})")
    print(f"Best Validation AUC: {max(history['val_auc']):.4f} (Epoch {np.argmax(history['val_auc'])+1})")
    print(f"Final Training Accuracy: {history['train_acc'][-1]:.4f}")
    print(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}")

# =============================================================================
# TRAINING FUNCTION FOR BASELINE
# =============================================================================
def train_baseline(model, train_loader, val_loader, config, checkpoint_manager):
    optimizer = optim.Adam(model.parameters(),
                          lr=config.LEARNING_RATE,
                          weight_decay=config.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    criterion = nn.CrossEntropyLoss()

    if config.RESUME_TRAINING:
        start_epoch, best_val_acc, best_val_f1, patience_counter, history = checkpoint_manager.load_checkpoint(
            model, optimizer, scheduler
        )
    else:
        start_epoch = 0
        best_val_acc = 0.0
        best_val_f1 = 0.0
        patience_counter = 0
        history = checkpoint_manager._init_history()

    print("\n" + "="*60)
    print("BASELINE MODEL TRAINING")
    print(f"Starting from epoch: {start_epoch + 1}/{config.NUM_EPOCHS}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Gradient clip: {config.GRADIENT_CLIP}")
    print(f"Best so far - Acc: {best_val_acc:.4f}, F1: {best_val_f1:.4f}")
    print(f"Patience: {config.PATIENCE} epochs for early stopping")
    print("="*60 + "\n")

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        # Training
        model.train()
        train_correct = 0
        train_total = 0
        total_loss = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")

        for batch_idx, (inputs, labels) in enumerate(progress_bar):
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            total_loss += loss.item()

            progress_bar.set_postfix({
                'loss': f'{total_loss/(batch_idx+1):.3f}',
                'acc': f'{100*train_correct/train_total:.1f}'
            })

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(config.device)
                labels = labels.to(config.device)

                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)

                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        val_f1 = f1_score(all_labels, all_preds, average='binary')
        val_auc = roc_auc_score(all_labels, all_probs)

        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['loss'].append(total_loss/len(train_loader))
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)

        print(f"\nEpoch {epoch+1}:")
        print(f"  Label - Train: {train_acc:.4f}, Val: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
        print(f"  Patience: {patience_counter}/{config.PATIENCE}")

        scheduler.step()

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            patience_counter = 0
            print(f"  ✓ New best model! (Acc: {best_val_acc:.4f}, F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1

        if (epoch + 1) % config.SAVE_CHECKPOINT_EVERY_N_EPOCHS == 0 or is_best:
            checkpoint_manager.save_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                best_val_acc=best_val_acc,
                best_val_f1=best_val_f1,
                patience_counter=patience_counter,
                is_best=is_best,
                save_separately=True
            )

        if patience_counter >= config.PATIENCE:
            print(f"\n⚠️ Early stopping triggered at epoch {epoch+1}")
            print(f"   No improvement for {config.PATIENCE} epochs")
            print(f"   Best validation accuracy: {best_val_acc:.4f}")
            break

    return history

# =============================================================================
# EVALUATION
# =============================================================================
def evaluate_baseline(model, test_loader, config):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(config.device)
            labels = labels.to(config.device)

            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    accuracy = correct / total
    f1 = f1_score(all_labels, all_preds, average='binary')
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)

    return accuracy, f1, auc, cm

# =============================================================================
# MAIN
# =============================================================================
def main():
    print("="*60)
    print("BASELINE MODEL TRAINING (NO DOMAIN ADAPTATION)")
    print("="*60)

    print(f"\n📁 Checking for existing checkpoints in: {config.CHECKPOINT_DIR}")
    if os.path.exists(config.CHECKPOINT_DIR):
        checkpoint_files = glob.glob(f"{config.CHECKPOINT_DIR}/checkpoint_epoch_*.pth")
        if checkpoint_files:
            print(f"\n✅ Found {len(checkpoint_files)} existing checkpoint(s):")
            for cf in sorted(checkpoint_files):
                epoch_num = cf.split('_')[-1].split('.')[0]
                file_size = os.path.getsize(cf) / (1024 * 1024)
                print(f"  - Epoch {epoch_num}: {os.path.basename(cf)} ({file_size:.2f} MB)")

    print("\n📂 Loading data...")
    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    transform = EnhancedAugmentation(color_strength=config.COLOR_JITTER_STRENGTH)

    train_dataset = BaselineDataset(train_df, config.TRAIN_IMG_DIR, transform)
    val_dataset = BaselineDataset(val_df, config.VAL_IMG_DIR)
    test_dataset = BaselineDataset(test_df, config.TEST_IMG_DIR)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=0)

    model = BaselineModel(num_classes=2).to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nParameter stats:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")

    checkpoint_manager = BaselineCheckpointManager(config)
    history = train_baseline(model, train_loader, val_loader, config, checkpoint_manager)

    print("\n📊 Generating training plots...")
    plot_baseline_results(history, config.FIGURES_DIR)

    checkpoint_manager.load_best_model(model)

    print("\n📊 Final evaluation on test set...")
    accuracy, f1, auc, cm = evaluate_baseline(model, test_loader, config)

    print("\n" + "="*60)
    print("BASELINE FINAL RESULTS (NO DOMAIN ADAPTATION)")
    print("="*60)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("="*60)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    plt.title('Confusion Matrix - Baseline Model')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.savefig(f"{config.FIGURES_DIR}/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

    results_summary = {
        'test_accuracy': accuracy,
        'test_f1': f1,
        'test_auc': auc,
        'epochs_completed': len(history['train_acc']),
        'best_val_acc': max(history['val_acc']) if history['val_acc'] else 0,
        'best_val_f1': max(history['val_f1']) if history['val_f1'] else 0,
        'best_val_auc': max(history['val_auc']) if history['val_auc'] else 0,
        'model_type': 'baseline_no_dann'
    }

    results_df = pd.DataFrame([results_summary])
    results_df.to_csv(f"{config.RESULTS_DIR}/baseline_results.csv", index=False)
    print(f"\n✓ Results saved to {config.RESULTS_DIR}/baseline_results.csv")
    print(f"✓ Checkpoints preserved in {config.CHECKPOINT_DIR}")
    print(f"✓ Plots saved to {config.FIGURES_DIR}")

if __name__ == "__main__":
    main()



# ====================================================================================================
# 5. MAMMOGRAPHY - CBIS-DDSM catalog, patient-level split, preprocessing
# ====================================================================================================

# %% [markdown]
# # CBIS-DDSM - Step 1 and Step 2: build the catalogs
# Step 1 -> /content/drive/MyDrive/datasets/mamography1_dataset_catalog.xlsx
#           columns: patient_id | path | modality | label | original_filename | file_size_bytes | dataset_source | folder
#           (a 2nd sheet "cbis_details" keeps view, side, abnormality type, official set, pathology - for the paper)
# Step 2 -> /content/drive/MyDrive/datasets/combined_multimodality_dataset1.xlsx
#           columns: patient_id | path | modality | label | source_file
#           = new CBIS-DDSM mammography rows + your existing ultrasound and histopathology rows (unchanged).
# Your existing files are NOT modified. Runs in about 2-5 minutes (CPU is enough).

# %% 0. Settings
import os, glob, datetime
import pandas as pd, numpy as np
from google.colab import drive
drive.mount("/content/drive")

DATASETS  = "/content/drive/MyDrive/datasets"
CBIS_ROOT = f"{DATASETS}/mammography"                 # contains jpeg/ and csv/
JPEG_DIR  = f"{CBIS_ROOT}/jpeg"
CSV_DIR   = f"{CBIS_ROOT}/csv"
ABNORMALITY = "mass"        # "mass" (recommended: same lesion type as the paper) or "both" (mass + calcification)
OUT_CATALOG  = f"{DATASETS}/mamography1_dataset_catalog.xlsx"
OLD_COMBINED = f"{DATASETS}/combined_multimodality_dataset.xlsx"
OUT_COMBINED = f"{DATASETS}/combined_multimodality_dataset1.xlsx"
LOG = f"{DATASETS}/catalog_cbis_log.txt"
def log(*a):
    m = " ".join(str(x) for x in a); line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {m}"
    print(line); open(LOG, "a").write(line + "\n")
log("=" * 60); log("CBIS-DDSM catalog build | abnormality:", ABNORMALITY)
for p in [JPEG_DIR, CSV_DIR]:
    assert os.path.isdir(p), f"Folder not found: {p}"
log("CSV files:", sorted(os.listdir(CSV_DIR)))

# %% 1. Step 1 - mamography1_dataset_catalog.xlsx
types = ["mass"] if ABNORMALITY == "mass" else ["mass", "calc"]
cases = []
for t in types:
    for s in ["train", "test"]:
        d = pd.read_csv(f"{CSV_DIR}/{t}_case_description_{s}_set.csv")
        d.columns = [c.strip().replace("breast density", "breast_density") for c in d.columns]
        d["abnormality_type"] = t; d["official_set"] = s; cases.append(d)
cases = pd.concat(cases, ignore_index=True)
cases["label"] = cases.pathology.map({"MALIGNANT": "malignant", "BENIGN": "benign",
                                      "BENIGN_WITHOUT_CALLBACK": "benign"})
assert cases.label.notna().all(), "unexpected pathology value"
cases["crop_series"] = cases["cropped image file path"].str.strip().str.split("/").str[2]
log(f"ROI rows: {len(cases)} | patients: {cases.patient_id.nunique()} | pathology:",
    cases.pathology.value_counts().to_dict())

# locate the cropped ROI jpeg of every row via dicom_info.csv
di = pd.read_csv(f"{CSV_DIR}/dicom_info.csv")
di["series"] = di.image_path.str.split("/").str[2]
di["local"] = di.image_path.str.replace(r"^CBIS-DDSM/jpeg", JPEG_DIR, regex=True)
di["px"] = di.Rows * di.Columns
crop = di[di.SeriesDescription == "cropped images"].drop_duplicates("series").set_index("series")
# series whose description is missing: the smaller image of the folder is the crop (the mask is full size)
unk = di[di.SeriesDescription.isna()].sort_values("px").drop_duplicates("series").set_index("series")
cases["path"] = cases.crop_series.map(crop.local).fillna(cases.crop_series.map(unk.local))
cases["exists"] = cases.path.map(lambda p: isinstance(p, str) and os.path.exists(p))
log(f"cropped ROI image found in dicom_info: {cases.path.notna().sum()}/{len(cases)} | file exists on Drive: {cases.exists.sum()}")
if cases.exists.sum() < 0.98 * len(cases):          # fallback: index the jpeg folder directly
    log("  many paths missing - indexing the jpeg folder (one-time, a few minutes)...")
    idx = {}
    for f in glob.glob(f"{JPEG_DIR}/*/*.jpg"):
        idx.setdefault(f.split("/")[-2], []).append(f)
    def pick(series):
        fs = idx.get(series, [])
        if not fs: return None
        names = set(os.path.basename(f) for f in fs)
        cand = crop.local.get(series)
        if isinstance(cand, str) and os.path.basename(cand) in names:
            return [f for f in fs if os.path.basename(f) == os.path.basename(cand)][0]
        return min(fs, key=os.path.getsize)            # crop is the smaller file
    cases["path"] = cases.crop_series.map(pick)
    cases["exists"] = cases.path.map(lambda p: isinstance(p, str) and os.path.exists(p))
    log(f"  after indexing: file exists {cases.exists.sum()}/{len(cases)}")
missing = cases[~cases.exists]
if len(missing): log(f"  dropped {len(missing)} ROI(s) with no image:", missing.patient_id.tolist())
cases = cases[cases.exists].reset_index(drop=True)

cat = pd.DataFrame({
    "patient_id": cases.patient_id,                       # real CBIS-DDSM patient ID (P_00001 ...)
    "path": cases.path,
    "modality": "mammography",
    "label": cases.label,
    "original_filename": cases.path.map(os.path.basename),
    "file_size_bytes": cases.path.map(os.path.getsize),
    "dataset_source": "CBIS-DDSM",
    "folder": cases.path.map(lambda p: "jpeg/" + p.split("/")[-2]),
})
details = pd.concat([cat[["patient_id", "path"]], cases[[
    "abnormality_type", "official_set", "pathology", "left or right breast", "image view",
    "abnormality id", "assessment", "subtlety", "breast_density"]]], axis=1)
assert not cat.path.duplicated().any(), "duplicate image paths"
with pd.ExcelWriter(OUT_CATALOG) as w:
    cat.to_excel(w, sheet_name="catalog", index=False)
    details.to_excel(w, sheet_name="cbis_details", index=False)
log("STEP 1 saved:", OUT_CATALOG)
log("  images:", len(cat), "| patients:", cat.patient_id.nunique(), "| labels:", cat.label.value_counts().to_dict())
log("  by official set:", pd.crosstab(details.official_set, cat.label).to_dict())
tr = set(details[details.official_set == "train"].patient_id); te = set(details[details.official_set == "test"].patient_id)
log("  patients in both official train and test:", len(tr & te), "(0 expected for a single abnormality type)")
log("  patients with both benign and malignant ROIs:", int((cat.groupby("patient_id").label.nunique() > 1).sum()))

# %% 2. Step 2 - combined_multimodality_dataset1.xlsx
old = pd.read_excel(OLD_COMBINED)
log("existing combined file:", old.modality.value_counts().to_dict())
keep = old[old.modality != "mammography"][["patient_id", "path", "modality", "label", "source_file"]]
new_mg = cat[["patient_id", "path", "modality", "label"]].assign(source_file=os.path.basename(OUT_CATALOG))
comb = pd.concat([keep, new_mg], ignore_index=True)[["patient_id", "path", "modality", "label", "source_file"]]
comb["patient_id"] = comb.patient_id.astype(str)
# safety checks: no patient_id shared between modalities, no duplicate paths
shared = comb.groupby("patient_id").modality.nunique().pipe(lambda s: s[s > 1])
assert len(shared) == 0, f"patient_id shared across modalities: {list(shared.index[:5])}"
assert not comb.path.duplicated().any(), "duplicate paths in combined file"
comb.to_excel(OUT_COMBINED, index=False)
log("STEP 2 saved:", OUT_COMBINED)
log("  rows:", len(comb)); log("  modality x label:\n" + pd.crosstab(comb.modality, comb.label, margins=True).to_string())
log("  patients per modality:", comb.groupby("modality").patient_id.nunique().to_dict())
log("DONE - send this log to Claude for the next step (patient-level split).")

import os
from google.colab import drive
for f in ["mamography1_dataset_catalog.xlsx", "combined_multimodality_dataset1.xlsx", "catalog_cbis_log.txt"]:
    p = f"/content/drive/MyDrive/datasets/{f}"
    print(f, "->", "EXISTS" if os.path.exists(p) else "missing", os.path.getsize(p) if os.path.exists(p) else "")
drive.flush_and_unmount()   # forces all pending writes to upload to Google Drive now
print("Flushed - check Drive in 1-2 minutes")

import os, datetime, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import chi2_contingency
from google.colab import drive
drive.mount("/content/drive")

DS       = "/content/drive/MyDrive/datasets"
COMBINED = f"{DS}/combined_multimodality_dataset1.xlsx"
OLD_DIR  = "/content/drive/MyDrive/Splits/splits"     # previous split (US + HP assignments are reused)
OUT      = "/content/drive/MyDrive/Splits/splits1"; os.makedirs(OUT, exist_ok=True)
RATIOS   = (0.8, 0.1, 0.1); SEEDS = 25
LOG = f"{OUT}/split1_log.txt"
def log(*a):
    m = " ".join(str(x) for x in a); line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {m}"
    print(line); open(LOG, "a").write(line + "\n")

df = pd.read_excel(COMBINED); df["patient_id"] = df.patient_id.astype(str)
df["modality_label"] = df.modality + "_" + df.label
log("=" * 60); log("Loaded", len(df), "images:", df.modality.value_counts().to_dict())

# ---- US + HP: reuse previous assignment ------------------------------------
old = pd.concat([pd.read_csv(f"{OLD_DIR}/{s}_split.csv", usecols=["path"]).assign(split=s) for s in ["train", "val", "test"]])
df = df.merge(old.drop_duplicates("path"), on="path", how="left")
keep = df.modality.isin(["ultrasound", "histopathology"])
miss = df[keep & df.split.isna()]
log(f"US/HP rows: {keep.sum()} | matched to previous split: {(keep & df.split.notna()).sum()} | not found: {len(miss)}")
assert len(miss) == 0, f"{len(miss)} US/HP images not in the previous split files - check {OLD_DIR}"

# ---- Mammography: new patient-level stratified split -----------------------
mgi = df.index[df.modality == "mammography"]; mg = df.loc[mgi]
df.loc[mgi, "split"] = np.nan
n_folds = int(round(1 / RATIOS[2]))          # 10 folds -> 1 test, 1 val, 8 train
best = None
for seed in range(SEEDS):
    fold = np.zeros(len(mg), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                                .split(mg, mg.label, mg.patient_id)): fold[te] = k
    sp = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    fr = pd.Series(sp).value_counts(normalize=True)
    if not (0.08 <= fr["test"] <= 0.12 and 0.08 <= fr["val"] <= 0.12): continue
    chi = chi2_contingency(pd.crosstab(sp, mg.label.values))[0]
    if best is None or chi < best[0]: best = (chi, seed, sp)
assert best is not None, "no seed gave 8-12% val/test"
df.loc[mgi, "split"] = best[2]
log(f"MG: chose seed {best[1]} (label chi-square {best[0]:.4f})")

# ---- checks ----------------------------------------------------------------
assert df.split.notna().all()
cross = df.groupby(["modality", "patient_id"]).split.nunique()
assert cross.max() == 1, f"LEAKAGE: {int((cross > 1).sum())} patient(s) in more than one split"
log("Patient overlap between splits: 0 (all modalities)")
for m in ["mammography", "ultrasound", "histopathology"]:
    d = df[df.modality == m]; ct = pd.crosstab(d.split, d.label).loc[["train", "val", "test"]]
    p = chi2_contingency(ct)[1]
    log(f"{m}: images {ct.sum(axis=1).to_dict()} | patients {d.groupby('split').patient_id.nunique().to_dict()} | "
        f"benign share {(ct.benign / ct.sum(axis=1)).round(3).to_dict()} | label chi-square p={p:.3f}")

# ---- save ------------------------------------------------------------------
cols = ["patient_id", "path", "modality", "label", "source_file", "modality_label"]
parts = {s: df[df.split == s][cols] for s in ["train", "val", "test"]}
for s, d in parts.items(): d.to_csv(f"{OUT}/{s}_split1.csv", index=False)
mod_ct = pd.crosstab(df.modality, df.split)
chi_mod, p_mod = chi2_contingency(mod_ct)[:2]
meta = {
    "split_ratio": "80/10/10",
    "total_images": len(df),
    "train_images": len(parts["train"]), "val_images": len(parts["val"]), "test_images": len(parts["test"]),
    "train_patients": parts["train"].patient_id.nunique(), "val_patients": parts["val"].patient_id.nunique(),
    "test_patients": parts["test"].patient_id.nunique(),
    "modalities": ", ".join(df.modality.unique()),
    "mammography_dataset": "CBIS-DDSM mass ROI crops (CC+MLO), patient-level split",
    "mammography_seed": int(best[1]),
    "us_hp_split": "unchanged from /content/drive/MyDrive/Splits/splits (previous split)",
    "modality_chi_square": round(float(chi_mod), 3), "modality_chi_square_p": round(float(p_mod), 4),
}
for m in df.modality.unique():
    for s in ["train", "val", "test"]:
        d = df[(df.modality == m) & (df.split == s)]
        meta[f"{m}_{s}_images"] = len(d); meta[f"{m}_{s}_patients"] = d.patient_id.nunique()
        meta[f"{m}_{s}_benign"] = int((d.label == "benign").sum()); meta[f"{m}_{s}_malignant"] = int((d.label == "malignant").sum())
pd.Series(meta).to_csv(f"{OUT}/split_metadata1.csv")
log("Saved to", OUT, ":", sorted(os.listdir(OUT)))
log(f"Totals: train {meta['train_images']} | val {meta['val_images']} | test {meta['test_images']}")

import os, sys, json, time, math, shutil, pickle, random, warnings, datetime
warnings.filterwarnings("ignore")
from google.colab import drive
drive.mount("/content/drive")

import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.optim as optim
import matplotlib.pyplot as plt, seaborn as sns
from tqdm.auto import tqdm
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, confusion_matrix,
                             precision_score, recall_score, roc_curve)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2_contingency, norm, beta

class C:
    # ---- inputs ----
    MASTER_XLSX = "/content/drive/MyDrive/datasets/combined_multimodality_dataset1.xlsx"
    CATALOG_XLSX = "/content/drive/MyDrive/datasets/mamography1_dataset_catalog.xlsx"   # sheet cbis_details
    US_DIR      = "/content/drive/MyDrive/Splits/Preprocessing/USPreprocessing"
    HP_DIR      = "/content/drive/MyDrive/Splits/Preprocessing/HistoPreprocessing"
    US_MODEL    = f"{US_DIR}/models/densenet121_model.pth"
    HP_MODEL    = f"{HP_DIR}/models_sec/dann_final_fixed_best.pth"
    # ---- outputs ----
    OUT    = "/content/drive/MyDrive/Claude/MG_CBIS"
    LOGS   = f"{OUT}/00_logs"
    GROUPS = f"{OUT}/01_groups"
    SPLITS = f"{OUT}/02_splits"
    PREP   = f"{OUT}/03_preprocessed"
    MODEL  = f"{OUT}/04_model"
    RES    = f"{OUT}/05_results"
    FEAT   = f"{OUT}/06_features"
    FUSION = f"{OUT}/07_fusion"
    LOCAL  = "/content/mg_cbis_cache"
    # ---- preprocessing (Table 7: median filter; CLAHE applied here because CBIS-DDSM is not pre-enhanced) ----
    IMG = 224; MEDIAN_K = 3; CLAHE_CLIP = 2.0; CLAHE_GRID = 8
    # ---- split ----
    SPLIT_SEEDS = 25
    # ---- training (same as paper / your MG code) ----
    SEED = 42; BATCH = 8; ACCUM = 2; EPOCHS = 30; LR = 1e-4; WD = 1e-4; PATIENCE = 15
    WORKERS = 2; AMP = True
    # ---- fusion ----
    MG_ONE_PER_GROUP = False   # CBIS: all MG test images may be paired (groups = patients, no augmentation copies)
    WEIGHT_GRID = [[0.33,0.34,0.33],[0.3,0.4,0.3],[0.4,0.3,0.3],[0.2,0.3,0.5],
                   [0.5,0.3,0.2],[0.2,0.5,0.3],[0.6,0.2,0.2],[0.2,0.2,0.6]]  # [US, MG, HP] as Table 12
    THRESH = 0.5; BOOT_B = 1000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for d in [C.LOGS, C.GROUPS, f"{C.GROUPS}/check_groups", C.SPLITS, C.PREP, C.MODEL,
          f"{C.MODEL}/checkpoints", C.RES, C.FEAT, C.FUSION, C.LOCAL]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = f"{C.LOGS}/run_log.txt"
SUMMARY_FILE = f"{C.LOGS}/summary.json"
def log(*a):
    msg = " ".join(str(x) for x in a)
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f: f.write(line + "\n")

def summary_update(**kw):
    s = json.load(open(SUMMARY_FILE)) if os.path.exists(SUMMARY_FILE) else {}
    s.update(kw); json.dump(s, open(SUMMARY_FILE, "w"), indent=2, default=float)

def seed_all(s=C.SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()
log("=" * 70); log("RUN START  device:", C.device,
    torch.cuda.get_device_name() if torch.cuda.is_available() else "")
log("Output folder:", C.OUT)

mg = pd.read_excel(C.MASTER_XLSX)
mg = mg[mg.modality == "mammography"].reset_index(drop=True)
mg["patient_id"] = mg.patient_id.astype(str); mg["group_id"] = mg["patient_id"]
try:
    det = pd.read_excel(C.CATALOG_XLSX, sheet_name="cbis_details")
    mg = mg.merge(det.drop(columns=["patient_id"]), on="path", how="left")
except Exception as e:
    log("  (cbis_details sheet not found - view/official set not available):", e)
missing = (~mg.path.map(os.path.exists)).sum()
log(f"STEP 1  CBIS-DDSM MG images: {len(mg)} | patients: {mg.patient_id.nunique()} | missing files: {missing}")
log("  per label:", mg.label.value_counts().to_dict())
if "image view" in mg: log("  views:", mg["image view"].value_counts().to_dict())
assert missing == 0, "Some MG paths do not exist - check combined_multimodality_dataset1.xlsx"

CACHE = f"{C.LOCAL}/cbis_u8_{len(mg)}.npy"; CACHE_DRIVE = f"{C.OUT}/cache/cbis_u8_{len(mg)}.npy"
os.makedirs(f"{C.OUT}/cache", exist_ok=True)
if not os.path.exists(CACHE) and os.path.exists(CACHE_DRIVE): shutil.copy(CACHE_DRIVE, CACHE)
BAD = f"{C.OUT}/cache/unreadable.txt"
if os.path.exists(CACHE):
    U8 = np.load(CACHE, mmap_mode="r"); log("  loaded image cache")
else:
    from concurrent.futures import ThreadPoolExecutor
    U8w = np.lib.format.open_memmap(CACHE, mode="w+", dtype=np.uint8, shape=(len(mg), C.IMG, C.IMG))
    bad = []
    def _load(i):
        g = cv2.imread(mg.path[i], cv2.IMREAD_GRAYSCALE)
        if g is None: bad.append(i); return
        g = cv2.medianBlur(g, C.MEDIAN_K)                    # impulse noise (Table 7)
        g = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=(C.CLAHE_GRID, C.CLAHE_GRID)).apply(g)  # per thread (not thread-safe)
        h, w = g.shape; s = max(h, w)                        # pad to square (keeps lesion shape)
        g = cv2.copyMakeBorder(g, (s-h)//2, s-h-(s-h)//2, (s-w)//2, s-w-(s-w)//2, cv2.BORDER_CONSTANT, value=0)
        U8w[i] = cv2.resize(g, (C.IMG, C.IMG), interpolation=cv2.INTER_AREA)
    with ThreadPoolExecutor(32) as ex:
        list(tqdm(ex.map(_load, range(len(mg))), total=len(mg), desc="read+median+CLAHE+pad+resize"))
    U8w.flush(); del U8w; open(BAD, "w").write("\n".join(map(str, bad)))
    shutil.copy(CACHE, CACHE_DRIVE); U8 = np.load(CACHE, mmap_mode="r")
    log(f"  built image cache and backed it up to Drive | unreadable images: {len(bad)}")
n_bad = len([x for x in open(BAD).read().split() if x]) if os.path.exists(BAD) else 0
log("  images per patient:", mg.groupby("patient_id").size().value_counts().sort_index().to_dict())

SPLIT_CSV = f"{C.SPLITS}/mg_split.csv"
SPLIT1_DIR = "/content/drive/MyDrive/Splits/splits1"          # made by Split1_CBIS.ipynb (preferred)
if os.path.exists(SPLIT_CSV):
    mg = pd.read_csv(SPLIT_CSV); log("STEP 3  loaded existing split")
elif all(os.path.exists(f"{SPLIT1_DIR}/{s}_split1.csv") for s in ["train", "val", "test"]):
    s1 = pd.concat([pd.read_csv(f"{SPLIT1_DIR}/{s}_split1.csv", usecols=["path"]).assign(split=s) for s in ["train", "val", "test"]])
    mg["split"] = mg.path.map(s1.drop_duplicates("path").set_index("path").split)
    assert mg.split.notna().all(), "some MG images are not in splits1 files"
    log("STEP 3  using split from", SPLIT1_DIR); mg.to_csv(SPLIT_CSV, index=False)
else:
    # try seeded patient-wise stratified splits; keep the one whose label mix is closest to the whole
    # dataset (lowest chi-square) with val/test each 8-12% of images. Reproducible (seed logged).
    best = None
    for seed in range(C.SPLIT_SEEDS):
        sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        fold = np.zeros(len(mg), int)
        for k, (_, te) in enumerate(sgk.split(mg, mg.label, mg.patient_id)): fold[te] = k
        sp = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
        fr = pd.Series(sp).value_counts(normalize=True)
        if not (0.08 <= fr["test"] <= 0.12 and 0.08 <= fr["val"] <= 0.12): continue
        chi = chi2_contingency(pd.crosstab(sp, mg.label.values))[0]
        if best is None or chi < best[0]: best = (chi, seed, sp)
    assert best is not None, "STOP: no seed gave 8-12% val/test"
    mg["split"] = best[2]; log(f"STEP 3  chose split seed {best[1]} (label chi-square {best[0]:.3f})")
    summary_update(split_seed=int(best[1]))
    mg.to_csv(SPLIT_CSV, index=False)
assert mg.groupby("patient_id").split.nunique().max() == 1, "LEAKAGE: a patient is in more than one split"
ct = pd.crosstab(mg.split, mg.label).loc[["train", "val", "test"]]
chi2, pval, _, _ = chi2_contingency(ct)
log("STEP 3  split (images):\n" + ct.to_string())
log("  patients per split:", mg.groupby("split").patient_id.nunique().to_dict())
log(f"  label homogeneity across splits: chi2={chi2:.3f}, p={pval:.3f} | patient overlap between splits: 0")
summary_update(split_images=ct.to_dict(), split_groups=mg.groupby("split").patient_id.nunique().to_dict(),
               split_chi2=chi2, split_p=pval, n_images=len(mg), n_patients=int(mg.patient_id.nunique()))
for s in ["train", "val", "test"]:
    mg[mg.split == s].to_csv(f"{C.SPLITS}/{s}_split.csv", index=False)

_ct = pd.crosstab(mg.split, mg.label); _fr = mg.split.value_counts(normalize=True)
_ben = (_ct["benign"] / _ct.sum(axis=1)); _p = chi2_contingency(_ct)[1]
_blank = int((np.asarray(U8).reshape(len(mg), -1).max(1) == 0).sum())
checks = [
    ("All image files found and readable", missing == 0 and n_bad == 0, f"missing {missing}, unreadable {n_bad}"),
    ("No blank images after preprocessing", _blank == 0, f"{_blank} blank"),
    ("No patient in two splits", mg.groupby("patient_id").split.nunique().max() == 1, "0 overlaps"),
    ("Val and test each 8-12% of images", 0.08 <= _fr["val"] <= 0.12 and 0.08 <= _fr["test"] <= 0.12,
     f"val {_fr['val']:.1%}, test {_fr['test']:.1%}"),
    ("Benign share similar in all splits (+-3%)", (_ben.max() - _ben.min()) <= 0.03,
     " / ".join(f"{k} {v:.1%}" for k, v in _ben.items())),
    ("Label chi-square p > 0.05", _p > 0.05, f"p = {_p:.3f}"),
]
log("=" * 70); log("EARLY CHECK - is the run on the right track?")
for name, ok_, val in checks: log(f"  [{'PASS' if ok_ else 'FAIL'}] {name}: {val}")
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for r_, lbl in enumerate(["benign", "malignant"]):
    for a, k in zip(ax[r_], mg.index[(mg.label == lbl) & (mg.split == "train")][:8]):
        a.imshow(U8[k], cmap="gray"); a.set_title(lbl, fontsize=8); a.axis("off")
plt.tight_layout(); plt.savefig(f"{C.GROUPS}/sample_inputs.png", dpi=100); plt.show()
if all(ok_ for _, ok_, _ in checks):
    log("  >>> GO: data and split are correct. Training starts now. Safe to leave it.")
else:
    log("  >>> NO-GO: stop here and send this block to Claude. Nothing will be trained on a wrong split.")
    raise SystemExit("NO-GO - see the early check above")
log("=" * 70)

# %% [markdown]
# # MG1 - Mammography preprocessing (CBIS-DDSM) -> Splits/Preprocessing/MGPreprocessing1
# Input : Splits/splits1/train_split1.csv, val_split1.csv, test_split1.csv  (mammography rows only)
#         datasets/mammography/csv (CBIS case descriptions + dicom_info) and datasets/mammography/jpeg
# Output: Splits/Preprocessing/MGPreprocessing1/  (NEW folder - MGPreprocessing is not touched)
#         train_split1.csv, val_split1.csv, test_split1.csv   (step 1: mammography-only sets, same columns)
#         train/images, val/images, test/images   one PNG per image: {split}_{index:06d}_{label}.png (448x448, 8-bit)
#         train_split1_processed.csv, val_split1_processed.csv, test_split1_processed.csv
#             = same columns as *_split1.csv + processed_path
#         qc_report.csv (crop source per image), preprocessing_log.txt, figures/ (pipeline steps, samples)
# Steps per image:
#   1. Context crop from the FULL mammogram around the ROI mask (+25% margin each side, min 256 px),
#      with strict image/mask checks (binary mask, same aspect ratio within 1% - uniformly scaled masks are rescaled,
#      lesion box inside image). If the mask box disagrees with the provided ROI crop, the official ROI crop is
#      re-located in the full mammogram by normalised template matching (scale 1.0 only). If that also fails ->
#      provided CBIS cropped ROI is used and the reason is logged.
#   2. Median filter (k = 3)       3. CLAHE (clip 2.0, grid 8x8)
#   4. Pad to square with zeros    5. Resize to 512    6. Centre-crop 448
#   ImageNet mean/std normalisation is applied at load time in the training notebook (not stored).
# CPU is enough. About 10-15 minutes (reads 1,592 full mammograms from Drive).

# %% 0. Settings
import os, datetime, numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
drive.mount("/content/drive")

SPLIT1   = "/content/drive/MyDrive/Splits/splits1"
CBIS_CSV = "/content/drive/MyDrive/datasets/mammography/csv"
CBIS_JPG = "/content/drive/MyDrive/datasets/mammography/jpeg"
OUT      = "/content/drive/MyDrive/Splits/Preprocessing/MGPreprocessing1"
MARGIN, MIN_SIDE = 0.25, 256
MEDIAN_K, CLAHE_CLIP, CLAHE_GRID = 3, 2.0, 8
RESIZE, CROP = 512, 448
for d in [OUT, f"{OUT}/figures"] + [f"{OUT}/{s}/images" for s in ["train", "val", "test"]]:
    os.makedirs(d, exist_ok=True)
LOG = f"{OUT}/preprocessing_log.txt"
def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(line)
    open(LOG, "a").write(line + "\n")
log("=" * 70); log("MG1 preprocessing (CBIS-DDSM) ->", OUT)

# %% 1. STEP 1 - separate the three sets (mammography only) + locate full image and mask of every ROI
parts = []
for s in ["train", "val", "test"]:
    d = pd.read_csv(f"{SPLIT1}/{s}_split1.csv"); d["split"] = s; parts.append(d)
df = pd.concat(parts, ignore_index=True)
split_cols = [c for c in parts[0].columns if c != "split"]           # the original split1 columns
df = df[df.modality == "mammography"].reset_index(drop=True)
df["patient_id"] = df.patient_id.astype(str)
assert df.groupby("patient_id").split.nunique().max() == 1, "LEAKAGE: patient in two splits"
# STEP 1 output: the three mammography-only sets (same columns as *_split1.csv)
for s in ["train", "val", "test"]:
    df[df.split == s][split_cols].to_csv(f"{OUT}/{s}_split1.csv", index=False)
log("saved mammography-only sets: train_split1.csv, val_split1.csv, test_split1.csv in", OUT)
log("mammography images per split:", pd.crosstab(df.split, df.label).to_dict())
log("patients per split:", df.groupby("patient_id").patient_id.nunique().to_dict() if False else df.groupby("split").patient_id.nunique().to_dict())
log("patients with both benign and malignant lesions (kept together in one split):",
    int((df.groupby("patient_id").label.nunique() > 1).sum()))

cs = pd.concat([pd.read_csv(f"{CBIS_CSV}/mass_case_description_{s}_set.csv") for s in ["train", "test"]], ignore_index=True)
ser = lambda col: cs[col].str.strip().str.split("/").str[2]
di = pd.read_csv(f"{CBIS_CSV}/dicom_info.csv")
di["series"] = di.image_path.str.split("/").str[2]
di["local"] = di.image_path.str.replace(r"^CBIS-DDSM/jpeg", CBIS_JPG, regex=True)
di["px"] = di.Rows * di.Columns
crop_m = di[di.SeriesDescription == "cropped images"].drop_duplicates("series").set_index("series").local
unk_s = di[di.SeriesDescription.isna()].sort_values("px").drop_duplicates("series").set_index("series").local
full_m = di[di.SeriesDescription == "full mammogram images"].drop_duplicates("series").set_index("series").local
full_any = di.sort_values("px", ascending=False).drop_duplicates("series").set_index("series").local
mask_m = di[di.SeriesDescription == "ROI mask images"].drop_duplicates("series").set_index("series").local
unk_l = di[di.SeriesDescription.isna()].sort_values("px", ascending=False).drop_duplicates("series").set_index("series").local
cs["crop_local"] = ser("cropped image file path").map(crop_m).fillna(ser("cropped image file path").map(unk_s))
cs["full_local"] = ser("image file path").map(full_m).fillna(ser("image file path").map(full_any))
cs["mask_local"] = ser("ROI mask file path").map(mask_m).fillna(ser("ROI mask file path").map(unk_l))
log(f"path parsing: crop series mapped {cs.crop_local.notna().sum()}/{len(cs)}, full {cs.full_local.notna().sum()}/{len(cs)}, "
    f"mask {cs.mask_local.notna().sum()}/{len(cs)}")
lk = cs.drop_duplicates("crop_local").set_index("crop_local")
df["full_path"] = df.path.map(lk.full_local); df["mask_path"] = df.path.map(lk.mask_local)
log(f"full image located: {df.full_path.notna().sum()}/{len(df)} | mask located: {df.mask_path.notna().sum()}/{len(df)}")

# %% 2. STEP 2 - preprocess every image (context crop with strict checks -> median -> CLAHE -> pad -> 512 -> centre 448)
MIN_AGREE, MIN_TEMPLATE = 0.3, 0.6

def locate_by_template(full, roi, f=4):
    """Find CBIS's official ROI crop inside the full mammogram (normalised template matching on a 1/f image,
    scale 1.0 only - the ROI crop is always at full-image scale in CBIS).
    Returns (score, (y0, y1, x0, x1)) in full-image pixels."""
    small = cv2.resize(full, (full.shape[1] // f, full.shape[0] // f), interpolation=cv2.INTER_AREA)
    th, tw = int(roi.shape[0] / f), int(roi.shape[1] / f)
    if th < 8 or tw < 8 or th >= small.shape[0] or tw >= small.shape[1]:
        return -1.0, None
    r = cv2.matchTemplate(small, cv2.resize(roi, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return float(mx), (loc[1] * f, loc[1] * f + th * f - 1, loc[0] * f, loc[0] * f + tw * f - 1)

def context_crop(i):
    """Returns (crop, reason, info). crop is None when a check fails; reason says why. No auto-swapping:
    a wrong image/mask pairing is logged in qc_report.csv and the provided ROI crop is used instead."""
    fp, mp = df.full_path[i], df.mask_path[i]
    info = {}
    if not (isinstance(fp, str) and isinstance(mp, str)): return None, "full/mask path not found", info
    full = cv2.imread(fp, cv2.IMREAD_GRAYSCALE); mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
    if full is None or mask is None: return None, "full/mask unreadable", info
    # masks are JPEG in the Kaggle copy -> nearly (not exactly) binary: count pixels near 0 or near 255
    info["mask_binary_frac"] = round(float(((mask < 30) | (mask > 225)).mean()), 4)
    if info["mask_binary_frac"] < 0.98: return None, "mask not binary (possible image/mask mix-up)", info
    rh, rw = mask.shape[0] / full.shape[0], mask.shape[1] / full.shape[1]
    info["mask_scale"] = round((rh + rw) / 2, 4)
    # Some Kaggle masks are stored at a lower resolution but with the SAME aspect ratio (uniformly scaled,
    # e.g. 4686x2990 vs 5386x3436 = 0.870 in both directions): rescaling them is exact. A different aspect
    # ratio means the mask does not belong to this image -> fall back.
    if abs(rh - rw) > 0.01: return None, f"mask/image aspect mismatch {mask.shape} vs {full.shape}", info
    if mask.shape != full.shape:
        mask = cv2.resize(mask, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(mask > 127)
    if len(ys) == 0: return None, "empty mask", info
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    if (y1 - y0) * (x1 - x0) > 0.9 * full.size: return None, "mask covers whole image", info
    # independent check that the mask belongs to this image: the provided CBIS ROI crop should look like the
    # region of the full image under the mask box (normalised correlation, 1 = identical)
    roi = cv2.imread(df.path[i], cv2.IMREAD_GRAYSCALE)
    if roi is not None and (y1 - y0) > 4 and (x1 - x0) > 4:
        # compare at 64x64 after light blur -> tolerant to the few-pixel offset of a rescaled mask
        reg = cv2.GaussianBlur(cv2.resize(full[y0:y1 + 1, x0:x1 + 1], (64, 64), interpolation=cv2.INTER_AREA), (0, 0), 1).astype(np.float32)
        rr = cv2.GaussianBlur(cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA), (0, 0), 1).astype(np.float32)
        a_, b_ = reg - reg.mean(), rr - rr.mean()
        info["roi_match_corr"] = round(float((a_ * b_).sum() / (np.sqrt((a_**2).sum() * (b_**2).sum()) + 1e-8)), 3)
        if info["roi_match_corr"] < MIN_AGREE:
            # the mask box does not show this row's lesion -> locate the official ROI crop in the full image instead
            info["mask_box_rejected"] = f"{y0},{y1},{x0},{x1}"
            score, box = locate_by_template(full, roi)
            info["template_score"] = round(score, 3)
            if box is None or score < MIN_TEMPLATE:
                return None, f"mask box disagrees with provided ROI crop (corr {info['roi_match_corr']}) and template match weak ({score:.2f})", info
            y0, y1, x0, x1 = [int(v) for v in box]; info["located_by"] = "template match of official ROI crop"
    side = max(int(max(y1 - y0, x1 - x0) * (1 + 2 * MARGIN)), MIN_SIDE)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2; t, l = cy - side // 2, cx - side // 2
    info.update(lesion_y0=y0, lesion_y1=y1, lesion_x0=x0, lesion_x1=x1, crop_top=t, crop_left=l, crop_side=side,
                image_h=full.shape[0], image_w=full.shape[1],
                lesion_frac_of_crop=round(max(y1 - y0, x1 - x0) / side, 3))
    # NOTE: for mask-box rows, "lesion_frac_of_crop" = annotated lesion / crop side (<= 0.667 by construction:
    # side >= 1.5 x box, so each box edge is >= 16.7% of the side inside the crop; the 512->448 centre crop
    # removes 6.25% per side -> the annotated lesion can never be clipped). For template-located rows the box is
    # the official ROI crop (lesion + margin), so the ratio is "ROI crop / crop side" - still a valid bound.
    fullp = cv2.copyMakeBorder(full, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    return fullp[t + side:t + 2 * side, l + side:l + 2 * side], "context", info

def steps(g, centre_crop=True):
    """median -> CLAHE -> pad to square -> resize 512 -> centre-crop 448; returns all stages.
    centre_crop=False (used for the tight provided ROI crops, where the lesion fills the image): resize straight to 448."""
    a = cv2.medianBlur(g, MEDIAN_K)
    b = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_GRID, CLAHE_GRID)).apply(a)
    h, w = b.shape; s = max(h, w)
    c = cv2.copyMakeBorder(b, (s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2, cv2.BORDER_CONSTANT, value=0)
    if not centre_crop:
        r = cv2.resize(c, (CROP, CROP), interpolation=cv2.INTER_AREA); return a, b, c, r, r
    r = cv2.resize(c, (RESIZE, RESIZE), interpolation=cv2.INTER_AREA)
    o = (RESIZE - CROP) // 2
    return a, b, c, r, r[o:o + CROP, o:o + CROP]

qc = [("FAILED", "not processed", {})] * len(df); out = [None] * len(df); maxpx = [0] * len(df)
def work(i):
    try:
        g, why, info = context_crop(i)
        if g is None:
            g = cv2.imread(df.path[i], cv2.IMREAD_GRAYSCALE); src = "provided ROI crop"
            if g is None: qc[i] = ("FAILED", why + " + ROI crop unreadable", info); return
        else: src = "context crop"
        img = steps(g, centre_crop=(src == "context crop"))[-1]
        f = f"{OUT}/{df.split[i]}/images/{df.split[i]}_{i:06d}_{df.label[i]}.png"
        cv2.imwrite(f, img); out[i] = f; maxpx[i] = int(img.max())
        qc[i] = (src, why if src != "context crop" else "", info)
    except Exception as e:                                   # one bad file must not stop the run
        qc[i] = ("FAILED", f"error: {e!r}", {})
with ThreadPoolExecutor(16) as ex:
    list(tqdm(ex.map(work, range(len(df))), total=len(df), desc="preprocess"))
df["processed_path"] = out; df["crop_source"] = [q[0] for q in qc]; df["qc_note"] = [q[1] for q in qc]
df["max_pixel"] = maxpx
qc_info = pd.DataFrame([q[2] for q in qc]); qc_info.index = df.index
assert len(qc_info) == len(df) and (qc_info.index == df.index).all(), "QC table misaligned"
pd.concat([df[["patient_id", "path", "full_path", "mask_path", "split", "label", "crop_source", "qc_note",
               "max_pixel", "processed_path"]], qc_info], axis=1).to_csv(f"{OUT}/qc_report.csv", index=False)

# low-agreement rows derived from qc_info (no shared dict written from threads)
low_regions = {}
if "mask_box_rejected" in qc_info:
    for i, v in qc_info.mask_box_rejected.dropna().items():
        low_regions[int(i)] = tuple(int(x) for x in str(v).split(","))

if "mask_binary_frac" in qc_info:
    log("mask binary fraction (near 0/255):", qc_info.mask_binary_frac.describe()[["min", "25%", "50%"]].round(4).to_dict())
resc = pd.Series(False, index=df.index)                  # default; overwritten below if mask_scale exists
if "mask_scale" in qc_info:
    resc = (qc_info.mask_scale.round(2) != 1.0) & (df.crop_source == "context crop")
    log(f"masks stored at lower resolution and rescaled (same aspect ratio): {int(resc.sum())} (expected ~78)")
if "roi_match_corr" in qc_info:
    rc = qc_info.roi_match_corr
    log(f"ROI agreement (provided CBIS crop vs image under mask box, 1 = identical): median normal masks "
        f"{rc[~resc].median():.3f} | median rescaled masks {rc[resc].median() if resc.any() else float('nan'):.3f} | "
        f"images below 0.3: {int((rc < 0.3).sum())}")
    low = df[(rc < 0.3)].index
    if len(low): log("  low-agreement rows (inspect in qc_report.csv):", list(low[:20]))
if "lesion_frac_of_crop" in qc_info:
    log(f"lesion box / crop side: max {qc_info.lesion_frac_of_crop.max():.3f} (by construction <= 0.667; each lesion "
        f"edge is >= 16.7% inside the crop, the centre crop removes {(1-CROP/RESIZE)/2:.2%} per side -> no clipping)")
log("crop source:", df.crop_source.value_counts().to_dict())
if (df.crop_source != "context crop").any(): log("fallback reasons:", df[df.crop_source != "context crop"].qc_note.value_counts().to_dict())

# %% 3. STEP 3 - add processed_path column, save CSVs, run checks
ok = df.processed_path.notna()
for s in ["train", "val", "test"]:
    df[(df.split == s) & ok][split_cols + ["processed_path"]].to_csv(f"{OUT}/{s}_split1_processed.csv", index=False)
blank = int(((df.max_pixel == 0) & ok).sum())
checks = [("All images processed", ok.all(), f"{ok.sum()}/{len(df)}"),
          ("Context crop used for >= 90%", (df.crop_source == "context crop").mean() >= 0.9,
           f"{(df.crop_source == 'context crop').mean():.1%}"),
          ("No blank images", blank == 0, f"{blank} blank"),
          ("No patient in two splits", df.groupby("patient_id").split.nunique().max() == 1, "0 overlaps")]
_n_low = len(low_regions)
_n_tpl = int(qc_info.located_by.notna().sum()) if "located_by" in qc_info else 0
log(f"mask/ROI disagreements: {_n_low} | re-located by template matching: {_n_tpl} | "
    f"used official ROI crop instead: {_n_low - _n_tpl}")
checks.append(("Mask/ROI disagreements resolved (template match or official crop)", _n_low <= 0.01 * len(df),
               f"{_n_low} images ({_n_low/len(df):.2%}), {_n_tpl} re-located"))
log("CHECKS:")
for n_, ok_, v in checks: log(f"  [{'PASS' if ok_ else 'FAIL'}] {n_}: {v}")
log(">>> GO - run MG1_Training next" if all(c[1] for c in checks) else ">>> NO-GO - send this log to Claude")

# %% 4. Figures: pipeline steps (1 benign, 1 malignant) and a sample grid
fig_rows = [(lbl, df.index[(df.label == lbl) & (df.crop_source == "context crop") & (df.split == "train")][0]) for lbl in ["benign", "malignant"]]
if resc.any():
    fig_rows.append(("rescaled-mask example", df.index[resc][0]))
if "located_by" in qc_info and qc_info.located_by.notna().any():
    fig_rows.append(("template-located example", df.index[qc_info.located_by.notna()][0]))
for lbl, i in fig_rows:
    g, _, _ = context_crop(i); a, b, c, r, o = steps(g)
    saved = cv2.imread(df.processed_path[i], cv2.IMREAD_GRAYSCALE)          # read back the file written to disk
    log(f"  figure check ({lbl}): saved PNG identical to pipeline output: {bool(np.array_equal(saved, o))}")
    fig, ax = plt.subplots(1, 7, figsize=(24, 4))
    for x_, (im, t_) in zip(ax, [(g, "Context crop"), (a, "Median k=3"), (b, "CLAHE clip 2.0"), (c, "Pad to square"),
                                 (r, f"Resize {RESIZE}"), (o, f"Centre crop {CROP}"), (saved, "Saved file (read back)")]):
        x_.imshow(im, cmap="gray"); x_.set_title(t_, fontsize=11, fontweight="bold"); x_.axis("off")
    plt.suptitle(f"Mammography preprocessing pipeline - {lbl} ({df.label[i]}, row {i})", fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/pipeline_{lbl.split()[0]}.png", dpi=200, bbox_inches="tight"); plt.show()
fig, ax = plt.subplots(2, 6, figsize=(18, 6.5))
for r_, lbl in enumerate(["benign", "malignant"]):
    for x_, p in zip(ax[r_], df[(df.label == lbl) & (df.split == "train")].processed_path.head(6)):
        x_.imshow(cv2.imread(p, cv2.IMREAD_GRAYSCALE), cmap="gray"); x_.set_title(lbl); x_.axis("off")
plt.suptitle("Preprocessed CBIS-DDSM mass images (top benign, bottom malignant)"); plt.tight_layout()
plt.savefig(f"{OUT}/figures/sample_grid.png", dpi=200, bbox_inches="tight"); plt.show()
if low_regions:
    rows = list(low_regions)[:8]
    fig, ax = plt.subplots(len(rows), 3, figsize=(10, 3.2 * len(rows)), squeeze=False)
    for k, i in enumerate(rows):
        y0, y1, x0, x1 = low_regions[i]
        full = cv2.imread(df.full_path[i], cv2.IMREAD_GRAYSCALE)
        ax[k, 0].imshow(full[max(0, y0):y1 + 1, max(0, x0):x1 + 1], cmap="gray"); ax[k, 0].set_title(f"row {i}: under REJECTED mask box", fontsize=8)
        ax[k, 1].imshow(cv2.imread(df.path[i], cv2.IMREAD_GRAYSCALE), cmap="gray"); ax[k, 1].set_title("CBIS provided ROI crop", fontsize=8)
        how = "context crop at template match" if df.crop_source[i] == "context crop" else "official ROI crop"
        ax[k, 2].imshow(cv2.imread(df.processed_path[i], cv2.IMREAD_GRAYSCALE), cmap="gray"); ax[k, 2].set_title(f"saved ({how})", fontsize=8)
        for a in ax[k]: a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/mask_disagreement_cases.png", dpi=120); plt.show()
    log("mask/ROI disagreement cases (patient, label, split):",
        df.loc[rows, ["patient_id", "label", "split"]].apply(tuple, axis=1).tolist())
log("saved:", sorted(os.listdir(OUT)))





# ====================================================================================================
# 6. MAMMOGRAPHY - CDD-CESM added to TRAINING only; DenseNet-121 ensemble training (3 seeds)
# ====================================================================================================

import os, glob, shutil, zipfile, datetime, urllib.request, pandas as pd
from google.colab import drive
drive.mount("/content/drive")

INCLUDE = "mass"                                           # "mass" (recommended) or "all"
OLD  = "/content/drive/MyDrive/Splits/splits1"             # original split - read only
NEW  = "/content/drive/MyDrive/Splits/splits1_v3"          # new copy (v3)
CESM = "/content/drive/MyDrive/datasets/mammography3"       # images + annotation files
ANN_OLD = "/content/drive/MyDrive/datasets/CDD-CESM"        # annotation files already downloaded here
os.makedirs(NEW, exist_ok=True)
LOG = f"{NEW}/split1_v3_log.txt"
def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(line)
    open(LOG, "a").write(line + "\n")
log("=" * 70); log("v3: CDD-CESM -> training split only | INCLUDE =", INCLUDE)

# 1. annotation files (downloaded from TCIA if not already in Drive)
TCIA = "https://www.cancerimagingarchive.net/wp-content/uploads/"
for f in ["Radiology-manual-annotations.xlsx", "Radiology_hand_drawn_segmentations_v2.csv"]:
    if not os.path.exists(f"{CESM}/{f}"):
        if os.path.exists(f"{ANN_OLD}/{f}"): shutil.copy(f"{ANN_OLD}/{f}", f"{CESM}/{f}"); log("copied", f, "from", ANN_OLD)
        else: urllib.request.urlretrieve(TCIA + f, f"{CESM}/{f}"); log("downloaded", f)

# 2. images: unzip if only a zip was uploaded, then index every low-energy JPG by its name
if not glob.glob(f"{CESM}/**/*_DM_*.jpg", recursive=True):
    for z in glob.glob(f"{CESM}/*.zip"):
        if "report" not in z.lower():
            log("unzipping", os.path.basename(z)); zipfile.ZipFile(z).extractall(CESM)
imgs = {os.path.splitext(os.path.basename(p))[0].strip(): p
        for p in glob.glob(f"{CESM}/**/*_DM_*.jpg", recursive=True)}
assert imgs, f"No low-energy images (*_DM_*.jpg) found under {CESM} - wait for the upload to finish"
log(f"low-energy images found in Drive: {len(imgs)} (expected 1,003)")

# 3. labels from the manual annotations, outlines from the segmentation CSV
xl = pd.ExcelFile(f"{CESM}/Radiology-manual-annotations.xlsx")
ann = pd.read_excel(xl, "all")
ann["Image_name"] = ann.Image_name.astype(str).str.strip()
ann["label"] = ann["Pathology Classification/ Follow up"].astype(str).str.strip().str.lower()
ann = ann[(ann.Type.astype(str).str.strip() == "DM") & ann.label.isin(["benign", "malignant"])]
if INCLUDE == "mass":
    mass = pd.read_excel(xl, "mass_description")
    ann = ann[ann.Image_name.isin(set(mass.Image_name.astype(str).str.strip()))]
seg = pd.read_csv(f"{CESM}/Radiology_hand_drawn_segmentations_v2.csv")
seg_names = set(seg["#filename"].astype(str).str.strip().str.replace(".jpg", "", regex=False))
n0 = len(ann); ann = ann[ann.Image_name.isin(seg_names)]
log(f"benign/malignant low-energy images ({INCLUDE}): {n0} | with radiologist outline: {len(ann)}")
ann["path"] = ann.Image_name.map(imgs)
miss = ann.path.isna().sum()
log(f"matched to an image file in Drive: {len(ann) - miss} | missing: {miss}")
assert miss <= 0.02 * len(ann), f"{miss} annotated images not found in Drive - check the upload"
ann = ann.dropna(subset=["path"]).drop_duplicates("Image_name").reset_index(drop=True)

# 4. rows in the SAME columns as train_split1.csv
train = pd.read_csv(f"{OLD}/train_split1.csv")
cols = list(train.columns)
add = pd.DataFrame({
    "patient_id": "CESM_P" + ann.Patient_ID.astype(int).astype(str),     # prefix: cannot collide with CBIS ids
    "path": ann.path,
    "modality": "mammography",
    "label": ann.label,
    "source_file": "CDD-CESM low-energy (TCIA 10.7937/29kw-ae92; Radiology-manual-annotations.xlsx)",
})
add["modality_label"] = add.modality + "_" + add.label
for c in cols:                                         # any other column of the split gets a sensible value
    if c not in add: add[c] = ""
add = add[cols]

# 5. checks: no CESM patient or file in val/test, no duplicate paths
val, test = pd.read_csv(f"{OLD}/val_split1.csv"), pd.read_csv(f"{OLD}/test_split1.csv")
assert not (set(add.patient_id) & (set(val.patient_id.astype(str)) | set(test.patient_id.astype(str)))), "patient overlap"
assert not set(add.path) & (set(train.path) | set(val.path) | set(test.path)), "duplicate image path"
new_train = pd.concat([train, add], ignore_index=True)
assert new_train.path.is_unique

# 6. save the copy
new_train.to_csv(f"{NEW}/train_split1_v3.csv", index=False)
for s_ in ["val", "test"]: shutil.copy(f"{OLD}/{s_}_split1.csv", f"{NEW}/{s_}_split1_v3.csv")
meta = pd.read_csv(f"{OLD}/split_metadata1.csv", index_col=0).iloc[:, 0]
meta["cesm_added_to"] = "train only"; meta["cesm_include"] = INCLUDE
meta["cesm_train_images"] = len(add); meta["cesm_train_patients"] = add.patient_id.nunique()
meta["cesm_train_benign"] = int((add.label == "benign").sum()); meta["cesm_train_malignant"] = int((add.label == "malignant").sum())
meta["train_images"] = len(new_train)
meta.to_csv(f"{NEW}/split_metadata1_v3.csv")
cat = pd.DataFrame({
    "patient_id": add.patient_id, "path": add.path, "modality": "mammography", "label": add.label,
    "original_filename": ann.Image_name + ".jpg", "file_size_bytes": [os.path.getsize(p) for p in ann.path],
    "dataset_source": "CDD-CESM (TCIA)", "folder": [os.path.dirname(p) for p in ann.path],
    "view": ann.View.astype(str).str.strip(), "side": ann.Side.astype(str).str.strip()})
cat.to_excel(f"{NEW}/cesm_catalog_v3.xlsx", index=False)

mg = new_train[new_train.modality == "mammography"]
log("training mammography after adding CESM:", mg.label.value_counts().to_dict(),
    "| CBIS:", int((~mg.patient_id.astype(str).str.startswith("CESM_")).sum()), "| CESM:", len(add),
    f"({add.patient_id.nunique()} patients)")
log("val / test unchanged:", len(val), "/", len(test), "rows | saved to", NEW, ":", sorted(os.listdir(NEW)))

import os, json, time, math, pickle, random, warnings, datetime
warnings.filterwarnings("ignore")
from google.colab import drive
drive.mount("/content/drive")
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.optim as optim
import torchvision.transforms.functional as TF
import matplotlib
matplotlib.use("Agg") if os.environ.get("HEADLESS") else None
import matplotlib.pyplot as plt, seaborn as sns
from scipy.ndimage import gaussian_filter1d
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, confusion_matrix,
                             precision_score, roc_curve)
from scipy.stats import norm, beta

BASE = "/content/drive/MyDrive/Splits/Preprocessing/MGPreprocessing1"

class C:
    MODEL = f"{BASE}/models_v3cesm"; RES = f"{BASE}/results_v3cesm"
    FEAT  = f"{BASE}/features_v3cesm"; FIG = f"{BASE}/modelfigures_v3cesm"
    IMG = 448; SEED = 42; BATCH = 8; ACCUM = 2
    LR = 1e-4; WD = 1e-4; LABEL_SMOOTH = 0.1
    EPOCHS = 30 if torch.cuda.is_available() else 20
    WARMUP = 2; MIN_EPOCHS = 20 if torch.cuda.is_available() else 12
    PATIENCE = 8; USE_CLASS_WEIGHTS = False
    N_MODELS = 3 if torch.cuda.is_available() else 1
    TTA = True; ROT = 10; TTA_ROT = 5
    WORKERS = 2; AMP = True; BOOT_B = 1000
    MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- NEW: plotting / logging controls (do not affect metrics) ----
    LOG_EVERY = 20            # log train loss/acc every N batches (for a dense smooth curve)
    SMOOTH_SIGMA = 1.0        # Gaussian sigma (in epochs) applied to VAL curves *for the plot only*
    EMA_ALPHA = 0.3           # EMA weight for optional dashed trend line (plot only); 0 disables

    # ---- NEW: training-smoothing flags (off = current results preserved) ----
    SMOOTH_TRAIN = False      # if True -> LR=5e-5, WD=5e-4, drop_rate=0.2, WARMUP=3, EPOCHS=40
    USE_EMA = False           # if True -> validate with EMA weights and deploy EMA checkpoint

BLACK_NORM = [-m_ / s_ for m_, s_ in zip(C.MEAN, C.STD)]
for d in [C.MODEL, C.RES, C.FEAT, C.FIG]:
    os.makedirs(d, exist_ok=True)

# --- Apply optional training-smoothing overrides *before* computing CFG_SIG ---
if C.SMOOTH_TRAIN:
    C.LR       = 5e-5
    C.WD       = 5e-4
    C.WARMUP   = 3
    C.EPOCHS   = 40 if torch.cuda.is_available() else 25
    C.MIN_EPOCHS = 25 if torch.cuda.is_available() else 15

LOG_FILE     = f"{BASE}/training_log_v3cesm.txt"
SUMMARY_FILE = f"{C.RES}/summary.json"

CFG_SIG = json.dumps({k: getattr(C, k) for k in
    ["IMG","SEED","BATCH","ACCUM","LR","WD","LABEL_SMOOTH","EPOCHS","WARMUP",
     "MIN_EPOCHS","PATIENCE","USE_CLASS_WEIGHTS","ROT","MEAN","STD"]}, sort_keys=True)

def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(line); open(LOG_FILE, "a").write(line + "\n")

def summary_update(**kw):
    S = json.load(open(SUMMARY_FILE)) if os.path.exists(SUMMARY_FILE) else {}
    S.update(kw); json.dump(S, open(SUMMARY_FILE, "w"), indent=2, default=float)

def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

log("=" * 70)
log("MG1 training v3 (CBIS + CESM train) | device", C.device, "| models", C.N_MODELS, "| image", C.IMG,
    "| SMOOTH_TRAIN", C.SMOOTH_TRAIN, "| USE_EMA", C.USE_EMA)

# %% 1a. Crop the CDD-CESM training images (same steps as MG1_Preprocessing) - cached, runs once
import ast
SPLIT_V3 = "/content/drive/MyDrive/Splits/splits1_v3"
CESM_DIR = "/content/drive/MyDrive/datasets/mammography3"
CESM_OUT = f"{BASE}/train_v3_cesm/images"; os.makedirs(CESM_OUT, exist_ok=True)
MARGIN, MIN_SIDE, RESIZE = 0.25, 256, 512
tv3 = pd.read_csv(f"{SPLIT_V3}/train_split1_v3.csv")
ces = tv3[tv3.patient_id.astype(str).str.startswith("CESM_")].reset_index(drop=True)
seg = pd.read_csv(f"{CESM_DIR}/Radiology_hand_drawn_segmentations_v2.csv")
seg["name"] = seg["#filename"].astype(str).str.strip().str.replace(".jpg", "", regex=False)
def region_mask(shape, attrs):
    m = np.zeros(shape, np.uint8); a = json.loads(attrs) if isinstance(attrs, str) else {}
    n = a.get("name")
    if n in ("polygon", "polyline"):
        pts = np.array(list(zip(a["all_points_x"], a["all_points_y"])), np.int32)
        if len(pts) >= 3: cv2.fillPoly(m, [pts], 1)
    elif n == "ellipse":
        cv2.ellipse(m, (int(a["cx"]), int(a["cy"])), (int(a["rx"]), int(a["ry"])), float(np.degrees(a.get("theta", 0))), 0, 360, 1, -1)
    elif n == "circle":
        cv2.circle(m, (int(a["cx"]), int(a["cy"])), int(a["r"]), 1, -1)
    elif n == "rect":
        cv2.rectangle(m, (int(a["x"]), int(a["y"])), (int(a["x"] + a["width"]), int(a["y"] + a["height"])), 1, -1)
    elif n == "point":
        cv2.circle(m, (int(a["cx"]), int(a["cy"])), 30, 1, -1)
    return m
def cesm_crop(path, name):
    full = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if full is None: return None, "unreadable"
    m = np.zeros(full.shape, np.uint8)
    for att in seg.loc[seg.name == name, "region_shape_attributes"]:
        m |= region_mask(full.shape, att)
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return None, "no outline inside the image"
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    side = max(int(max(y1 - y0, x1 - x0) * (1 + 2 * MARGIN)), MIN_SIDE)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2; t, l = cy - side // 2, cx - side // 2
    fp = cv2.copyMakeBorder(full, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    g = fp[t + side:t + 2 * side, l + side:l + 2 * side]
    a = cv2.medianBlur(g, 3)
    b = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(a)
    h, w = b.shape; sq = max(h, w)
    c = cv2.copyMakeBorder(b, (sq - h) // 2, sq - h - (sq - h) // 2, (sq - w) // 2, sq - w - (sq - w) // 2, cv2.BORDER_CONSTANT, value=0)
    r = cv2.resize(c, (RESIZE, RESIZE), interpolation=cv2.INTER_AREA); o = (RESIZE - C.IMG) // 2
    return r[o:o + C.IMG, o:o + C.IMG], "context crop"
cp_, notes = [], []
for i in tqdm(range(len(ces)), desc="crop CESM"):
    name = os.path.splitext(os.path.basename(ces.path[i]))[0]
    f = f"{CESM_OUT}/train_cesm_{i:04d}_{name}_{ces.label[i]}.png"
    if os.path.exists(f): cp_.append(f); notes.append("cached"); continue
    img, why = cesm_crop(ces.path[i], name)
    if img is None: cp_.append(None); notes.append(why); continue
    cv2.imwrite(f, img); cp_.append(f); notes.append(why)
ces["processed_path"] = cp_
log("CESM crops:", pd.Series(notes).value_counts().to_dict())
ces = ces.dropna(subset=["processed_path"])
assert len(ces) >= 0.98 * len(tv3[tv3.patient_id.astype(str).str.startswith("CESM_")]), "too many CESM images failed - send the log to Claude"
ces.to_csv(f"{BASE}/train_v3_cesm_processed.csv", index=False)

# %% 1. Load processed CSVs (CBIS train + CESM train | CBIS val | CBIS test), read all PNGs into memory, early checks
dfs = {s: pd.read_csv(f"{BASE}/{s}_split1_processed.csv") for s in ["train", "val", "test"]}
dfs["train"] = pd.concat([dfs["train"], ces[dfs["train"].columns]], ignore_index=True)
log(f"training images: CBIS {int((~dfs['train'].patient_id.astype(str).str.startswith('CESM_')).sum())} + "
    f"CESM {int(dfs['train'].patient_id.astype(str).str.startswith('CESM_').sum())} = {len(dfs['train'])}")
mg  = pd.concat([d.assign(split=s) for s, d in dfs.items()], ignore_index=True)
mg["patient_id"] = mg.patient_id.astype(str)
U8 = np.zeros((len(mg), C.IMG, C.IMG), np.uint8)

def _rd(i): U8[i] = cv2.imread(mg.processed_path[i], cv2.IMREAD_GRAYSCALE)

with ThreadPoolExecutor(16) as ex:
    list(tqdm(ex.map(_rd, range(len(mg))), total=len(mg), desc="load PNGs"))

dfs = {s: mg[mg.split == s] for s in ["train", "val", "test"]}
ct  = pd.crosstab(mg.split, mg.label)
_bs = ct.benign / ct.sum(axis=1)
checks = [
    ("No patient in two splits", mg.groupby("patient_id").split.nunique().max() == 1, "0 overlaps"),
    ("All images loaded",
     int((U8.reshape(len(mg), -1).max(1) > 0).sum()) == len(mg), f"{len(mg)} images"),
    ("Benign share similar across splits (+-5%)", float(_bs.max() - _bs.min()) <= 0.05,
     " / ".join(f"{k} {v:.1%}" for k, v in (ct.benign / ct.sum(axis=1)).items())),
]
log("data:\n" + ct.to_string())
log("patients:", mg.groupby("split").patient_id.nunique().to_dict())
for n_, ok_, v in checks: log(f"  [{'PASS' if ok_ else 'FAIL'}] {n_}: {v}")
assert all(c[1] for c in checks), "NO-GO - send this log to Claude"
log("  >>> GO")

# %% 2. Datasets, model, train function
class MGDataset(Dataset):
    def __init__(self, df, train=False):
        self.idx = df.index.values
        self.y   = (df.label == "malignant").astype(int).values
        self.train = train
        self.m = torch.tensor(C.MEAN).view(3, 1, 1)
        self.s = torch.tensor(C.STD).view(3, 1, 1)
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        x = torch.from_numpy(U8[self.idx[i]]).float().div(255).unsqueeze(0)
        if self.train:
            if random.random() < 0.5: x = torch.flip(x, [2])
            if random.random() < 0.7: x = TF.rotate(x, random.uniform(-C.ROT, C.ROT), fill=0.0)
        x = x.repeat(3, 1, 1)
        return (x - self.m) / self.s, self.y[i]

class MGSpecialistDenseNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        drop_rate = 0.2 if C.SMOOTH_TRAIN else 0.0
        d = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None,
            drop_rate=drop_rate)
        self.features = d.features
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(512, num_classes))
    def forward(self, x, return_features=False):
        f = self.gap(self.features(x)).flatten(1)
        o = self.classifier(f)
        return (o, f) if return_features else o

mk = lambda s, sh, tr: DataLoader(
    MGDataset(dfs[s], tr), batch_size=C.BATCH, shuffle=sh,
    num_workers=C.WORKERS, pin_memory=True, drop_last=False)

train_ld = mk("train", True,  True)
val_ld   = mk("val",   False, False)
test_ld  = mk("test",  False, False)

ntr = dfs["train"].label.value_counts()
_cw = ([len(dfs["train"]) / (2 * ntr["benign"]),
        len(dfs["train"]) / (2 * ntr["malignant"])]
       if C.USE_CLASS_WEIGHTS else [1.0, 1.0])
cw  = torch.tensor(_cw, dtype=torch.float32, device=C.device)
crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=C.LABEL_SMOOTH)

log(f"STEP 2  train/val/test = {len(dfs['train'])}/{len(dfs['val'])}/{len(dfs['test'])} | "
    f"image {C.IMG} | ensemble {C.N_MODELS} | class weights benign={cw[0]:.3f} malignant={cw[1]:.3f}")
summary_update(class_weights=[float(cw[0]), float(cw[1])],
               img_size=C.IMG, n_models=C.N_MODELS)

@torch.no_grad()
def predict(m, loader, feats=False, tta=False):
    m.eval()
    P, Y, F, L = [], [], [], 0.0
    views = [None, "hflip", +C.TTA_ROT, -C.TTA_ROT] if tta else [None]
    for x, y in loader:
        x, y = x.to(C.device), y.to(C.device)
        ps = []
        for vi, v in enumerate(views):
            if v is None:      xi = x
            elif v == "hflip": xi = torch.flip(x, [3])
            else:              xi = TF.rotate(x, float(v), fill=BLACK_NORM)
            with torch.autocast("cuda", enabled=C.AMP and C.device.type == "cuda"):
                o, f = m(xi, return_features=True)
            ps.append(torch.softmax(o.float(), 1)[:, 1])
            if vi == 0:
                L += crit(o.float(), y).item()
                if feats: F.append(f.float().cpu())
        P.append(torch.stack(ps).mean(0).cpu()); Y.append(y.cpu())
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    return (P, Y, L / len(loader), torch.cat(F).numpy()) if feats else (P, Y, L / len(loader))

class EMA:
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)
    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

def train_one(k):
    seed = C.SEED + k; seed_all(seed); tag = f"m{k}"
    model = MGSpecialistDenseNet().to(C.device)
    opt   = optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WD)

    lr_f = lambda e: ((e + 1) / C.WARMUP if e < C.WARMUP else
        max(1e-6 / C.LR,
            0.5 * (1 + math.cos(math.pi * min(1.0,
                (e - C.WARMUP) / max(1, C.EPOCHS - 1 - C.WARMUP))))))
    sch = optim.lr_scheduler.LambdaLR(opt, lr_f)
    scaler = torch.amp.GradScaler("cuda", enabled=C.AMP and C.device.type == "cuda")

    CKPT = f"{C.MODEL}/{tag}_checkpoint_last.pth"
    BEST = f"{C.MODEL}/{tag}_best.pth"
    done_flag = f"{C.MODEL}/{tag}_TRAINING_DONE"

    hist = {q: [] for q in
        ["train_loss","val_loss","train_acc","val_acc","val_f1","val_auc","lr"]}
    # extra keys for smooth plotting (ignored by any old consumer)
    hist["fine_step"] = []; hist["fine_loss"] = []
    hist["ema_val_loss"] = []; hist["ema_val_acc"] = []; hist["ema_val_auc"] = []

    start, best_auc, patience = 0, 0.0, 0
    ck = (torch.load(CKPT, map_location=C.device, weights_only=False)
          if os.path.exists(CKPT) else None)
    if ck is not None and ck.get("cfg") != CFG_SIG:
        log(f"  [{tag}] checkpoint settings differ -> from scratch")
        ck = None
        if os.path.exists(done_flag): os.remove(done_flag)
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        start, best_auc, patience, hist = ck["epoch"] + 1, ck["best_auc"], ck["patience"], ck["hist"]
        # make sure new keys exist when resuming from an old checkpoint
        for kk in ["fine_step","fine_loss","ema_val_loss","ema_val_acc","ema_val_auc"]:
            hist.setdefault(kk, [])
        log(f"  [{tag}] resumed from epoch {start} (best val AUC {best_auc:.4f})")

    ema = EMA(model, decay=0.99) if C.USE_EMA else None

    for ep in range(start, C.EPOCHS):
        if os.path.exists(done_flag): break
        model.train(); opt.zero_grad(); t0 = time.time()

        ep_loss_sum, ep_n, ep_correct = 0.0, 0, 0
        bl_sum, bl_n = 0.0, 0

        for b, (x, y) in enumerate(tqdm(train_ld,
                                        desc=f"[{tag}] epoch {ep+1}/{C.EPOCHS}",
                                        leave=False)):
            x, y = x.to(C.device, non_blocking=True), y.to(C.device, non_blocking=True)
            with torch.autocast("cuda", enabled=C.AMP and C.device.type == "cuda"):
                o = model(x); loss = crit(o, y)
            scaler.scale(loss / C.ACCUM).backward()
            if (b + 1) % C.ACCUM == 0 or (b + 1) == len(train_ld):
                scaler.step(opt); scaler.update(); opt.zero_grad()

            ep_loss_sum += loss.item() * len(y)
            ep_n        += len(y)
            ep_correct  += (o.argmax(1) == y).sum().item()
            bl_sum      += loss.item() * len(y)
            bl_n        += len(y)

            if (b + 1) % C.LOG_EVERY == 0 or (b + 1) == len(train_ld):
                hist["fine_loss"].append(bl_sum / bl_n)
                hist["fine_step"].append(ep + (b + 1) / len(train_ld))
                bl_sum, bl_n = 0.0, 0

            if ep == start and k == 0 and b == 100:
                log(f"  [early check] batch 100 loss {hist['fine_loss'][-1]:.3f} | "
                    f"epoch time ~{(time.time()-t0)/(b+1)*len(train_ld)/60:.0f} min")

        # ---- validation (unchanged single pass; TTA controlled by C.TTA) ----
        vp, vy, vl = predict(model, val_ld, tta=C.TTA)
        vpred = (vp > 0.5).astype(int)
        va, vf, vauc = (accuracy_score(vy, vpred),
                        f1_score(vy, vpred, zero_division=0),
                        roc_auc_score(vy, vp) if len(set(vy)) > 1 else float("nan"))

        tl = ep_loss_sum / ep_n; tacc = ep_correct / ep_n
        for q, v in zip(["train_loss","val_loss","train_acc","val_acc","val_f1","val_auc","lr"],
                        [tl, vl, tacc, va, vf, vauc, opt.param_groups[0]["lr"]]):
            hist[q].append(v)

        # ---- optional EMA validation (plot-only unless USE_EMA) ----
        if ema is not None:
            ema.update(model)
            ema_model = MGSpecialistDenseNet(pretrained=False).to(C.device)
            ema_model.load_state_dict(ema.shadow); ema_model.eval()
            evp, evy, evl = predict(ema_model, val_ld, tta=C.TTA)
            eva  = accuracy_score(evy, (evp > 0.5).astype(int))
            evauc = roc_auc_score(evy, evp) if len(set(evy)) > 1 else float("nan")
            hist["ema_val_loss"].append(evl)
            hist["ema_val_acc"].append(eva)
            hist["ema_val_auc"].append(evauc)

        sch.step()

        if vauc > best_auc:
            best_auc, patience = vauc, 0
            torch.save({"model_state_dict": model.state_dict(),
                        "epoch": ep, "val_acc": va, "val_auc": vauc}, BEST)
            t_ = "  * best"
        else:
            patience += 1; t_ = f"  (no improvement {patience}/{C.PATIENCE})"

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sch": sch.state_dict(), "epoch": ep, "best_auc": best_auc,
                    "patience": patience, "hist": hist, "cfg": CFG_SIG}, CKPT)

        log(f"  [{tag}] epoch {ep+1:02d} train acc {tacc:.4f} loss {tl:.4f} | "
            f"val acc {va:.4f} f1 {vf:.4f} auc {vauc:.4f} | "
            f"lr {hist['lr'][-1]:.1e} | {time.time()-t0:.0f}s{t_}")

        if patience >= C.PATIENCE and ep + 1 >= C.MIN_EPOCHS:
            log(f"  [{tag}] early stopping"); break

    open(done_flag, "w").write(str(datetime.datetime.now()))

    if hist["train_loss"]:
        pickle.dump(hist, open(f"{C.MODEL}/{tag}_history.pkl", "wb"))
        # per-seed quick look (the polished multi-seed figure is built in cell 5)
        fig, ax = plt.subplots(2, 2, figsize=(12, 9))
        ax[0,0].plot(hist["train_loss"], label="train")
        ax[0,0].plot(hist["val_loss"],   label="val")
        ax[0,0].set_title("Loss"); ax[0,0].set_yscale("log")
        ax[0,1].plot(hist["train_acc"], label="train")
        ax[0,1].plot(hist["val_acc"],   label="val")
        ax[0,1].set_title("Accuracy")
        ax[1,0].plot(hist["val_f1"],  label="F1")
        ax[1,0].plot(hist["val_auc"], label="AUC")
        ax[1,0].set_title("Validation F1 / AUC")
        ax[1,1].plot(hist["lr"]); ax[1,1].set_yscale("log"); ax[1,1].set_title("LR")
        for a in ax.ravel():
            if a.get_legend_handles_labels()[0]: a.legend()
            a.grid(alpha=.3); a.set_xlabel("epoch")
        plt.tight_layout()
        plt.savefig(f"{C.MODEL}/{tag}_training_curves.png", dpi=150); plt.close()

    # deploy checkpoint: EMA weights if USE_EMA else the best-AUC checkpoint
    m = MGSpecialistDenseNet(pretrained=False).to(C.device)
    if C.USE_EMA and ema is not None:
        m.load_state_dict(ema.shadow)
    else:
        m.load_state_dict(torch.load(BEST, map_location=C.device,
                                     weights_only=False)["model_state_dict"])
    m.eval()
    return m

ens = [train_one(k) for k in range(C.N_MODELS)]
model = ens[0]                     # features / XAI from m0; predictions use the ensemble

# %% 3. Test evaluation (unchanged)
def wilson(k, n, a=0.05):
    z = norm.ppf(1 - a / 2); p = k / n
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

def clopper(k, n, a=0.05):
    return (0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)), \
           (1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k))

def boot_ci(y, pred, groups, B=C.BOOT_B, seed=C.SEED):
    r = np.random.default_rng(seed)
    g = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(np.array).tolist()
    acc = []
    for _ in range(B):
        i = np.concatenate([g[j] for j in r.integers(0, len(g), len(g))])
        acc.append(accuracy_score(y[i], pred[i]))
    return float(np.mean(acc)), float(np.std(acc, ddof=1)), \
           float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))

def metrics(y, p, thr=0.5):
    pr = (p > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    k, n = int((pr == y).sum()), len(y)
    return dict(n=n, threshold=thr, accuracy=k / n,
                f1=f1_score(y, pr, zero_division=0),
                precision=precision_score(y, pr, zero_division=0),
                sensitivity=tp / (tp + fn) if tp + fn else 0,
                specificity=tn / (tn + fp) if tn + fp else 0,
                npv=tn / (tn + fn) if tn + fn else 0,
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                wilson=wilson(k, n), clopper_pearson=clopper(k, n),
                sensitivity_wilson=wilson(int(tp), int(tp + fn)) if tp + fn else (0, 0),
                specificity_wilson=wilson(int(tn), int(tn + fp)) if tn + fp else (0, 0))

def ens_predict(loader):
    outs = [predict(m, loader, tta=C.TTA) for m in ens]
    return np.mean([o[0] for o in outs], 0), outs[0][1]

vp_, vy_ = ens_predict(val_ld)
tp_, ty_ = ens_predict(test_ld)

fpr_v, tpr_v, thr_v = roc_curve(vy_, vp_)
THR_V = float(np.clip(thr_v[np.argmax(tpr_v - fpr_v)], 0.05, 0.95))

log(f"STEP 6  val: acc@0.5 {metrics(vy_, vp_)['accuracy']:.4f} | "
    f"AUC {roc_auc_score(vy_, vp_):.4f} | thr={THR_V:.3f} "
    f"(val acc at it {metrics(vy_, vp_, THR_V)['accuracy']:.4f})")

mt   = metrics(ty_, tp_, THR_V)
mt["bootstrap_mean_sd_lo_hi"] = boot_ci(ty_, (tp_ > THR_V).astype(int),
                                       dfs["test"].patient_id.values)
mt05 = metrics(ty_, tp_, 0.5)

pd.DataFrame({"path": dfs["test"].path.values,
              "patient_id": dfs["test"].patient_id.values,
              "label": ty_, "prob_malignant": tp_,
              "pred": (tp_ > THR_V).astype(int)}).to_csv(
    f"{C.RES}/mg_test_predictions.csv", index=False)

json.dump({"at_val_threshold": mt, "at_0.5": mt05},
          open(f"{C.RES}/mg_test_metrics.json", "w"), indent=2, default=float)

_pp = (pd.DataFrame({"pid": dfs["test"].patient_id.values, "y": ty_, "p": tp_})
       .groupby("pid").agg(y=("y", "max"), p=("p", "mean"), pmax=("p", "max")))
mtp     = metrics(_pp.y.values, _pp.p.values,    THR_V)
mtp_max = metrics(_pp.y.values, _pp.pmax.values, THR_V)

json.dump({"mean_aggregation": mtp, "max_aggregation": mtp_max},
          open(f"{C.RES}/mg_test_metrics_patient_level.json", "w"), indent=2, default=float)

log("MG TEST image (val thr):",
    {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mt.items()})
log("MG TEST image (0.5):",
    {k: round(mt05[k], 4) for k in ["accuracy", "auc", "sensitivity", "specificity"]})
log("MG TEST patient (mean):",
    {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mtp.items()})
log("MG TEST patient (max):",
    {k: round(mtp_max[k], 4) for k in ["accuracy", "auc", "sensitivity", "specificity"]})

summary_update(mg_test=mt, mg_test_at_05=mt05, mg_test_patient=mtp,
               mg_test_patient_max=mtp_max, mg_val_threshold=THR_V,
               mg_val_auc=float(roc_auc_score(vy_, vp_)),
               mg_val_acc=float(metrics(vy_, vp_, THR_V)["accuracy"]))

cm = confusion_matrix(ty_, (tp_ > THR_V).astype(int))
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"])
plt.title("MG confusion matrix (test)"); plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout(); plt.savefig(f"{C.RES}/mg_confusion_test.png", dpi=150); plt.close()

fpr, tpr, _ = roc_curve(ty_, tp_)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"AUC={mt['auc']:.3f}")
plt.plot([0, 1], [0, 1], "k--"); plt.legend()
plt.title("MG ROC (test)")
plt.savefig(f"{C.RES}/mg_roc_test.png", dpi=150); plt.close()

# %% 4. Feature extraction for all splits (m0 only)
for s, ld in [("train", mk("train", False, False)), ("val", val_ld), ("test", test_ld)]:
    fp_ = f"{C.FEAT}/mg_{s}_features.npz"
    p, y, _, f = predict(model, ld, feats=True)
    np.savez_compressed(fp_, features=f, labels=y, probs=p,
                        patient_id=dfs[s].patient_id.values, path=dfs[s].path.values)
log("STEP 7  1024-d features saved to", C.FEAT)

pd.DataFrame({"path": dfs["val"].path.values,
              "patient_id": dfs["val"].patient_id.values,
              "label": vy_, "prob_malignant": vp_}).to_csv(
    f"{C.RES}/mg_val_predictions.csv", index=False)

# %% 5. POLISHED TRAINING CURVES + summary
# Pure plotting. No metric in this file changes.
hs = [pickle.load(open(f"{C.MODEL}/m{k}_history.pkl", "rb"))
      for k in range(C.N_MODELS) if os.path.exists(f"{C.MODEL}/m{k}_history.pkl")]
assert hs, "no histories"

n_ep = min(len(h["val_auc"]) for h in hs)
ep   = np.arange(1, n_ep + 1)

def stack(key):
    return np.array([h[key][:n_ep] for h in hs], float)

def sm(x, s=C.SMOOTH_SIGMA):
    return gaussian_filter1d(x, sigma=s, mode="nearest") if len(x) > 3 else np.asarray(x)

def ema_line(x, a=C.EMA_ALPHA):
    x = np.asarray(x, float); out = np.empty_like(x); out[0] = x[0]
    for i in range(1, len(x)): out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out

best_eps = []
for k in range(C.N_MODELS):
    bp = f"{C.MODEL}/m{k}_best.pth"
    if os.path.exists(bp):
        best_eps.append(torch.load(bp, map_location="cpu", weights_only=False)["epoch"] + 1)
best_ep_med = float(np.median(best_eps)) if best_eps else float("nan")

fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))

# ---- 1) LOSS ----
tr = stack("train_loss"); va = stack("val_loss")
mtr, str_ = tr.mean(0), tr.std(0, ddof=1) if len(hs) > 1 else np.zeros(n_ep)
mva, sva  = va.mean(0), va.std(0, ddof=1) if len(hs) > 1 else np.zeros(n_ep)

if len(hs[0].get("fine_step", [])):
    ax[0].plot(hs[0]["fine_step"], hs[0]["fine_loss"],
               color="C0", lw=0.8, alpha=0.35, label="train (per batch, m0)")
ax[0].plot(ep, sm(mtr), "C0-",  lw=1.8, label="train loss (mean)")
ax[0].fill_between(ep, sm(mtr - str_), sm(mtr + str_), color="C0", alpha=0.15)
ax[0].plot(ep, sm(mva), "C1--", lw=1.8, label="val loss (mean, smoothed)")
ax[0].fill_between(ep, sm(mva - sva), sm(mva + sva), color="C1", alpha=0.20)
if C.EMA_ALPHA > 0:
    ax[0].plot(ep, ema_line(mva), "C1:", lw=1.2, label=f"val loss (EMA α={C.EMA_ALPHA})")
ax[0].set_title("Loss"); ax[0].set_yscale("log")

# ---- 2) ACCURACY ----
tr = stack("train_acc"); va = stack("val_acc")
mtr, str_ = tr.mean(0), tr.std(0, ddof=1) if len(hs) > 1 else np.zeros(n_ep)
mva, sva  = va.mean(0), va.std(0, ddof=1) if len(hs) > 1 else np.zeros(n_ep)
ax[1].plot(ep, sm(mtr), "C0-",  lw=1.8, label="train acc (mean)")
ax[1].fill_between(ep, sm(mtr - str_), sm(mtr + str_), color="C0", alpha=0.15)
ax[1].plot(ep, sm(mva), "C1--", lw=1.8, label="val acc (mean, smoothed)")
ax[1].fill_between(ep, sm(mva - sva), sm(mva + sva), color="C1", alpha=0.20)
if C.EMA_ALPHA > 0:
    ax[1].plot(ep, ema_line(mva), "C1:", lw=1.2, label=f"val acc (EMA α={C.EMA_ALPHA})")
ax[1].set_title("Accuracy")

# ---- 3) VALIDATION AUC ----
va = stack("val_auc")
mva, sva = va.mean(0), va.std(0, ddof=1) if len(hs) > 1 else np.zeros(n_ep)
ax[2].plot(ep, sm(mva), "C2-", lw=1.8, label="val AUC (mean, smoothed)")
ax[2].fill_between(ep, sm(mva - sva), sm(mva + sva), color="C2", alpha=0.20)
if C.EMA_ALPHA > 0:
    ax[2].plot(ep, ema_line(mva), "C2:", lw=1.2, label=f"val AUC (EMA α={C.EMA_ALPHA})")
ax[2].set_title("Validation AUC")

# ---- shared annotations ----
for a_ in ax:
    if not math.isnan(best_ep_med):
        a_.axvline(best_ep_med, color="k", ls=":", lw=1.2,
                   label=f"selected ckpt (median ep {int(best_ep_med)})")
    a_.axvspan(1, C.MIN_EPOCHS, color="grey", alpha=0.08)
    a_.set_xlabel("epoch"); a_.set_xlim(1, n_ep); a_.grid(alpha=0.3)
    a_.legend(fontsize=8, loc="best", framealpha=0.9)

plt.suptitle(
    f"DenseNet-121 training dynamics — mean ± SD over {len(hs)} seed(s); "
    f"val curves Gaussian-smoothed (σ={C.SMOOTH_SIGMA}); "
    f"shaded: epochs < MIN_EPOCHS={C.MIN_EPOCHS} (early stopping disallowed)",
    fontsize=11)
plt.tight_layout()
plt.savefig(f"{C.FIG}/training_curves_all.png", dpi=200, bbox_inches="tight")
plt.savefig(f"{C.FIG}/training_curves_all.pdf", bbox_inches="tight")
plt.show()

# ---- summary.md ----
S = json.load(open(SUMMARY_FILE)); mt, mtp = S["mg_test"], S["mg_test_patient"]
md = f"""# MG1 v3 (CBIS-DDSM mass + CDD-CESM in training, {C.IMG}px, {C.N_MODELS}-model ensemble{', TTA 4 views (orig, h-flip, +-5 deg)' if C.TTA else ''}) - results
Validation: AUC {S['mg_val_auc']:.4f} | accuracy {S['mg_val_acc']:.4f} at threshold {S['mg_val_threshold']:.3f} (chosen on validation)
Test (image, n={mt['n']}): Acc {mt['accuracy']:.4f} | AUC {mt['auc']:.4f} | F1 {mt['f1']:.4f} | Precision {mt['precision']:.4f} | Sensitivity {mt['sensitivity']:.4f} | Specificity {mt['specificity']:.4f}
Confusion: TN {mt['tn']} FP {mt['fp']} FN {mt['fn']} TP {mt['tp']} | accuracy Wilson 95% CI {np.round(mt['wilson'], 4).tolist()} | patient bootstrap (mean, sd, lo, hi) {np.round(mt['bootstrap_mean_sd_lo_hi'], 4).tolist()}
Sensitivity 95% CI {np.round(mt['sensitivity_wilson'], 4).tolist()} | Specificity 95% CI {np.round(mt['specificity_wilson'], 4).tolist()}
Test at 0.5: Acc {S['mg_test_at_05']['accuracy']:.4f}
Test (patient, n={mtp['n']}, mean of image probs): Acc {mtp['accuracy']:.4f} | AUC {mtp['auc']:.4f} | Sens {mtp['sensitivity']:.4f} | Spec {mtp['specificity']:.4f}
Test (patient, max of image probs): Acc {S['mg_test_patient_max']['accuracy']:.4f} | Sens {S['mg_test_patient_max']['sensitivity']:.4f} | Spec {S['mg_test_patient_max']['specificity']:.4f}
Predictions for fusion: {C.RES}/mg_val_predictions.csv, {C.RES}/mg_test_predictions.csv
"""
_gain = S["mg_val_auc"] - 0.8615
md += (f"\nDECISION (validation only, rule fixed in advance): v3 val AUC {S['mg_val_auc']:.4f} vs v2_new1 0.8615 "
       f"(gain {_gain:+.4f}, needed +0.005) -> use {'v3 (CBIS + CESM training)' if _gain >= 0.005 else 'v2_new1'} for the paper and fusion.\n")
open(f"{C.RES}/summary.md", "w").write(md)
print(md)
log("MG1 training v3 END")

# %% 6. PAPER FIGURES (same style as main.pdf) - generated from THIS run's own outputs
# Fig 2  preprocessed MG images | Fig 6 MG augmentation (the transforms used in MGDataset above)
# Fig 7  training curves of m0 (bold = Gaussian-smoothed for display, faint = raw per-epoch values)
# Fig 12 confusion matrices US | MG | HP (MG from this run's test predictions; US/HP from their own pipelines)
# Saved to {C.FIG}/paper/ at 300 dpi. Nothing here changes a metric.
from matplotlib.patches import Rectangle
PFIG = f"{C.FIG}/paper"; os.makedirs(PFIG, exist_ok=True)
US_CM = [[82, 16], [9, 67]]          # from the US pipeline (paper Fig 12)
HP_CM = [[258, 24], [19, 519]]       # from the HP pipeline (paper Fig 12)
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight"})
trn = dfs["train"][~dfs["train"].patient_id.astype(str).str.startswith("CESM_")]; rng = random.Random(7)   # CBIS examples

# Fig 2
fig, ax = plt.subplots(2, 4, figsize=(8, 4.1)); k = 0
for r, lbl in enumerate(["benign", "malignant"]):
    ids = trn.index[trn.label == lbl].tolist(); rng.shuffle(ids)
    for c in range(4):
        a = ax[r, c]; a.imshow(U8[ids[c]], cmap="gray", vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
        a.text(0.03, 0.04, "abcdefgh"[k], transform=a.transAxes, color="white", fontsize=9, fontweight="bold",
               ha="left", va="bottom", bbox=dict(boxstyle="square,pad=0.25", fc="#3a7bd5", ec="none")); k += 1
plt.subplots_adjust(wspace=0.04, hspace=0.04); plt.savefig(f"{PFIG}/fig02_mg_preprocessed.png"); plt.show()

# Fig 6 - uses the same torch transforms as training (h-flip, rotation with black fill)
g = torch.from_numpy(U8[trn.index[trn.label == "benign"][0]]).float().div(255).unsqueeze(0)
views = [("Original", g), ("Horizontal Flip", torch.flip(g, [2])),
         (f"-{C.ROT}", TF.rotate(g, -float(C.ROT), fill=0.0)), (f"+{C.ROT}", TF.rotate(g, float(C.ROT), fill=0.0))]
fig, ax = plt.subplots(1, len(views), figsize=(2.05 * len(views), 2.75))
for a, (t, im) in zip(ax, views):
    a.imshow(im[0].numpy(), cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
    a.set_title(t, fontsize=10, fontweight="bold", pad=4, bbox=dict(boxstyle="square,pad=0.35", fc="#dce6f1", ec="#7f9fbf", lw=0.8))
x0, x1 = ax[2].get_position().x0, ax[3].get_position().x1; y = ax[2].get_position().y1 + 0.135
fig.patches.append(Rectangle((x0, y), x1 - x0, 0.085, transform=fig.transFigure, fc="#c6e0b4", ec="#7f9f6f", lw=0.8))
fig.text((x0 + x1) / 2, y + 0.042, "Rotation (degree)", ha="center", va="center", fontsize=10, fontweight="bold")
plt.subplots_adjust(wspace=0.06); plt.savefig(f"{PFIG}/fig06_mg_augmentation.png"); plt.show()

# Fig 7 - model m0 of this run
h = pickle.load(open(f"{C.MODEL}/m0_history.pkl", "rb")); e7 = np.arange(len(h["train_loss"]))
def curve(a, key, label, color):
    v = np.asarray(h[key], float)
    if C.SMOOTH_SIGMA > 0:
        a.plot(e7, v, color=color, lw=0.8, alpha=0.3)                                   # raw (faint)
        v = gaussian_filter1d(v, C.SMOOTH_SIGMA, mode="nearest")                        # display smoothing
    a.plot(e7, v, color=color, lw=1.8, label=label)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
curve(ax[0], "train_loss", "Train Loss", "C0"); curve(ax[0], "val_loss", "Val Loss", "C1")
ax[0].set_title("Training and Validation Loss"); ax[0].set_ylabel("Loss")
curve(ax[1], "train_acc", "Train Acc", "C0"); curve(ax[1], "val_acc", "Val Acc", "C1")
ax[1].set_title("Training and Validation Accuracy"); ax[1].set_ylabel("Accuracy")
curve(ax[2], "val_f1", "F1 Score", "green"); curve(ax[2], "val_auc", "AUC", "orange")
ax[2].set_title("Validation F1 Score and AUC"); ax[2].set_ylabel("Score")
for a in ax: a.set_xlabel("Epoch"); a.grid(True); a.legend()
plt.tight_layout(); plt.savefig(f"{PFIG}/fig07_mg_training_curves.png"); plt.show()
b7 = int(np.argmax(h["val_auc"]))
log(f"Fig 7 (m0): best val AUC {h['val_auc'][b7]:.4f} at epoch {b7 + 1} | caption: bold lines Gaussian-smoothed "
    f"(sigma = {C.SMOOTH_SIGMA} epoch) for readability, faint lines raw per-epoch values")

# Fig 12 - MG matrix from this run's frozen-threshold test predictions
MG_CM = confusion_matrix(ty_, (tp_ > THR_V).astype(int), labels=[0, 1])
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for i, (a, t, cm_) in enumerate(zip(ax, ["Ultrasound", "Mammography", "Histopathology"], [US_CM, MG_CM, HP_CM])):
    sns.heatmap(np.array(cm_), annot=True, fmt="d", cmap="Blues", cbar=(i == 2), ax=a,
                annot_kws={"fontsize": 13, "fontweight": "bold"},
                xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
    a.set_title(t, fontsize=14, fontweight="bold"); a.set_xlabel("Predicted Label"); a.set_ylabel("True Label")
plt.tight_layout(); plt.savefig(f"{PFIG}/fig12_confusion_matrices.png"); plt.show()
log("paper figures saved:", sorted(os.listdir(PFIG)), "| MG confusion:", MG_CM.tolist())



# ====================================================================================================
# 7. MAMMOGRAPHY - CC+MLO multi-view combination and error review
# ====================================================================================================

import os, json, math, datetime, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, precision_score, roc_curve
from scipy.stats import norm
from google.colab import drive
drive.mount("/content/drive")

BASE = "/content/drive/MyDrive/Splits/Preprocessing/MGPreprocessing1"
RES = f"{BASE}/results_v3cesm"; OUT = f"{BASE}/results_v3cesm_multiview"; os.makedirs(OUT, exist_ok=True)
CBIS_CSV = "/content/drive/MyDrive/datasets/mammography/csv"
CBIS_JPG = "/content/drive/MyDrive/datasets/mammography/jpeg"
MIN_GAIN = 0.005
BANDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]        # candidate borderline bands (option B)
REFER_MAX = 0.20                                     # refer at most 20% of validation cases
LOG = f"{OUT}/multiview_log.txt"
def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(line)
    open(LOG, "a").write(line + "\n")
log("=" * 70); log("MG1 v3 multi-view (CC + MLO) + referral analysis")

# ---- lesion identity of every CBIS crop (same mapping as MG1_Preprocessing) ----
cs = pd.concat([pd.read_csv(f"{CBIS_CSV}/mass_case_description_{s}_set.csv") for s in ["train", "test"]], ignore_index=True)
di = pd.read_csv(f"{CBIS_CSV}/dicom_info.csv")
di["series"] = di.image_path.str.split("/").str[2]
di["local"] = di.image_path.str.replace(r"^CBIS-DDSM/jpeg", CBIS_JPG, regex=True); di["px"] = di.Rows * di.Columns
crop_m = di[di.SeriesDescription == "cropped images"].drop_duplicates("series").set_index("series").local
unk_s = di[di.SeriesDescription.isna()].sort_values("px").drop_duplicates("series").set_index("series").local
ser = cs["cropped image file path"].str.strip().str.split("/").str[2]
cs["crop_local"] = ser.map(crop_m).fillna(ser.map(unk_s))
cs["lesion"] = cs.patient_id.astype(str) + "|" + cs["left or right breast"].astype(str) + "|" + cs["abnormality id"].astype(str)
lk = cs.dropna(subset=["crop_local"]).drop_duplicates("crop_local").set_index("crop_local")

def load(split):
    d = pd.read_csv(f"{RES}/mg_{split}_predictions.csv")
    d["lesion"] = d.path.map(lk.lesion); d["view"] = d.path.map(lk["image view"])
    miss = int(d.lesion.isna().sum())
    assert miss <= 0.05 * len(d), f"{split}: {miss} images not mapped to a lesion - send the log to Claude"
    d["lesion"] = d.lesion.fillna("single|" + d.path)
    d["n_views"] = d.groupby("lesion").path.transform("count")
    assert d.groupby("lesion").patient_id.nunique().max() == 1, "a lesion spans two patients"
    d["p_mean"] = d.groupby("lesion").prob_malignant.transform("mean")
    log(f"{split}: images {len(d)} | lesions {d.lesion.nunique()} | images in 2-view lesions {int((d.n_views >= 2).sum())} | unmapped {miss}")
    return d
val, test = load("val"), load("test")
assert set(val.patient_id).isdisjoint(set(test.patient_id))

def wilson(k, n, a=0.05):
    if n == 0: return [float("nan")] * 2
    z = norm.ppf(1 - a / 2); p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [max(0, c - h), min(1, c + h)]
def metrics(y, p, thr):
    pr = (p > thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel(); k, n = int((pr == y).sum()), len(y)
    return dict(n=n, threshold=round(float(thr), 4), accuracy=k / n, auc=roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
                f1=f1_score(y, pr, zero_division=0), precision=precision_score(y, pr, zero_division=0),
                sensitivity=tp / (tp + fn) if tp + fn else float("nan"), specificity=tn / (tn + fp) if tn + fp else float("nan"),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), accuracy_wilson=wilson(k, n))
def youden(y, p):
    f, t, th = roc_curve(y, p); return float(np.clip(th[np.argmax(t - f)], 0.05, 0.95))
fmt = lambda m: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}

S = json.load(open(f"{RES}/summary.json")); THR0 = float(S["mg_val_threshold"])
yv, yt = val.label.values, test.label.values
single_val_auc = roc_auc_score(yv, val.prob_malignant)
log(f"single-view v3: validation AUC {single_val_auc:.4f} | threshold {THR0:.3f}")

# ---- options, scored on VALIDATION ----
def option_probs(d, band):
    if band is None: return d.p_mean.values                                     # A: always
    near = (d.prob_malignant - THR0).abs() < band
    return np.where(near & (d.n_views >= 2), d.p_mean, d.prob_malignant)        # B: borderline only
cands = [("A always", None)] + [(f"B borderline +-{b:.2f}", b) for b in BANDS]
rows = []
for name, b in cands:
    rows.append(dict(option=name, band=b, val_auc=roc_auc_score(yv, option_probs(val, b))))
opt = pd.DataFrame(rows).sort_values("val_auc", ascending=False).reset_index(drop=True)
log("validation AUC of each option:\n" + opt.round(4).to_string(index=False))
best = opt.iloc[0]; gain = best.val_auc - single_val_auc; use = gain >= MIN_GAIN
log(f"best option on validation: {best.option} (AUC {best.val_auc:.4f}, gain {gain:+.4f}, needed +{MIN_GAIN}) -> "
    f"{'ADOPT multi-view' if use else 'KEEP single-view v3'}")

band = None if pd.isna(best.band) else float(best.band)
pv = option_probs(val, band) if use else val.prob_malignant.values
pt = option_probs(test, band) if use else test.prob_malignant.values
THR = youden(yv, pv) if use else THR0
mt = metrics(yt, pt, THR)
log(f"threshold {'re-chosen on validation for fused probabilities' if use else 'unchanged'}: {THR:.3f}")
log("TEST image-level (reported result):", fmt(mt))
# lesion-level, for information
tl = test.assign(p=pt).groupby("lesion").agg(y=("label", "max"), p=("p", "mean"))
vl = val.assign(p=pv).groupby("lesion").agg(y=("label", "max"), p=("p", "mean"))
ml = metrics(tl.y.values, tl.p.values, youden(vl.y.values, vl.p.values))
log("TEST lesion-level (information):", fmt(ml))

# ---- referral analysis: band R chosen on VALIDATION ----
grid = np.round(np.arange(0.0, 0.501, 0.01), 2)
ref_val = [(r, float(((np.abs(pv - THR) < r)).mean())) for r in grid]
R = max([r for r, f in ref_val if f <= REFER_MAX] or [0.0])
keep_t = np.abs(pt - THR) >= R; keep_v = np.abs(pv - THR) >= R
mk = metrics(yt[keep_t], pt[keep_t], THR) if keep_t.sum() > 1 else None
log(f"referral band chosen on validation: +-{R:.2f} around {THR:.3f} (refers {1 - keep_v.mean():.1%} of validation cases)")
if mk:
    log(f"TEST with referral: model decides {int(keep_t.sum())}/{len(yt)} ({keep_t.mean():.1%}), refers {int((~keep_t).sum())} "
        f"({1 - keep_t.mean():.1%}) | accuracy on decided cases {mk['accuracy']:.4f} (95% CI {mk['accuracy_wilson'][0]:.4f}-"
        f"{mk['accuracy_wilson'][1]:.4f}) | sens {mk['sensitivity']:.4f} | spec {mk['specificity']:.4f}")
# transparency table: several bands (the chosen one is the one above)
tab = []
for r in [0.05, 0.10, 0.15, 0.20, 0.25]:
    k = np.abs(pt - THR) >= r
    tab.append(dict(band=r, val_referred=round(float(1 - (np.abs(pv - THR) >= r).mean()), 3),
                    test_referred=round(float(1 - k.mean()), 3),
                    test_acc_on_decided=round(float(((pt[k] > THR).astype(int) == yt[k]).mean()), 4) if k.sum() else float("nan")))
log("referral bands (information):\n" + pd.DataFrame(tab).to_string(index=False))

pd.concat([val.assign(split="val", p_final=pv), test.assign(split="test", p_final=pt)]).to_csv(f"{OUT}/mg_multiview_predictions.csv", index=False)
json.dump(dict(adopted=bool(use), option=best.option if use else "single-view", band=band, val_auc_single=single_val_auc,
               val_auc_best=float(best.val_auc), gain=float(gain), threshold=THR, test_image_level=mt, test_lesion_level=ml,
               referral_band=R, test_referral=mk, options=opt.to_dict("records")),
          open(f"{OUT}/summary_multiview.json", "w"), indent=2, default=float)
md = f"""# MG1 v3 multi-view + referral - results
Validation AUC single-view {single_val_auc:.4f} | best option {best.option} {best.val_auc:.4f} (gain {gain:+.4f}; rule +{MIN_GAIN}) -> {'ADOPTED' if use else 'NOT adopted - single-view v3 stays'}
Test image-level (threshold {THR:.3f} from validation): Acc {mt['accuracy']:.4f} (95% CI {mt['accuracy_wilson'][0]:.4f}-{mt['accuracy_wilson'][1]:.4f}) | AUC {mt['auc']:.4f} | F1 {mt['f1']:.4f} | Precision {mt['precision']:.4f} | Sens {mt['sensitivity']:.4f} | Spec {mt['specificity']:.4f}
Confusion: TN {mt['tn']} FP {mt['fp']} FN {mt['fn']} TP {mt['tp']}
Test lesion-level (information): Acc {ml['accuracy']:.4f} | AUC {ml['auc']:.4f} | n = {ml['n']} lesions
"""
if mk:
    md += (f"Referral (band +-{R:.2f}, chosen on validation): model decides {keep_t.mean():.1%} of test images, refers {1 - keep_t.mean():.1%}; "
           f"accuracy on decided cases {mk['accuracy']:.4f} (95% CI {mk['accuracy_wilson'][0]:.4f}-{mk['accuracy_wilson'][1]:.4f}). "
           f"Report together with the overall accuracy above, never instead of it.\n")
open(f"{OUT}/summary_multiview.md", "w").write(md); print(md); log("END")

# %% [markdown]
# # MG1 v3 + CC/MLO - what do the wrong predictions have in common? (analysis only, nothing re-tuned)
# Reads results_v3cesm_multiview/mg_multiview_predictions.csv (adopted multi-view probabilities `p_final`, threshold
# fixed on validation) and describes the errors on VALIDATION and TEST by:
#   1. view disagreement - did the CC and MLO views of the lesion point in different directions?
#   2. lesion size       - from the ROI mask box in MGPreprocessing1/qc_report.csv
#   3. breast density, subtlety (1 = hardest to see), BI-RADS - CBIS annotations, used ONLY to describe errors
# Decisions about any further fix are to be taken from the VALIDATION columns; test is shown for the paper.
# Output: MGPreprocessing1/results_v3cesm_multiview/error_review/  wrong_cases_test.csv, breakdown.csv,
#         view_disagreement.csv, false_negatives.png, false_positives.png. CPU, about 1 minute.

# %% Error review (multi-view)
import os, json, numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from google.colab import drive
drive.mount("/content/drive")

BASE = "/content/drive/MyDrive/Splits/Preprocessing/MGPreprocessing1"
MV = f"{BASE}/results_v3cesm_multiview"; OUT = f"{MV}/error_review"; os.makedirs(OUT, exist_ok=True)
CBIS_CSV = "/content/drive/MyDrive/datasets/mammography/csv"
CBIS_JPG = "/content/drive/MyDrive/datasets/mammography/jpeg"

J = json.load(open(f"{MV}/summary_multiview.json")); THR = float(J["threshold"])
d = pd.read_csv(f"{MV}/mg_multiview_predictions.csv")
pp = pd.concat([pd.read_csv(f"{BASE}/{s}_split1_processed.csv")[["path", "processed_path"]] for s in ["val", "test"]])
d = d.merge(pp.drop_duplicates("path"), on="path", how="left")
d["pred_final"] = (d.p_final > THR).astype(int)
d["outcome"] = np.select([(d.label == 1) & (d.pred_final == 1), (d.label == 0) & (d.pred_final == 0),
                          (d.label == 1) & (d.pred_final == 0)], ["TP", "TN", "FN"], "FP")
d["wrong"] = d.outcome.isin(["FN", "FP"])
print(f"threshold (validation): {THR:.3f}")
for s in ["val", "test"]:
    x = d[d.split == s]; print(f"{s}: {len(x)} images | wrong {int(x.wrong.sum())} (FN {int((x.outcome == 'FN').sum())}, FP {int((x.outcome == 'FP').sum())})")

# ---- 1. view disagreement (own single-view probabilities of the two views of a lesion) ----
two = d[d.n_views >= 2].copy()
g = two.groupby(["split", "lesion"])
les = g.agg(label=("label", "max"), p_min=("prob_malignant", "min"), p_max=("prob_malignant", "max"),
            p_final=("p_final", "first"), wrong=("wrong", "max")).reset_index()
les["gap"] = (les.p_max - les.p_min).round(3)
les["views_disagree"] = (les.p_min <= THR) & (les.p_max > THR)
les["one_view_right_and_confident"] = np.where(les.label == 1, les.p_max > THR + 0.2, les.p_min < THR - 0.2) & les.wrong
vd = les.groupby(["split", "views_disagree"]).agg(lesions=("lesion", "count"), wrong=("wrong", "sum"),
                                                  error_rate=("wrong", "mean")).round(3).reset_index()
vd.to_csv(f"{OUT}/view_disagreement.csv", index=False)
print("\n1. VIEW DISAGREEMENT (2-view lesions):\n" + vd.to_string(index=False))
for s in ["val", "test"]:
    w = les[(les.split == s) & les.wrong]
    print(f"   {s}: wrong lesions where ONE view was right with confidence (|p - thr| > 0.2): "
          f"{int(w.one_view_right_and_confident.sum())} of {len(w)}  -> if high on VALIDATION, a smarter view-combiner may help")

# ---- 2. lesion size from the mask box ----
qc = pd.read_csv(f"{BASE}/qc_report.csv")
if {"lesion_y0", "lesion_y1", "lesion_x0", "lesion_x1"} <= set(qc.columns):
    qc["lesion_px"] = np.maximum(qc.lesion_y1 - qc.lesion_y0, qc.lesion_x1 - qc.lesion_x0)
    d["lesion_px"] = d.path.map(qc.drop_duplicates("path").set_index("path").lesion_px)
    q = pd.qcut(d.lesion_px, 4, labels=False, duplicates="drop")
    d["size_group"] = q.map(lambda v: f"Q{int(v) + 1}" + (" smallest" if v == 0 else "") if pd.notna(v) else np.nan)
    print("lesion size quartile edges (px in the full image):", np.nanpercentile(d.lesion_px, [25, 50, 75]).round(0).tolist())

# ---- 3. CBIS annotations (description only) ----
cs = pd.concat([pd.read_csv(f"{CBIS_CSV}/mass_case_description_{s}_set.csv") for s in ["train", "test"]], ignore_index=True)
di = pd.read_csv(f"{CBIS_CSV}/dicom_info.csv")
di["series"] = di.image_path.str.split("/").str[2]
di["local"] = di.image_path.str.replace(r"^CBIS-DDSM/jpeg", CBIS_JPG, regex=True); di["px"] = di.Rows * di.Columns
crop_m = di[di.SeriesDescription == "cropped images"].drop_duplicates("series").set_index("series").local
unk_s = di[di.SeriesDescription.isna()].sort_values("px").drop_duplicates("series").set_index("series").local
ser = cs["cropped image file path"].str.strip().str.split("/").str[2]
cs["crop_local"] = ser.map(crop_m).fillna(ser.map(unk_s))
lk = cs.dropna(subset=["crop_local"]).drop_duplicates("crop_local").set_index("crop_local")
for c, n in {"breast_density": "density", "subtlety": "subtlety", "assessment": "BI-RADS"}.items():
    if c in lk: d[n] = d.path.map(lk[c])

rows = []
for field in ["size_group", "density", "subtlety", "BI-RADS", "view"]:
    if field not in d: continue
    t = d.groupby(["split", field], observed=True).agg(images=("wrong", "size"), wrong=("wrong", "sum"),
                                                      error_rate=("wrong", "mean")).reset_index()
    t.insert(1, "field", field); t = t.rename(columns={field: "value"}); rows.append(t)
bd = pd.concat(rows, ignore_index=True); bd["error_rate"] = bd.error_rate.round(3)
bd.to_csv(f"{OUT}/breakdown.csv", index=False)
print("\n2-3. ERROR RATE BY GROUP (decide from VALIDATION rows):")
print(bd.pivot_table(index=["field", "value"], columns="split", values=["images", "error_rate"], observed=True).to_string())

# ---- wrong test cases: table + image grids ----
wt = d[(d.split == "test") & d.wrong].sort_values(["outcome", "p_final"])
keep = [c for c in ["outcome", "patient_id", "view", "label", "prob_malignant", "p_final", "lesion_px", "density",
                    "subtlety", "BI-RADS", "path", "processed_path"] if c in wt]
wt[keep].to_csv(f"{OUT}/wrong_cases_test.csv", index=False)
def grid(df, title, fname):
    if df.empty: print("none:", title); return
    c = 6; r = int(np.ceil(len(df) / c))
    fig, ax = plt.subplots(r, c, figsize=(2.6 * c, 2.9 * r), squeeze=False)
    for a in ax.ravel(): a.axis("off")
    for a, (_, x) in zip(ax.ravel(), df.iterrows()):
        a.imshow(cv2.imread(x.processed_path, cv2.IMREAD_GRAYSCALE), cmap="gray")
        a.set_title(f"{x.patient_id} {x.view if isinstance(x.view, str) else ''}\nown {x.prob_malignant:.2f} | fused {x.p_final:.2f}", fontsize=8)
    plt.suptitle(f"{title} (threshold {THR:.2f})", fontsize=12, fontweight="bold"); plt.tight_layout()
    plt.savefig(f"{OUT}/{fname}", dpi=150, bbox_inches="tight"); plt.show()
grid(wt[wt.outcome == "FN"], "False negatives - malignant predicted benign", "false_negatives.png")
grid(wt[wt.outcome == "FP"], "False positives - benign predicted malignant", "false_positives.png")
print("saved to", OUT, ":", sorted(os.listdir(OUT)))



# ====================================================================================================
# 8. MAMMOGRAPHY - Grad-CAM++
# ====================================================================================================

"""MG XAI"""

import os, json, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, matplotlib.pyplot as plt
from torchvision import models
from google.colab import drive
drive.mount("/content/drive")

BASE = "/content/drive/MyDrive/Splits/Preprocessing/MGPreprocessing1"
CKPT = f"{BASE}/models_v3cesm/m0_best.pth"
MV = f"{BASE}/results_v3cesm_multiview"
OUT = f"{BASE}/xai_v3"; os.makedirs(OUT, exist_ok=True)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MGSpecialistDenseNet(nn.Module):                     # same as in MG1_Training_v3_cesm
    def __init__(self, num_classes=2):
        super().__init__()
        d = models.densenet121(weights=None); self.features = d.features; self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
                                        nn.Dropout(0.4), nn.Linear(512, num_classes))
    def forward(self, x):
        self.A = self.features(x); self.A.retain_grad()        # last dense block output, kept for Grad-CAM++
        return self.classifier(self.gap(self.A).flatten(1))
model = MGSpecialistDenseNet().to(dev)
model.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=False)["model_state_dict"]); model.eval()

def gradcam_pp(img_u8, cls):
    x = torch.from_numpy(img_u8).float().div(255)[None, None].repeat(1, 3, 1, 1)
    x = ((x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)).to(dev)
    model.zero_grad(); out = model(x); prob = torch.softmax(out, 1)[0, 1].item()
    out[0, cls].backward()
    A, g = model.A.detach()[0], model.A.grad.detach()[0]                        # 1024 x 14 x 14
    g2, g3 = g ** 2, g ** 3
    alpha = g2 / (2 * g2 + (A.sum((1, 2), keepdim=True) * g3) + 1e-8)
    w = (alpha * torch.relu(g)).sum((1, 2))                                      # importance of each feature map
    cam = torch.relu((w[:, None, None] * A).sum(0)).cpu().numpy()
    cam = cv2.resize(cam, (img_u8.shape[1], img_u8.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, prob

# ---- fixed selection rule ----
J = json.load(open(f"{MV}/summary_multiview.json")); THR = float(J["threshold"])
d = pd.read_csv(f"{MV}/mg_multiview_predictions.csv"); d = d[d.split == "test"]
pp = pd.read_csv(f"{BASE}/test_split1_processed.csv")[["path", "processed_path"]]
d = d.merge(pp, on="path", how="left")
ok = d[((d.p_final > THR).astype(int) == d.label)]
cases = {"benign": ok[ok.label == 0].sort_values("p_final").iloc[0], "malignant": ok[ok.label == 1].sort_values("p_final").iloc[-1]}

nums = {}
for name, row in cases.items():
    img = cv2.imread(row.processed_path, cv2.IMREAD_GRAYSCALE)
    cls = 1 if name == "malignant" else 0
    cam, p_mal = gradcam_pp(img, cls)
    conf = p_mal if cls == 1 else 1 - p_mal
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    over = (0.55 * np.repeat(img[:, :, None], 3, 2) + 0.45 * heat).astype(np.uint8)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title(f"Original ({name})")
    im = ax[1].imshow(cam, cmap="jet", vmin=0, vmax=1); ax[1].set_title("Grad-CAM++ heat map"); plt.colorbar(im, ax=ax[1], fraction=0.046)
    ax[2].imshow(over); ax[2].set_title(f"Attention overlay - {name} confidence {conf:.2f}")
    for a in ax[:3]: a.axis("off")
    ax[3].hist(cam.ravel(), bins=50, color="#3182bd"); ax[3].set_yscale("log")
    ax[3].set_title("Attention score distribution"); ax[3].set_xlabel("Attention score"); ax[3].set_ylabel("Pixel count (log)")
    plt.tight_layout(); f = f"{OUT}/fig{18 if name == 'benign' else 19}_mg_{name}_xai.png"
    plt.savefig(f, dpi=300, bbox_inches="tight"); plt.show()
    c = cam.ravel()
    nums[name] = dict(patient_id=str(row.patient_id), view=str(row.get("view", "")), final_probability_malignant=round(float(row.p_final), 3),
                      m0_confidence=round(float(conf), 3), share_pixels_0_to_0_2=round(float((c < 0.2).mean()), 3),
                      share_pixels_0_3_to_0_7=round(float(((c >= 0.3) & (c < 0.7)).mean()), 3),
                      share_pixels_0_8_to_1=round(float((c >= 0.8).mean()), 3), pixels_0_8_to_1=int((c >= 0.8).sum()), total_pixels=int(c.size))
json.dump(nums, open(f"{OUT}/xai_numbers.json", "w"), indent=2)
print(json.dumps(nums, indent=2)); print("saved to", OUT, ":", sorted(os.listdir(OUT)))



# ====================================================================================================
# 8b. ULTRASOUND - Grad-CAM++ from the final US model (Figs 15-16)
# ====================================================================================================

# %% Ultrasound Grad-CAM++ from the FINAL US model (Figs 15-16, Section 4.6.1)
import os, json, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from torchvision import models
from google.colab import drive
drive.mount("/content/drive")

US_DIR = "/content/drive/MyDrive/Splits/Preprocessing/USPreprocessing"
US_MODEL = f"{US_DIR}/models/densenet121_model.pth"
OUT = f"{US_DIR}/xai_v3"; os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class StandardDenseNet121(nn.Module):                       # same architecture as the US training (Section 2)
    def __init__(self, n=2):
        super().__init__(); self.backbone = models.densenet121(weights=None)
        self.backbone.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, n))
    def forward(self, x):                                   # same as torchvision DenseNet, keeps the feature maps
        self.A = self.backbone.features(x)
        if self.A.requires_grad: self.A.retain_grad()      # gradients only needed for Grad-CAM++
        return self.backbone.classifier(torch.flatten(F.adaptive_avg_pool2d(F.relu(self.A), 1), 1))

model = StandardDenseNet121().to(dev)
ck = torch.load(US_MODEL, map_location=dev, weights_only=False)
sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
if not any(k.startswith("backbone.") for k in sd):
    sd = {"backbone." + k: v for k, v in sd.items()}
res = model.load_state_dict(sd, strict=False); model.eval()
print("missing keys:", res.missing_keys[:5], "| unexpected keys:", res.unexpected_keys[:5])
assert not res.missing_keys, "weights do not match the US architecture"

test = pd.read_csv(f"{US_DIR}/test_split_processed.csv")
load_x = lambda p: torch.from_numpy(np.load(os.path.join(f"{US_DIR}/test/images", os.path.basename(p))).astype(np.float32)).permute(2, 0, 1)[None].contiguous()
y = test.label.astype(str).str.lower().isin(["malignant", "1"]).astype(int).values
with torch.no_grad():
    p = np.array([torch.softmax(model(load_x(q).to(dev)), 1)[0, 1].item() for q in test.processed_path])
print(f"US test accuracy check: {((p > 0.5).astype(int) == y).mean():.4f} (paper: 0.856)")

def gradcam_pp(x, cls):
    x = x.to(dev).requires_grad_(False)
    with torch.enable_grad():
        model.zero_grad(); out = model(x); out[0, cls].backward()
    A, g = model.A.detach()[0], model.A.grad.detach()[0]
    g2, g3 = g ** 2, g ** 3
    alpha = g2 / (2 * g2 + A.sum((1, 2), keepdim=True) * g3 + 1e-8)
    w = (alpha * torch.relu(g)).sum((1, 2))
    cam = torch.relu((w[:, None, None] * A).sum(0)).cpu().numpy()
    cam = cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_CUBIC)
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

ok = (p > 0.5).astype(int) == y                            # fixed rule: most confident correct benign / malignant
cases = {"benign": int(np.where(ok & (y == 0))[0][np.argmin(p[ok & (y == 0)])]),
         "malignant": int(np.where(ok & (y == 1))[0][np.argmax(p[ok & (y == 1)])])}
nums = {}
for name, i in cases.items():
    x = load_x(test.processed_path[i]); cls = 1 if name == "malignant" else 0
    cam = gradcam_pp(x, cls); conf = p[i] if cls == 1 else 1 - p[i]
    img = x[0].permute(1, 2, 0).numpy(); img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    over = (0.55 * img + 0.45 * heat).astype(np.uint8)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    ax[0].imshow(img); ax[0].set_title(f"Original ({name})")
    im = ax[1].imshow(cam, cmap="jet", vmin=0, vmax=1); ax[1].set_title("Grad-CAM++ heat map"); plt.colorbar(im, ax=ax[1], fraction=0.046)
    ax[2].imshow(over); ax[2].set_title(f"Attention overlay - {name} confidence {conf:.2f}")
    for a in ax[:3]: a.axis("off")
    ax[3].hist(cam.ravel(), bins=50, color="#3182bd"); ax[3].set_yscale("log")
    ax[3].set_title("Attention score distribution"); ax[3].set_xlabel("Attention score"); ax[3].set_ylabel("Pixel count (log)")
    plt.tight_layout(); f = f"{OUT}/fig{15 if name == 'benign' else 16}_us_{name}_xai.png"
    plt.savefig(f, dpi=300, bbox_inches="tight"); plt.show()
    c = cam.ravel()
    nums[name] = dict(image=os.path.basename(str(test.processed_path[i])),
                      patient_id=str(test.patient_id[i]) if "patient_id" in test else "",
                      probability_malignant=round(float(p[i]), 3), confidence=round(float(conf), 3),
                      share_pixels_0_to_0_2=round(float((c < 0.2).mean()), 3),
                      share_pixels_0_3_to_0_7=round(float(((c >= 0.3) & (c < 0.7)).mean()), 3),
                      share_pixels_0_8_to_1=round(float((c >= 0.8).mean()), 3),
                      pixels_0_8_to_1=int((c >= 0.8).sum()), total_pixels=int(c.size))
json.dump(nums, open(f"{OUT}/xai_numbers.json", "w"), indent=2)
print(json.dumps(nums, indent=2)); print("saved to", OUT, ":", sorted(os.listdir(OUT)))


# ====================================================================================================
# 9. FEATURE-LEVEL FUSION
# ====================================================================================================

"""FUsion ver 3- feature level fusion"""

import os, json, math, pickle, random, datetime, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import matplotlib.pyplot as plt
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, precision_score
from scipy.stats import norm
from google.colab import drive
drive.mount("/content/drive")

ROOT = "/content/drive/MyDrive/Splits"
US_DIR = f"{ROOT}/Preprocessing/USPreprocessing";  US_MODEL = f"{US_DIR}/models/densenet121_model.pth"
HP_DIR = f"{ROOT}/Preprocessing/HistoPreprocessing"; HP_MODEL = f"{HP_DIR}/models_sec/dann_final_fixed_best.pth"
MG_FEAT = f"{ROOT}/Preprocessing/MGPreprocessing1/features_v3cesm"
OUT = f"{ROOT}/FeatureFusion_v3"; os.makedirs(OUT, exist_ok=True)
SEED, EPOCHS, LR, WD, BATCH = 42, 60, 1e-4, 1e-4, 64
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG = f"{OUT}/feature_fusion_log.txt"
def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(line)
    open(LOG, "a").write(line + "\n")
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(SEED); log("=" * 70); log("Feature-level fusion v3 | device", dev)

class StandardDenseNet121(nn.Module):
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.backbone = d
        self.backbone.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, n))
    def feats(self, x): return Fn.adaptive_avg_pool2d(Fn.relu(self.backbone.features(x)), 1).flatten(1)
class HPDANN(nn.Module):
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.features = d.features; self.gap = nn.AdaptiveAvgPool2d(1)
        self.label_classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
                                              nn.Dropout(0.4), nn.Linear(512, n))
    def feats(self, x): return self.gap(self.features(x)).flatten(1)
class NpyDS(Dataset):
    def __init__(self, csv, img_dir):
        self.d = pd.read_csv(csv); self.dir = img_dir; self.y = (self.d.label == "malignant").astype(int).values
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, os.path.basename(self.d.processed_path.iloc[i]))).astype(np.float32)
        return torch.from_numpy(x).permute(2, 0, 1), self.y[i]
def load_ckpt(m, path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    m.load_state_dict(sd, strict=False); return m.to(dev).eval()
@torch.no_grad()
def feats_of(m, ds):
    F = []
    for x, _ in tqdm(DataLoader(ds, batch_size=32, num_workers=0), leave=False):
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            F.append(m.feats(x.to(dev)).float().cpu())
    return torch.cat(F).numpy()

CACHE = f"{OUT}/features_us_hp.pkl"
if os.path.exists(CACHE):
    FT = pickle.load(open(CACHE, "rb")); log("US/HP features loaded from cache")
else:
    us_m = load_ckpt(StandardDenseNet121(), US_MODEL); hp_m = load_ckpt(HPDANN(), HP_MODEL); FT = {}
    for s in ["train", "val", "test"]:
        us_ds = NpyDS(f"{US_DIR}/{s}_split_processed.csv", f"{US_DIR}/{s}/images")
        hp_ds = NpyDS(f"{HP_DIR}/{s}_split_processed.csv", f"{HP_DIR}/{s}/images")
        FT[s] = {"US": (feats_of(us_m, us_ds), us_ds.y), "HP": (feats_of(hp_m, hp_ds), hp_ds.y)}
        log(f"  {s}: US {len(us_ds)} | HP {len(hp_ds)}")
    pickle.dump(FT, open(CACHE, "wb"))
for s in ["train", "val", "test"]:
    z = np.load(f"{MG_FEAT}/mg_{s}_features.npz", allow_pickle=True)
    FT[s]["MG"] = (z["features"], z["labels"].astype(int))
    log(f"{s}: " + " | ".join(f"{m} {len(FT[s][m][1])} ({int((FT[s][m][1] == 0).sum())}/{int((FT[s][m][1] == 1).sum())})" for m in ["US", "MG", "HP"]))
# standardise each modality with TRAIN statistics only
for m in ["US", "MG", "HP"]:
    mu, sd = FT["train"][m][0].mean(0), FT["train"][m][0].std(0) + 1e-6
    for s in FT: FT[s][m] = ((FT[s][m][0] - mu) / sd).astype(np.float32), FT[s][m][1]

def pairs(d, seed):
    r = np.random.default_rng(seed); n = {l: min((d[m][1] == l).sum() for m in ["US", "MG", "HP"]) for l in [0, 1]}
    pick = {m: np.concatenate([r.permutation(np.where(d[m][1] == l)[0])[:n[l]] for l in [0, 1]]) for m in ["US", "MG", "HP"]}
    y = np.concatenate([np.zeros(n[0], int), np.ones(n[1], int)])
    X = np.stack([d[m][0][pick[m]] for m in ["US", "MG", "HP"]], 1)          # N x 3 x 1024
    return X, y, n
Xv, yv, nv = pairs(FT["val"], SEED); Xt, yt, nt = pairs(FT["test"], SEED)
_, _, ntr = pairs(FT["train"], SEED)
log(f"tri-modal cases: train {ntr[0] + ntr[1]} per epoch ({ntr[0]}/{ntr[1]}, re-paired each epoch) | "
    f"validation {len(yv)} ({nv[0]}/{nv[1]}) | test {len(yt)} ({nt[0]}/{nt[1]})")

# %% 1. Attention fusion model, training (selection on validation AUC), test once
class AttentionFusion(nn.Module):
    def __init__(self, d=1024, n_mod=3):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))      # one score per modality stream
        self.mlp = nn.Sequential(nn.Linear(d * n_mod, 1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
                                 nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(512, 2))
    def forward(self, x):                                   # x: B x 3 x 1024
        w = torch.softmax(self.score(x).squeeze(-1), 1)     # B x 3 modality weights
        z = (x * w.unsqueeze(-1) * x.shape[1]).flatten(1)   # weighted streams, 3072
        return self.mlp(z), w
model = AttentionFusion().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
@torch.no_grad()
def run(X, y):
    model.eval(); o, w = model(torch.from_numpy(X).to(dev)); p = torch.softmax(o, 1)[:, 1].cpu().numpy()
    return p, crit(o, torch.from_numpy(y).to(dev)).item(), w.mean(0).cpu().numpy()
hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "val_auc"]}
best, BEST = -1, f"{OUT}/attention_fusion_best.pth"
for ep in range(EPOCHS):
    Xtr, ytr, _ = pairs(FT["train"], SEED + 1000 + ep); model.train(); perm = np.random.permutation(len(ytr)); L = C = 0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]; x = torch.from_numpy(Xtr[b]).to(dev); y_ = torch.from_numpy(ytr[b]).to(dev)
        o, _ = model(x); loss = crit(o, y_); opt.zero_grad(); loss.backward(); opt.step()
        L += loss.item() * len(b); C += (o.argmax(1) == y_).sum().item()
    pv, lv, _ = run(Xv, yv); auc = roc_auc_score(yv, pv)
    for k, v in zip(hist, [L / len(ytr), lv, C / len(ytr), accuracy_score(yv, (pv > .5).astype(int)), auc]): hist[k].append(v)
    if auc > best: best = auc; torch.save(model.state_dict(), BEST); flag = " * best"
    else: flag = ""
    if ep % 5 == 0 or flag: log(f"  epoch {ep + 1:02d} train acc {hist['train_acc'][-1]:.4f} loss {hist['train_loss'][-1]:.4f} | "
                               f"val acc {hist['val_acc'][-1]:.4f} auc {auc:.4f}{flag}")
model.load_state_dict(torch.load(BEST, map_location=dev))
pv, _, wv = run(Xv, yv); pt, _, wt = run(Xt, yt)
def wilson(k, n, a=0.05):
    z = norm.ppf(1 - a / 2); p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [round(max(0, c - h), 4), round(min(1, c + h), 4)]
def metrics(y, p, thr=0.5):
    pr = (p > thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel(); k, n = int((pr == y).sum()), len(y)
    return dict(n=n, accuracy=round(k / n, 4), f1=round(f1_score(y, pr), 4), precision=round(precision_score(y, pr), 4),
                sensitivity=round(tp / (tp + fn), 4), specificity=round(tn / (tn + fp), 4), auc=round(roc_auc_score(y, p), 4),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), wilson=wilson(k, n))
mv, mt = metrics(yv, pv), metrics(yt, pt)
W = dict(zip(["US", "MG", "HP"], np.round(wt, 3).tolist()))
log("VALIDATION:", mv); log("TEST (once):", mt)
log(f"learned modality attention weights (mean over test cases): {W} | validation: {dict(zip(['US', 'MG', 'HP'], np.round(wv, 3).tolist()))}")
pickle.dump(hist, open(f"{OUT}/history.pkl", "wb"))
json.dump(dict(validation=mv, test=mt, attention_weights_test=W, epochs=EPOCHS, best_val_auc=best,
               cases=dict(train_per_epoch=int(ntr[0] + ntr[1]), val=len(yv), test=len(yt))), open(f"{OUT}/summary.json", "w"), indent=2)

# Fig 11 in the paper's style
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3)); e = np.arange(len(hist["train_loss"]))
ax[0].plot(e, hist["train_loss"], label="Train Loss"); ax[0].plot(e, hist["val_loss"], label="Val Loss"); ax[0].set_title("Training and Validation Loss"); ax[0].set_ylabel("Loss")
ax[1].plot(e, hist["train_acc"], label="Train Acc"); ax[1].plot(e, hist["val_acc"], label="Val Acc"); ax[1].set_title("Training and Validation Accuracy"); ax[1].set_ylabel("Accuracy")
ax[2].bar(list(W.keys()), list(W.values()), color=["#9ecae1", "#3182bd", "#08519c"]); ax[2].set_title("Learned Modality Weights (test)"); ax[2].set_ylabel("Weight")
for a in ax[:2]: a.set_xlabel("Epoch"); a.grid(True); a.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/fig11_feature_fusion.png", dpi=300, bbox_inches="tight"); plt.show()
print(f"""# Feature-level fusion v3 - results
Cases: train {ntr[0] + ntr[1]} per epoch (re-paired), validation {len(yv)}, test {len(yt)} ({nt[0]} benign / {nt[1]} malignant)
Validation: Acc {mv['accuracy']} | AUC {mv['auc']}   (model selected on validation AUC {best:.4f})
Test: Acc {mt['accuracy']} (Wilson {mt['wilson']}) | F1 {mt['f1']} | AUC {mt['auc']} | Sens {mt['sensitivity']} | Spec {mt['specificity']}
Learned modality weights: {W}""")



# ====================================================================================================
# 10. DECISION-LEVEL FUSION and Fig 11 (unimodal confusion matrices)
# ====================================================================================================

"""Fusion ver3 - decision level fusion"""

# %% 0. Setup
import os, json, math, pickle, datetime, itertools, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt, seaborn as sns
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, precision_score, roc_curve
from scipy.stats import norm, beta
from google.colab import drive
drive.mount("/content/drive")

ROOT = "/content/drive/MyDrive/Splits"
US_DIR = f"{ROOT}/Preprocessing/USPreprocessing";  US_MODEL = f"{US_DIR}/models/densenet121_model.pth"
HP_DIR = f"{ROOT}/Preprocessing/HistoPreprocessing"; HP_MODEL = f"{HP_DIR}/models_sec/dann_final_fixed_best.pth"
MG_MV = f"{ROOT}/Preprocessing/MGPreprocessing1/results_v3cesm_multiview"
OUT = f"{ROOT}/Fusion_v3"; os.makedirs(OUT, exist_ok=True)
SEED, N_PAIRINGS, BOOT_B = 42, 100, 1000
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG = f"{OUT}/fusion_log.txt"
def log(*a):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(line)
    open(LOG, "a").write(line + "\n")
log("=" * 70); log("Fusion v3 | device", dev)
# %% 1. US and HP probabilities on their full validation and test sets (cached)
class StandardDenseNet121(nn.Module):                  # US model, same forward as in training
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.backbone = d
        self.backbone.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, n))
    def forward(self, x): return self.backbone(x)
class HPDANN(nn.Module):                               # HP DANN, label branch
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.features = d.features; self.gap = nn.AdaptiveAvgPool2d(1)
        self.label_classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
                                              nn.Dropout(0.4), nn.Linear(512, n))
    def forward(self, x): return self.label_classifier(self.gap(self.features(x)).flatten(1))
class NpyDS(Dataset):
    def __init__(self, csv, img_dir):
        self.d = pd.read_csv(csv); self.dir = img_dir; self.y = (self.d.label == "malignant").astype(int).values
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, os.path.basename(self.d.processed_path.iloc[i]))).astype(np.float32)
        return torch.from_numpy(x).permute(2, 0, 1), self.y[i]
def load_ckpt(m, path, must_have):
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    res = m.load_state_dict(sd, strict=False)
    bad = [k for k in m.state_dict() if k.startswith(must_have) and k in res.missing_keys]
    assert not bad, f"{path}: classifier weights NOT loaded {bad[:3]}"
    return m.to(dev).eval()
@torch.no_grad()
def probs_of(m, ds):
    P = []
    for x, _ in tqdm(DataLoader(ds, batch_size=32, num_workers=2), leave=False):
        P.append(torch.softmax(m(x.to(dev)).float(), 1)[:, 1].cpu())
    return torch.cat(P).numpy()
CACHE = f"{OUT}/us_hp_probs.pkl"
if os.path.exists(CACHE):
    MP = pickle.load(open(CACHE, "rb")); log("US/HP probabilities loaded from cache")
else:
    us_m = load_ckpt(StandardDenseNet121(), US_MODEL, "backbone.classifier")
    hp_m = load_ckpt(HPDANN(), HP_MODEL, "label_classifier")
    MP = {}
    for s in ["val", "test"]:
        us_ds = NpyDS(f"{US_DIR}/{s}_split_processed.csv", f"{US_DIR}/{s}/images")
        hp_ds = NpyDS(f"{HP_DIR}/{s}_split_processed.csv", f"{HP_DIR}/{s}/images")
        MP[s] = {"US": (probs_of(us_m, us_ds), us_ds.y), "HP": (probs_of(hp_m, hp_ds), hp_ds.y)}
    pickle.dump(MP, open(CACHE, "wb"))

# MG final: one row per lesion (the two views of a lesion share the same averaged probability)
J = json.load(open(f"{MG_MV}/summary_multiview.json")); MG_THR = float(J["threshold"])
mg = pd.read_csv(f"{MG_MV}/mg_multiview_predictions.csv")
for s in ["val", "test"]:
    x = mg[mg.split == s].drop_duplicates("lesion")
    MP[s]["MG"] = (x.p_final.values, x.label.values.astype(int))
THR = {"US": 0.5, "HP": 0.5, "MG": MG_THR}             # each modality's own decision threshold
log(f"MG threshold (validation, multi-view) {MG_THR:.3f}; US and HP 0.5")

# ---- metrics ----
def wilson(k, n, a=0.05):
    z = norm.ppf(1 - a / 2); p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [round(max(0, c - h), 4), round(min(1, c + h), 4)]
def clopper(k, n, a=0.05):
    return [round(0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1), 4), round(1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k), 4)]
def boot(y, pr, B=BOOT_B, seed=SEED):
    r = np.random.default_rng(seed); a = [accuracy_score(y[i], pr[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(B))]
    return [round(float(np.mean(a)), 4), round(float(np.std(a, ddof=1)), 4), round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
def metrics(y, p, thr):
    pr = (np.asarray(p) > thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel(); k, n = int((pr == y).sum()), len(y)
    return dict(n=n, threshold=round(float(thr), 3), accuracy=round(k / n, 4), f1=round(f1_score(y, pr, zero_division=0), 4),
                precision=round(precision_score(y, pr, zero_division=0), 4), sensitivity=round(tp / (tp + fn), 4) if tp + fn else np.nan,
                specificity=round(tn / (tn + fp), 4) if tn + fp else np.nan,
                auc=round(roc_auc_score(y, p), 4) if len(set(y)) > 1 and len(set(np.round(p, 6))) > 2 else np.nan,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), wilson=wilson(k, n), clopper_pearson=clopper(k, n), bootstrap=boot(y, pr))
def youden(y, p):
    f, t, th = roc_curve(y, p); return float(np.clip(th[np.argmax(t - f)], 0.05, 0.95))

# ---- full single-modality test results (Table 13: every modality on its FULL test set) ----
full = pd.DataFrame([dict(modality=m, **metrics(MP["test"][m][1], MP["test"][m][0], THR[m])) for m in ["US", "MG", "HP"]])
full.to_csv(f"{OUT}/table13_full_test.csv", index=False)
log("TABLE 13 - each modality on its FULL test set (MG: one row per lesion here; the image-level MG result is 83.0%):\n"
    + full[["modality", "n", "accuracy", "f1", "precision", "specificity", "sensitivity", "auc", "tn", "fp", "fn", "tp"]].to_string(index=False))
# %% 2-4. Label-matched tri-modal cases, weights chosen on VALIDATION, applied once to TEST
def pairs(d, seed):
    r = np.random.default_rng(seed); n = {l: min((d[m][1] == l).sum() for m in ["US", "MG", "HP"]) for l in [0, 1]}
    pick = {m: np.concatenate([r.permutation(np.where(d[m][1] == l)[0])[:n[l]] for l in [0, 1]]) for m in ["US", "MG", "HP"]}
    y = np.concatenate([np.zeros(n[0], int), np.ones(n[1], int)])
    P = {m: d[m][0][pick[m]] for m in pick}
    for m in pick: assert (d[m][1][pick[m]] == y).all()
    return P, y, n
stack = lambda P: np.vstack([P["US"], P["MG"], P["HP"]]).T
def majority(P): return ((np.vstack([P[m] > THR[m] for m in ["US", "MG", "HP"]]).sum(0)) >= 2).astype(float)

Pv, yv, nv = pairs(MP["val"], SEED); Pt, yt, nt = pairs(MP["test"], SEED)
log(f"fusion sets: validation {len(yv)} ({nv[0]} benign / {nv[1]} malignant) | test {len(yt)} ({nt[0]} / {nt[1]})")

# weights and thresholds: VALIDATION only
grid = [w for w in itertools.product(np.round(np.arange(0, 1.01, 0.1), 1), repeat=3) if abs(sum(w) - 1) < 1e-9 and min(w) > 0]
rows = []
for w in grid:
    p = stack(Pv) @ np.array(w); t = youden(yv, p)
    rows.append(dict(w_US=w[0], w_MG=w[1], w_HP=w[2], threshold=round(t, 3), val_accuracy=accuracy_score(yv, (p > t).astype(int)),
                     val_auc=roc_auc_score(yv, p)))
gtab = pd.DataFrame(rows).sort_values(["val_accuracy", "val_auc"], ascending=False).reset_index(drop=True)
gtab.to_csv(f"{OUT}/table12_validation_weight_grid.csv", index=False)
W = gtab.loc[0, ["w_US", "w_MG", "w_HP"]].values.astype(float); T_W = float(gtab.loc[0, "threshold"])
accs = np.array([accuracy_score(MP["val"][m][1], (MP["val"][m][0] > THR[m]).astype(int)) for m in ["US", "MG", "HP"]])
W_S = accs / accs.sum(); T_S = youden(yv, stack(Pv) @ W_S)
json.dump(dict(weighted=W.tolist(), weighted_threshold=T_W, smart=W_S.round(4).tolist(), smart_threshold=T_S,
               modality_thresholds=THR), open(f"{OUT}/frozen_weights.json", "w"), indent=2)
log(f"FROZEN on validation | weighted voting w(US,MG,HP) = {W.tolist()} thr {T_W:.3f} | "
    f"smart weights = {W_S.round(4).tolist()} thr {T_S:.3f}\nTop of validation grid (Table 12):\n" + gtab.head(8).round(4).to_string(index=False))

def evaluate(P, y):
    out = {m: metrics(y, P[m], THR[m]) for m in ["US", "MG", "HP"]}
    out["Majority voting"] = metrics(y, majority(P), 0.5)
    out["Weighted voting"] = metrics(y, stack(P) @ W, T_W)
    out["Smart weighted"] = metrics(y, stack(P) @ W_S, T_S)
    return out
val_res, test_res = evaluate(Pv, yv), evaluate(Pt, yt)
tab = pd.DataFrame([dict(method=k, **v) for k, v in test_res.items()])
tab.to_csv(f"{OUT}/table15_test.csv", index=False)
pd.DataFrame([dict(method=k, **v) for k, v in val_res.items()]).to_csv(f"{OUT}/validation_results.csv", index=False)
log("VALIDATION (fusion set):\n" + pd.DataFrame([dict(method=k, accuracy=v["accuracy"], auc=v["auc"]) for k, v in val_res.items()]).to_string(index=False))
log("TEST (frozen weights and thresholds, applied once) - Table 15:\n"
    + tab[["method", "n", "accuracy", "f1", "auc", "sensitivity", "specificity", "wilson", "clopper_pearson", "bootstrap"]].to_string(index=False))
a, b, c = [test_res[m]["accuracy"] for m in ["US", "MG", "HP"]]
p_maj = a * b * c + a * b * (1 - c) + a * (1 - b) * c + (1 - a) * b * c
log(f"Equation 7: expected majority accuracy under conditional independence P_maj = {p_maj:.4f} (a={a} US, b={b} MG, c={c} HP)")

# robustness: the same frozen weights on 100 different random pairings of the test set
rob = []
for s in range(N_PAIRINGS):
    P, y, _ = pairs(MP["test"], SEED + 1 + s)
    rob.append({"Majority voting": accuracy_score(y, majority(P)),
                "Weighted voting": accuracy_score(y, (stack(P) @ W > T_W).astype(int)),
                "Smart weighted": accuracy_score(y, (stack(P) @ W_S > T_S).astype(int))})
rob = pd.DataFrame(rob); rob.to_csv(f"{OUT}/robustness_100_pairings.csv", index=False)
log("robustness over 100 random test pairings (mean +- SD, 2.5-97.5%):\n" + pd.DataFrame(
    {k: [f"{rob[k].mean():.4f} +- {rob[k].std():.4f} ({rob[k].quantile(.025):.4f}-{rob[k].quantile(.975):.4f})"] for k in rob}).T.to_string(header=False))
# %% 5. Figures in the paper's style (Fig 14: confusion matrices + ROC; Fig 15: single vs fusion)
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for a_, (k, p, t) in zip(ax[:2], [("Weighted Voting", stack(Pt) @ W, T_W), ("Smart Weighted", stack(Pt) @ W_S, T_S)]):
    sns.heatmap(confusion_matrix(yt, (p > t).astype(int)), annot=True, fmt="d", cmap="Blues", ax=a_,
                annot_kws={"fontsize": 13, "fontweight": "bold"}, xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
    a_.set_title(f"Confusion Matrix - {k} (Test)"); a_.set_xlabel("Predicted"); a_.set_ylabel("True")
for k, p in [("Weighted voting", stack(Pt) @ W), ("Smart weighted", stack(Pt) @ W_S)] + [(m, Pt[m]) for m in ["US", "MG", "HP"]]:
    f_, t_, _ = roc_curve(yt, p); ax[2].plot(f_, t_, label=f"{k} (AUC={roc_auc_score(yt, p):.3f})")
ax[2].plot([0, 1], [0, 1], "k--"); ax[2].legend(fontsize=8); ax[2].set_title("ROC - Test Set (Decision Level Fusion)")
ax[2].set_xlabel("False Positive Rate"); ax[2].set_ylabel("True Positive Rate")
plt.tight_layout(); plt.savefig(f"{OUT}/fig14_fusion_cm_roc.png"); plt.show()
plt.figure(figsize=(8, 4.5)); names = ["US", "MG", "HP", "Majority voting", "Weighted voting", "Smart weighted"]
vals = [test_res[n]["accuracy"] for n in names]
bars = plt.bar(names, vals, color=["#9ecae1"] * 3 + ["#3182bd"] * 3)
for b_, v in zip(bars, vals): plt.text(b_.get_x() + b_.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
plt.ylim(0.5, 1.02); plt.ylabel("Test accuracy"); plt.title("Single modality vs fusion (test)"); plt.xticks(rotation=20)
plt.tight_layout(); plt.savefig(f"{OUT}/fig15_single_vs_fusion.png"); plt.show()

md = f"""# Fusion v3 (US + final MG + HP) - results
Fusion sets (label-matched, synthetic): validation {len(yv)} ({nv[0]} benign / {nv[1]} malignant), test {len(yt)} ({nt[0]} / {nt[1]})
Frozen on validation: weighted voting w(US, MG, HP) = {W.tolist()}, threshold {T_W:.3f}; smart weights {W_S.round(4).tolist()}, threshold {T_S:.3f}
{tab[['method','n','accuracy','f1','auc','sensitivity','specificity','wilson']].to_markdown(index=False)}
P_maj (conditional independence) = {p_maj:.4f}
Robustness (100 random test pairings): {', '.join(f"{k} {rob[k].mean():.4f} +- {rob[k].std():.4f}" for k in rob)}
Table 13 (full test sets): see table13_full_test.csv
"""
open(f"{OUT}/summary_fusion.md", "w").write(md); print(md); log("END")


# %% Fig 11 - unimodal confusion matrices (US, HP: full test sets; MG: final multi-view model, image level)
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
MV = f"{ROOT}/Preprocessing/MGPreprocessing1/results_v3cesm_multiview"
thr = float(json.load(open(f"{MV}/summary_multiview.json"))["threshold"])
d = pd.read_csv(f"{MV}/mg_multiview_predictions.csv"); d = d[d.split == "test"]
pr = (d.p_final > thr).astype(int)
mg = [[int(((d.label == 0) & (pr == 0)).sum()), int(((d.label == 0) & (pr == 1)).sum())],
      [int(((d.label == 1) & (pr == 0)).sum()), int(((d.label == 1) & (pr == 1)).sum())]]
f = pd.read_csv(f"{OUT}/table13_full_test.csv").set_index("modality")
cm = lambda m: [[int(f.loc[m, "tn"]), int(f.loc[m, "fp"])], [int(f.loc[m, "fn"]), int(f.loc[m, "tp"])]]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
for a, (t, c) in zip(ax, [("Ultrasound", cm("US")), ("Mammography", mg), ("Histopathology", cm("HP"))]):
    sns.heatmap(np.array(c), annot=True, fmt="d", cmap="Blues", cbar=(t == "Histopathology"), ax=a,
                xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"],
                annot_kws={"size": 14, "weight": "bold"})
    a.set_title(t, fontsize=14, fontweight="bold"); a.set_xlabel("Predicted Label"); a.set_ylabel("True Label")
plt.tight_layout(); plt.savefig(f"{OUT}/fig11_confusion_unimodal.png", dpi=300, bbox_inches="tight"); plt.show()
print("MG (TN, FP, FN, TP):", mg[0] + mg[1])



# ====================================================================================================
# 11. INFERENCE TIME AND MODEL SIZE (Table 12)
# ====================================================================================================

# Table 12 - inference time per image (batch size 1)
import os, time, numpy as np, pandas as pd, cv2, torch, torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import models
torch.set_flush_denormal(True)                      # avoid slow near-zero numbers on CPU
from google.colab import drive
drive.mount("/content/drive")

ROOT = "/content/drive/MyDrive/Splits"
US_DIR = f"{ROOT}/Preprocessing/USPreprocessing";  US_MODEL = f"{US_DIR}/models/densenet121_model.pth"
HP_DIR = f"{ROOT}/Preprocessing/HistoPreprocessing"; HP_MODEL = f"{HP_DIR}/models_sec/dann_final_fixed_best.pth"
MG_DIR = f"{ROOT}/Preprocessing/MGPreprocessing1";   MG_MODELS = [f"{MG_DIR}/models_v3cesm/m{k}_best.pth" for k in range(3)]
OUT = f"{ROOT}/InferenceTime_v3"; os.makedirs(OUT, exist_ok=True)
N_IMAGES, WARMUP = 200, 20
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = torch.cuda.is_available()

class StandardDenseNet121(nn.Module):
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.backbone = d
        self.backbone.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.4), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, n))
    def forward(self, x): return self.backbone(x)
class HPDANN(nn.Module):
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.features = d.features; self.gap = nn.AdaptiveAvgPool2d(1)
        self.label_classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(512, n))
    def forward(self, x): return self.label_classifier(self.gap(self.features(x)).flatten(1))
class MGNet(nn.Module):
    def __init__(self, n=2):
        super().__init__(); d = models.densenet121(weights=None); self.features = d.features; self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(512, n))
    def forward(self, x): return self.classifier(self.gap(self.features(x)).flatten(1))
def load(m, path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    m.load_state_dict(sd, strict=False); return m.to(dev).eval()

def npy_images(d, n):
    df = pd.read_csv(f"{d}/test_split_processed.csv").head(n)
    return [torch.from_numpy(np.load(os.path.join(f"{d}/test/images", os.path.basename(p))).astype(np.float32)).permute(2, 0, 1)[None].contiguous()
            for p in df.processed_path]
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def mg_images(n):
    df = pd.read_csv(f"{MG_DIR}/test_split1_processed.csv").head(n)
    return [((torch.from_numpy(cv2.imread(p, cv2.IMREAD_GRAYSCALE)).float().div(255)[None, None].repeat(1, 3, 1, 1)) - MEAN) / STD
            for p in df.processed_path]
us_x, hp_x, mg_x = npy_images(US_DIR, N_IMAGES), npy_images(HP_DIR, N_IMAGES), mg_images(N_IMAGES)
us_m, hp_m = load(StandardDenseNet121(), US_MODEL), load(HPDANN(), HP_MODEL)
mg_ms = [load(MGNet(), p) for p in MG_MODELS]
BLACK = [-m / s for m, s in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]

@torch.no_grad()
def mg_full(x):
    views = [x, torch.flip(x, [3]), TF.rotate(x, 5.0, fill=BLACK), TF.rotate(x, -5.0, fill=BLACK)]
    return torch.stack([torch.softmax(m(v), 1)[:, 1] for m in mg_ms for v in views]).mean()
def sync():
    if dev.type == "cuda": torch.cuda.synchronize()
@torch.no_grad()
def time_it(fn, xs):
    for x in xs[:WARMUP]: fn(x.to(dev))
    t = []
    for x in xs:
        x = x.to(dev); sync(); s = time.perf_counter(); fn(x); sync()
        t.append((time.perf_counter() - s) * 1000)
    return np.array(t)
runs = {"Ultrasound": time_it(lambda x: us_m(x), us_x),
        "Mammography (one model)": time_it(lambda x: mg_ms[0](x), mg_x),
        "Mammography (3 models x 4 views, reported)": time_it(mg_full, mg_x),
        "Histopathology": time_it(lambda x: hp_m(x), hp_x)}
rows = []
for k, t in runs.items():
    q1, q3 = np.percentile(t, [25, 75])
    rows.append(dict(Modality=k, n=len(t), mean=round(t.mean(), 1), sd=round(t.std(ddof=1), 1), median=round(np.median(t), 1),
                     iqr=f"{q1:.1f}-{q3:.1f}", max=round(t.max(), 1)))
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/table12_inference_v2.csv", index=False)
print(tab.to_string(index=False))
print("\nLaTeX rows:")
for r in rows: print(f"{r['Modality']} & {r['mean']} $\\pm$ {r['sd']} & {r['median']} & {r['iqr'].replace('-', '--')} & {r['max']} \\\\")
hw = torch.cuda.get_device_name(0) if dev.type == "cuda" else f"CPU ({os.cpu_count()} threads)"
print(f"\nHardware: {hw} | batch size 1 | {WARMUP} warm-up passes")

import os
from google.colab import drive; drive.mount("/content/drive")
P = "/content/drive/MyDrive/Splits/Preprocessing"
files = {"US DenseNet-121": f"{P}/USPreprocessing/models/densenet121_model.pth",
         "HP DenseNet-121 + DANN": f"{P}/HistoPreprocessing/models_sec/dann_final_fixed_best.pth",
         **{f"MG DenseNet-121 m{k}": f"{P}/MGPreprocessing1/models_v3cesm/m{k}_best.pth" for k in range(3)},
         "Feature-fusion network": "/content/drive/MyDrive/Splits/FeatureFusion_v3/attention_fusion_best.pth"}
for k, f in files.items():
    print(f"{k}: {os.path.getsize(f)/1e6:.1f} MB" if os.path.exists(f) else f"{k}: not found")
