import os
import csv
import nibabel as nib
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Find voxel dimensions of a dataset')
parser.add_argument('root_dir', type=str, help='Base path to the subject images.')
args = parser.parse_args()

def get_voxel_dimensions(file_path):
    """
    Extract voxel dimensions from a NIfTI file.

    Args:
    file_path (str): Path to the NIfTI file.

    Returns:
    tuple: Voxel dimensions as (x, y, z).
    """
    img = nib.load(file_path)
    hdr = img.header
    return hdr.get_zooms()[:3]

def scan_directory_for_nii(directory):
    """
    Scan a directory structured by subject subdirectories for NIfTI files and generate a CSV
    file with voxel dimensions for FLAIR, T1w, and T2w images.

    Args:
    directory (str): The root directory to scan.
    """
    # Define the CSV file headers
    headers = ['Subject', 'FLAIR Dimensions', 'T1w Dimensions', 'T2w Dimensions']
    # Create a CSV file
    csv_path = os.path.join(directory, 'output_voxel_dimensions.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(headers)

        # Walk through the root directory to access each subject subdirectory
        for subject_dir in os.listdir(directory):
            subject_path = os.path.join(directory, subject_dir)
            if os.path.isdir(subject_path):  # Ensure it's a directory
                # Initialize dimension storage for each subject
                dimensions = {'FLAIR': '', 'T1w': '', 'T2w': ''}
                # Traverse the subject's directory
                for root, dirs, files in os.walk(subject_path):
                    for file in files:
                        if file.endswith('.nii.gz'):
                            file_path = os.path.join(root, file)
                            if 'FLAIR' in file:
                                dimensions['FLAIR'] = get_voxel_dimensions(file_path)
                            elif 'T1w' in file:
                                dimensions['T1w'] = get_voxel_dimensions(file_path)
                            elif 'T2w' in file:
                                dimensions['T2w'] = get_voxel_dimensions(file_path)
                # Record the found dimensions for this subject
                if any(dimensions.values()):
                    writer.writerow([subject_dir, dimensions['FLAIR'], dimensions['T1w'], dimensions['T2w']])


if __name__ == '__main__':
    # Specify the path of the base directory to scan
    base_directory = args.root_dir

    scan_directory_for_nii(base_directory)