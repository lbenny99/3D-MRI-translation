import os
import subprocess
import argparse

reg_script ="/Users/Work/Desktop/T1w_Flair_to_T2w_synthesis/src/registration/register.sh"
os.environ["reg_script"] = reg_script

# Base directory containing the subject subdirectories
# Parse command-line arguments
parser = argparse.ArgumentParser(description='Register T1w, T2w, and FLAIR images.')
parser.add_argument('data_dir', type=str, help='Path to Data')
parser.add_argument('output_dir', type=str, help='Directory to save registered images.')
parser.add_argument('template_path', type=str, help='Directory to template.')
args = parser.parse_args()

# Path to the MNI standard brain image
mni_standard_brain = args.template_path

# Ensure the output directory exists
# Ensure the output directory exists
if not os.path.exists(args.output_dir):
    os.makedirs(args.output_dir, exist_ok=True)

# Function to find specific image types within a directory
def find_images(subject_directory, image_type):
    for root, dirs, files in os.walk(subject_directory):
        for file in files:
            file_info = file.split('_')
            file_type = file_info[-1]
            im_type = file_info[-2]
            if im_type == 'part-phase':
                continue
            if file.endswith(('.nii', '.nii.gz')) and image_type in file_type:
                return os.path.join(root, file)
    return None

for subject in os.listdir(args.data_dir):
    subject_path = os.path.join(args.data_dir, subject)
    if os.path.isdir(subject_path):
        # Find images
        images = {
            "T1w": find_images(subject_path, "T1w"),
            "T2w": find_images(subject_path, "T2starw"),
            "FLAIR": find_images(subject_path, "FLAIR")
        }

        subject_output_dir = os.path.join(args.output_dir, subject)
        if all(images.values()) and not os.path.isdir(subject_output_dir):
            print('Now registering: ',subject_path)
            # Prepare output directory for the subject
            cmd = f"{reg_script} {images['T1w']} {images['T2w']} {images['FLAIR']} {subject_output_dir}"
            os.system(cmd)

        elif os.path.isdir(subject_output_dir):
            print(f"Subject {subject} already exists, skipping...")
        else:
            print(f"Could not find all required images for subject {subject}")