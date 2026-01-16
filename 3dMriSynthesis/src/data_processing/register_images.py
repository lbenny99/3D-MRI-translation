import csv
import os
import subprocess
import argparse

# Function to find the image path
def find_image_path(subject_directory, image_type):
    for root, dirs, files in os.walk(subject_directory):
        for file in files:
            if file.endswith(('.nii', '.nii.gz')) and image_type in file:
                return os.path.join(root, file)
    return None

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Register T1w, T2w, and FLAIR images.')
parser.add_argument('csv_file_path', type=str, help='Path to the CSV file containing subject IDs.')
parser.add_argument('base_image_path', type=str, help='Base path to the subject images.')
parser.add_argument('output_directory', type=str, help='Directory to save registered images.')
args = parser.parse_args()

# Ensure the output directory exists
if not os.path.exists(args.output_directory):
    os.makedirs(args.output_directory)

# Log file path
log_file_path = os.path.join(args.output_directory, 'registration_log.txt')

# Function to log messages
def log_message(message):
    with open(log_file_path, 'a') as log_file:
        log_file.write(message + '\n')

# Read the subject IDs from the CSV file
with open(args.csv_file_path, mode='r') as csv_file:
    csv_reader = csv.reader(csv_file)
    for row in csv_reader:
        subject_id = row[0]
        
        subject_directory = os.path.join(args.base_image_path, subject_id)
        
        # Find images
        t1_image_path = find_image_path(subject_directory, 'T1w')
        t2_image_path = find_image_path(subject_directory, 'T2w')
        flair_image_path = find_image_path(subject_directory, 'FLAIR')
        
        if not t1_image_path or not flair_image_path or not t2_image_path:
            log_message(f'Could not find all required images for subject {subject_id}. Skipping registration.')
            continue
        
        # Logging the filenames used for registration
        log_message(f'Using T1w image: {t1_image_path}, T2w image: {t2_image_path}, and FLAIR image: {flair_image_path} for subject {subject_id}')
        
        # Example of handling T1w to FLAIR registration, adjust as necessary for T2w, etc.
        output_image_path = os.path.join(args.output_directory, f'{subject_id}_T1w_registered_to_FLAIR.nii.gz')
        
        # Construct the FSL flirt command for T1w to FLAIR
        flirt_command = f'flirt -in {t1_image_path} -ref {flair_image_path} -out {output_image_path} -omat {args.output_directory}/{subject_id}_T1w_to_FLAIR_matrix.mat'
        
        # Execute the command and log the output
        try:
            result = subprocess.run(flirt_command, check=True, shell=True, text=True, capture_output=True)
            log_message(f'Registration (T1w to FLAIR) completed for subject {subject_id}. Output:\n{result.stdout}\n')
            print(f'Registration (T1w to FLAIR) completed for subject {subject_id}')
        except subprocess.CalledProcessError as e:
            error_message = f'Error during registration (T1w to FLAIR) for subject {subject_id}: {e}\n{e.stderr}'
            log_message(error_message)
            print(error_message)

log_message("All registrations completed.")
