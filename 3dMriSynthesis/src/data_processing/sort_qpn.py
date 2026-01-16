import pandas as pd
import numpy as np
import argparse
import os
import shutil
import csv

def is_patient(patient_tags, group):
    for tag in patient_tags:
        if tag in group:
            return True 
    return False

def sort_subjects(args):
    # Create the destination directories if they don't exist
    control_dir = os.path.join(args.dest_parent_dir, 'control')
    patient_dir = os.path.join(args.dest_parent_dir, 'patient')

    os.makedirs(control_dir, exist_ok=True)
    os.makedirs(patient_dir, exist_ok=True)
    
    # Read the CSV file
    df = pd.read_csv(args.csv_file)
    
    # Remove duplicate subjects, keeping the first occurrence
    df = df.dropna(subset = args.group_tag)

    df = df.drop_duplicates(subset=args.id_tag)
    
    for _ , row in df.iterrows():
        subject = str(row[args.id_tag])
        group = str(row[args.group_tag])

        print(group)
        
        # Determine the source and destination paths
        src_subject_dir = os.path.join(args.src_parent_dir, f'sub-{subject}')
        if args.control_tag in group:
            dest_subject_dir = os.path.join(control_dir, f'sub-{subject}')
        elif is_patient(args.patient_tags, group):
            dest_subject_dir = os.path.join(patient_dir, f'sub-{subject}')
        else:
            dest_subject_dir = os.path.join('unknown_group', f'sub-{subject}')
            print(f"Unknown diagnosis for subject {subject}: {group}")
        
        # Move the subject directory
        if os.path.exists(src_subject_dir):
            shutil.move(src_subject_dir, dest_subject_dir)
            print(f"Moved {subject} to {group} directory.")
        else:
            print(f"Subject directory {src_subject_dir} does not exist.")

if __name__ == "__main__":

    argparser = argparse.ArgumentParser(description="Sorts QPN subjects into control and patient groups.")
    argparser.add_argument('csv_file', type=str, help = 'Path to subject csv file. Must contain columns for subject ID and group_at_screening')
    argparser.add_argument('dest_parent_dir', type = str, help = 'Path to destination directory.')
    argparser.add_argument('src_parent_dir', type = str, help = 'Path to source directory.')
    argparser.add_argument('--id_tag', type = str, default = 'participant_id')
    argparser.add_argument('--group_tag', type = str, default = 'group_at_screening')
    argparser.add_argument('--control_tag', type = str, default = 'control')
    argparser.add_argument('--patient_tags', type = str, 
                           default = ['PD','PPs'])
    args = argparser.parse_args()
    
    sort_subjects(args)
