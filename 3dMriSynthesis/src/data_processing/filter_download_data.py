def filter_curl_commands(input_file, output_file, dataset):
    """
    Filter curl commands from a shell script file to keep only commands that download files
    with specific extensions.

    Args:
    input_file (str): The path to the input shell script file.
    output_file (str): The path to the output shell script file.
    """
    if dataset not in ['leipzig', 'NIMH']:
        raise ValueError('Dataset not found: %s' % dataset)
    
    if dataset == 'NIMH':
        required_types = ['T2w.nii.gz', 'T2w.json', 'T1w.nii.gz', 'T1w.json', 'FLAIR.nii.gz', 'FLAIR.json']
    
    if dataset == 'leipzig':
        required_types = ['highres_FLAIR.nii.gz', 'T2w.nii.gz', 'T1w.nii.gz']

    # Initialize a dictionary to store curl commands by subject
    subjects = {}

    # Read the input file
    with open(input_file, 'r') as file:
        for line in file:
            # Assuming each curl command contains a path that includes the subject ID as a subdirectory
            if 'curl' in line:
                file_name = line.split(' ')[-1].strip('\n')
                parts = file_name.split('/')
                # Example path: /path/to/subjectID/modality/file
                # Adjust indexing depending on your actual URL structure
                subject_id = parts[0]  # Adjust index as per your URL path structure
                # Initialize subject entry if not already present

                if subject_id not in subjects:
                    subjects[subject_id] = {'commands': [], 'types': set()}

                for req_type in required_types:
                    if req_type in file_name:
                        subjects[subject_id]['types'].add(req_type)
                        # Store the command and update the types found
                        subjects[subject_id]['commands'].append(line)

    valid_subjects = {}
    # Write the valid curl commands to the output file
    with open(output_file, 'w') as output:
        for subject, details in subjects.items():
            # Check if all required types are present for this subject
            if len(details['types']) == len(required_types):
                valid_subjects[subject] = details
                for command in details['commands']:
                    output.write(command)

    return valid_subjects

if __name__ == '__main__':
    # Specify the path of the shell script file to be filtered and the output file path
    input_file_path = "/Users/Work/Desktop/T1w_Flair_to_T2w_synthesis/src/scripts/download_leipzig_data.sh"
    output_file_path = "/Users/Work/Desktop/T1w_Flair_to_T2w_synthesis/src/scripts/download_leipzig_data_filtered.sh"

    # Call the function with the file paths
    valid_subjects = filter_curl_commands(input_file_path, output_file_path, dataset = 'leipzig')

    print(f"Found {len(valid_subjects.keys())} subjects with all required scans.")