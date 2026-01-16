import csv
import argparse

def filter_subjects(input_csv, output_csv, scan_types, max_subjects=None):
    """
    Filters subjects by ensuring all desired scan types are present, allowing for partial matches,
    and writes their IDs to an output CSV file with only one column for Subject IDs.

    Parameters:
    - input_csv: Path to the input CSV file containing subjects and their scan types.
    - output_csv: Path to the output CSV file for filtered subjects' IDs.
    - scan_types: List of scan types to filter by, requiring all to be present for a match.
    - max_subjects: Optional; maximum number of subjects to include in the output.
    """
    filtered_subject_ids = []

    # Read the input CSV and filter subjects
    with open(input_csv, mode='r') as infile:
        reader = csv.DictReader(infile)
        for row in reader:
            subject_scan_types = row['Scans'].split(',')  # Adjust delimiter based on your data
            # Check that all desired scan types are present in the subject's scan types
            if all(any(scan_type.lower() in subject_scan.lower() for subject_scan in subject_scan_types) for scan_type in scan_types):
                filtered_subject_ids.append(row['MR ID'])  # Adjust the key based on your actual column name
                if max_subjects and len(filtered_subject_ids) >= max_subjects:
                    break
    
    # Write the filtered subject IDs to the output CSV
    with open(output_csv, mode='w', newline='') as outfile:
        writer = csv.writer(outfile)
        for subject_id in filtered_subject_ids:
            writer.writerow([subject_id])

if __name__ == "__main__":
    # Set up the argument parser
    parser = argparse.ArgumentParser(description="Filter subjects by ensuring all desired scan types are present, allowing for partial matches, and output only their IDs.")
    parser.add_argument("input_csv", help="Input CSV file path.")
    parser.add_argument("output_csv", help="Output CSV file path for filtered subjects' IDs.")
    parser.add_argument("scan_types", help="Comma-separated list of scan types to filter by, requiring all to be present for a match.")
    parser.add_argument("--max_subjects", type=int, help="Maximum number of subjects to include in the output.", default=None)

    # Parse the arguments
    args = parser.parse_args()

    # Split the scan_types argument into a list
    scan_types_list = [scan_type.strip().lower() for scan_type in args.scan_types.split(',')]

    # Call the function with the provided arguments
    filter_subjects(args.input_csv, args.output_csv, scan_types_list, args.max_subjects)
