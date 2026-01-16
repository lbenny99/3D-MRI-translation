#!/bin/bash

# Check if the correct number of arguments are passed
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <T1w_image_path> <T2w_image_path> <FLAIR_image_path> <output_directory>"
    exit 1
fi

# Assign arguments to variables
T1w_image_path=$1
T2w_image_path=$2
FLAIR_image_path=$3
output_directory=$4

# Ensure output directory exists, if not create it
mkdir -p "$output_directory"

# Change directory to the output directory
cd "$output_directory" || exit

# Perform linear registration of T1w to MNI space
flirt -in "$T1w_image_path" -ref "$FSLDIR/data/standard/MNI152_T1_2mm.nii.gz" -dof 12 -out T1toMNIlin -omat T1toMNIlin.mat
echo "Linear done!"

# Perform non-linear registration of T1w to MNI space
fnirt --in="$T1w_image_path" --aff=T1toMNIlin.mat --config=T1_2_MNI152_2mm.cnf --iout=T1toMNInonlin --cout=T1toMNI_coef --fout=T1toMNI_warp
echo "Non-Linear done!"

flirt -in "$T2w_image_path" -ref "$T1w_image_path" -dof 6 -cost mutualinfo -omat T2toT1_MI.mat -out T2toT1_MI
echo "T2toT1 done!"

applywarp -i "$T2w_image_path" -r "$FSLDIR/data/standard/MNI152_T1_1mm.nii.gz" --premat=T2toT1_MI.mat -w T1toMNI_warp.nii.gz -o T2toMNI.nii.gz
echo "T2toMNI done!"

#Apply to FLAIR
flirt -in "$FLAIR_image_path" -ref "$T1w_image_path" -dof 6 -cost mutualinfo -omat FLAIRtoT1_MI.mat -out FLAIRtoT1_MI
echo "FLAIRtoT1 done!"

applywarp -i "$FLAIR_image_path" -r "$FSLDIR/data/standard/MNI152_T1_1mm.nii.gz" --premat=FLAIRtoT1_MI.mat -w T1toMNI_warp.nii.gz -o FLAIRtoMNI.nii.gz
echo "FLAIRtoMNI done!"

#High res T1
applywarp -i "$T1w_image_path" -r $FSLDIR/data/standard/MNI152_T1_1mm.nii.gz -w T1toMNI_warp.nii.gz -o T1toMNI.nii.gz
echo "T1 to MNI DOne"

echo "Registration to MNI space completed."
