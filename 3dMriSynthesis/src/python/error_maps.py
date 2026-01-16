import torch
from torch.utils.data import DataLoader
from utils import MRIImagesDataset
from models import UNet
import nibabel as nib
import numpy as np
import os
from scipy.stats import ttest_ind
from scipy.stats import mannwhitneyu
from scipy.stats import false_discovery_control as fdc

#Function to load error maps for a group
def get_error_maps(data_dir, model, device):
    subjects = os.listdir(data_dir)
    error_maps = []

    for subject in subjects:
        print(f"Processing subject: {subject}")

        # Define the paths for FLAIR, T1, and T2 images for the current subject
        flair_path = os.path.join(data_dir, subject, 'FLAIRtoMNI.nii.gz')
        t1_path = os.path.join(data_dir, subject, 'T1toMNI.nii.gz')
        t2_path = os.path.join(data_dir, subject, 'T2toMNI.nii.gz')

        # Check if all necessary files exist for the subject
        if not all(os.path.exists(p) for p in [flair_path, t1_path, t2_path]):
            print(f"Skipping {subject} due to missing files.")
            continue

        # Create a DataLoader for the subject
        dataloader = DataLoader(MRIImagesDataset([flair_path], [t1_path], [t2_path]))
        x, y = next(iter(dataloader))  # Load the data
        input_image, target_image = x.to(device), y.to(device).unsqueeze(0)

        # Forward pass through the model
        with torch.no_grad():
            fake = model(input_image)

        # Compute the error map for this subject
        mse_map = (target_image - fake)**2
        mse_map = mse_map.squeeze(0).squeeze(0)  # Remove extra dimensions

        # Convert to NumPy array and store
        error_map_np = mse_map.cpu().detach().numpy()
        error_maps.append(error_map_np)

    return np.array(error_maps)


def group_error_maps(model_checkpoint, control_dir, patient_dir):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test = UNet(2, 1)  # Replace UNet(2, 1) with the model's configuration as needed
   # Load the model's state_dict from the checkpoint
    checkpoint = torch.load(model_checkpoint, map_location=device, weights_only=False)
    test.load_state_dict(checkpoint['generator_state_dict'])
    test.to(device)
    test.eval()

    # Compute error maps for control and patient groups
    print("Loading control group error maps...")
    control_error_maps = get_error_maps(control_dir, test, device)

    print("Loading patient group error maps...")
    patient_error_maps = get_error_maps(patient_dir, test, device)

    # Perform t-test for each voxel between control and patient groups
    # Ensure that both groups have the same spatial dimensions
    assert control_error_maps.shape[1:] == patient_error_maps.shape[1:], "Control and patient maps must have the same dimensions."

    #Clean up data: Remove subjects with NAN values.
    
    invalid_controls = []
    for i, subject in enumerate(control_error_maps):
        if np.isnan(subject).any():
            print(f'Removing control subject {i} for containing NAN values.')
            invalid_controls.append(i)
        control_error_maps = np.delete(control_error_maps, invalid_controls, axis = 0)

    invalid_patients = []
    for i, subject in enumerate(patient_error_maps):
        if np.isnan(subject).any():
            print(f'Removing patient subject {i} for containing NAN values.')
            invalid_patients.append(i)
        patient_error_maps = np.delete(patient_error_maps, invalid_patients, axis = 0)

    return control_error_maps, patient_error_maps, 
        
def roi_p_maps(results_fn, qpn_atlas_fn, model_checkpoint, control_dir, patient_dir, method = 'mean', correction = 'fdr_by'):
    qpn_atlas = nib.load(qpn_atlas_fn)
    roi_mask = qpn_atlas.get_fdata()
    roi_labels = np.unique(roi_mask)
    roi_labels = roi_labels[roi_labels != 0] #Exclude background
    
    #Generate error maps
    control_error_maps, patient_error_maps = group_error_maps(model_checkpoint, control_dir, patient_dir)
    control_roi_values = {roi: [] for roi in roi_labels}
    patient_roi_values = {roi: [] for roi in roi_labels}

    #Find the average error for each subject in each roi
    for roi in roi_labels:

        print(f'Processing ROI {roi}')
        current_mask = (roi_mask == roi)

        for control_subject in control_error_maps:
            if method == 'mean': control_roi_values[roi].append(np.mean(control_subject[current_mask]))
            elif method == 'max': control_roi_values[roi].append(np.max(control_subject[current_mask]))

        for patient_subject in patient_error_maps:
            if method == 'mean': patient_roi_values[roi].append(np.mean(patient_subject[current_mask]))
            elif method == 'max': patient_roi_values[roi].append(np.max(patient_subject[current_mask]))

    diffs = {}
    for roi in roi_labels:
        diffs[roi] = np.mean(patient_roi_values[roi]) - np.mean(control_roi_values[roi])

    def compute_mannwhitney(control_values, patient_values):
        return mannwhitneyu(control_values, patient_values, alternative='two-sided')

    roi_p_values = {}
    roi_u_stat = {}
    for roi in roi_labels:
        control_values = control_roi_values[roi]
        patient_values = patient_roi_values[roi]
        u_stat, p_value = compute_mannwhitney(control_values, patient_values)
        roi_u_stat[roi] = u_stat
        roi_p_values[roi] = p_value
    
    #Correct for multiple comparisons
    if correction is not None:
        ps = []
        for key, value in roi_p_values.items(): ps.append(value)
        if correction == 'fdr_by': corrected_ps = fdc(ps, method = "by")
        elif correction == "fdr_bh": corrected_ps = fdc(ps, method = "bh")
        corrected_roi_p_values = {}
        for i, key in enumerate(roi_p_values.keys()): corrected_roi_p_values[key] = corrected_ps[i]

    #Print results of analysis to user
    count = 0
    for key, value in corrected_roi_p_values.items():
        if value < 0.01:
            print(f'ROI {key}: p-value = {value}')
            count += 1
        print(f"Found {count} regions with p < 0.01")

    #Save the p_map as a nift
    p_map = np.zeros_like(roi_mask)
    for roi in roi_labels:
        p_map[roi_mask == roi] = corrected_roi_p_values[roi]

    # Create a NIfTI image object
    nifti_img = nib.Nifti1Image(p_map, affine=qpn_atlas.affine, header = qpn_atlas.header)
    # Save the NIfTI image to a file
    nib.save(nifti_img, results_fn)



    