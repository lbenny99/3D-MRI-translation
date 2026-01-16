import matplotlib.pyplot as plt
import torch
import os
import torchvision.utils as vutils
from torch.nn import L1Loss, BCEWithLogitsLoss, MSELoss
import nibabel as nib
import numpy as np
from torch.utils.data import DataLoader, Dataset
import nibabel as nib
from skimage import exposure
import torch.optim.lr_scheduler as lr_scheduler
import torch
import json
import torchvision.models as models

def validate_type(value, expected_type):
    if expected_type == "int":
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"{value} is not a valid integer.")
    elif expected_type == "float":
        try:
            return float(value)
        except ValueError:
            raise ValueError(f"{value} is not a valid float.")
    elif expected_type == "bool":
        if value.lower() in ["true", "false"]:
            return value.lower() == "true"
        else:
            raise ValueError(f"{value} is not a valid boolean.")
    elif expected_type == "str":
        return str(value)
    elif expected_type == "dict":
        raise ValueError("Dict not yet supported.")
    else:
        raise ValueError(f"Unsupported type: {expected_type}.")

def validate_range(value, value_range, options):
    min_value, max_value = value_range[0], value_range[1]
    if isinstance(max_value, dict) and "max" in max_value:
        max_option = max_value["max"]
        if max_option in options:
            max_value = options[max_option]["current"]
        else:
            raise ValueError(f"Referenced max option '{max_option}' is not defined.")
    if not (min_value <= value <= max_value):
        raise ValueError(f"{value} is out of range. Must be between {min_value} and {max_value}.")

def validate_choices(value, choices):
    if value not in choices:
        raise ValueError(f"{value} is not a valid choice. Choose from {choices}.")

def validate_list(value, element_type, element_choices):
    elements = value.split(",")  # Assuming input is comma-separated
    validated_elements = []
    for element in elements:
        element = element.strip()
        element = validate_type(element, element_type)
        if element_choices:
            validate_choices(element, element_choices)
        validated_elements.append(element)
    return validated_elements

def validate_filename(value):
    if not os.path.isfile(value):
        raise ValueError(f"{value} is not a valid file.")
    return value

class TrainingOptions:
    def __init__(self, json_filename):
        self.json_filename = json_filename
        self.opts = self.load_options()
        self.changing = False

    def load_options(self):
        with open(self.json_filename, 'r') as file:
            options = json.load(file)
        return options

    def save_options(self):
        with open(self.json_filename, 'w') as file:
            json.dump(self.opts, file, indent=4)

    def set_defaults(self):
        for key, value in self.opts.items():
            self.opts[key]['current'] = self.opts[key]['default']

    def print_opts(self, log=False, log_fn=None):
        options_str = self.format_options()
        if log:
            if log_fn is None:
                raise ValueError("log_fn must be specified if log is True")
            with open(log_fn, 'a') as log_file:
                log_file.write(options_str + '\n')
        else:
            print(options_str)

    def format_options(self):
        options_str = "Training Options:\n"
        for key, value in self.opts.items():
            options_str += f"{key}: {value['current']}\n"
        return options_str

    def validate_option(self, option, new_value):
        choice_info = self.opts[option]["rules"]
        option_type = choice_info.get("type")
        is_filename = choice_info.get("is_filename", False)
        
        if option_type == "list":
            element_type = choice_info.get("element_type", "str")
            element_choices = choice_info.get("choices", [])
            new_value = validate_list(new_value, element_type, element_choices)
        else:
            new_value = validate_type(new_value, option_type)
            if is_filename:
                new_value = validate_filename(new_value)
            choices = choice_info.get("choices", [])
            if choices:
                validate_choices(new_value, choices)
            value_range = choice_info.get("range", [])
            if value_range:
                validate_range(new_value, value_range, self.opts)

        return new_value

    def change_option(self, option, new_value, load_options_filename=None):
        if option not in self.opts:
            raise ValueError(f"{option} is not a valid option.")
        
        if option == "load_model":
            if load_options_filename is None:
                raise ValueError("load_options_filename must be provided when changing 'load_model'.")
            
            checkpoint_options = self.load_checkpoint_options(load_options_filename)
            keys_to_check = ['registration', 'generator_options', 'discriminator_options']
            for key in keys_to_check:
                if self.opts.get(key)["current"] != checkpoint_options.get(key)["current"]:
                    raise ValueError(f"Option '{key}' does not match between current options and checkpoint options.")
            self.opts["load_model"]["current"]["execute"] = True
            self.opts["load_model"]["current"]["fn"] = new_value
        else:
            new_value = self.validate_option(option, new_value)
            self.opts[option]["current"] = new_value

    def load_checkpoint_options(self, load_options_filename):
        with open(load_options_filename, 'r') as file:
            checkpoint_options = json.load(file)
        return checkpoint_options


def min_max_normalize(tensor):
    """
    Perform min-max normalization on a tensor to scale its values to the range [0, 1].

    Args:
    tensor (torch.Tensor): The input tensor.

    Returns:
    torch.Tensor: The normalized tensor with values in the range [0, 1].
    """
    min_val = torch.min(tensor)
    max_val = torch.max(tensor)
    
    normalized_tensor = (tensor - min_val) / (max_val - min_val)
    return normalized_tensor

def save_sag_slices(input_images, target_images, generated_images, epoch, batch_idx, directory, slice_idx=None):
    """
    Splits the 2-channel input tensor into separate tensors for FLAIR and T1w images,
    then saves a slice of the FLAIR, T1w, target, and generated images side by side for comparison.

    Args:
    - input_images (Tensor): a 5D torch tensor of input images with shape (N, 2, D, H, W).
    - target_images (Tensor): a 5D torch tensor of the target images.
    - generated_images (Tensor): a 5D torch tensor of the generated images.
    - epoch (int): the current epoch number during training.
    - batch_idx (int): the index of the batch in the current epoch.
    - directory (str): the directory to save the images.
    - slice_idx (int): the index of the slice to be saved from the depth dimension.
    """
    os.makedirs(directory, exist_ok=True)
    file_name = f"comparison_epoch_sag_{epoch}_batch_{batch_idx}.png"
    print("Saving image:", file_name)
    file_path = os.path.join(directory, file_name)

    # Split the 2-channel input tensor
    flair_images = input_images[:, 0:1, :, :, :]  # Shape: (N, 1, D, H, W)
    t1w_images = input_images[:, 1:2, :, :, :]  # Shape: (N, 1, D, H, W)

    if slice_idx is None:
        slice_idx = flair_images.shape[2] // 2

    # Function to prepare each slice for concatenation and visualization
    def prepare_slice(tensor):
        slice = tensor[:, :, slice_idx, :, :]  # Select the middle slice
        slice = slice.squeeze(1)  # Remove the channel dimension for visualization
        return slice

    flair_slice = prepare_slice(flair_images)
    t1w_slice = prepare_slice(t1w_images)
    target_slice = prepare_slice(target_images)
    generated_slice = prepare_slice(generated_images)

    # Concatenate slices along the width (dim=-1 after removing the channel dimension)
    comparison_slice = torch.cat((flair_slice, t1w_slice, target_slice, generated_slice), dim=-1)

    # Save the image using torchvision.utils.save_image
    vutils.save_image(comparison_slice, file_path, nrow=1, normalize=False)

def save_cor_slices(input_images, target_images, generated_images, epoch, batch_idx, directory, slice_idx=None):
    """
    Splits the 2-channel input tensor into separate tensors for FLAIR and T1w images,
    then saves a slice of the FLAIR, T1w, target, and generated images side by side for comparison.

    Args:
    - input_images (Tensor): a 5D torch tensor of input images with shape (N, 2, D, H, W).
    - target_images (Tensor): a 5D torch tensor of the target images.
    - generated_images (Tensor): a 5D torch tensor of the generated images.
    - epoch (int): the current epoch number during training.
    - batch_idx (int): the index of the batch in the current epoch.
    - directory (str): the directory to save the images.
    - slice_idx (int): the index of the slice to be saved from the depth dimension.
    """
    os.makedirs(directory, exist_ok=True)
    file_name = f"comparison_epoch_cor_{epoch}_batch_{batch_idx}.png"
    print("Saving image:", file_name)
    file_path = os.path.join(directory, file_name)

    # Split the 2-channel input tensor
    flair_images = input_images[:, 0:1, :, :, :]  # Shape: (N, 1, D, H, W)
    t1w_images = input_images[:, 1:2, :, :, :]  # Shape: (N, 1, D, H, W)

    if slice_idx is None:
        slice_idx = flair_images.shape[3] // 2

    # Function to prepare each slice for concatenation and visualization
    def prepare_slice(tensor):
        slice = tensor[:, :, :, slice_idx, :]  # Select the middle slice
        slice = slice.squeeze(1)  # Remove the channel dimension for visualization
        return slice

    flair_slice = prepare_slice(flair_images)
    t1w_slice = prepare_slice(t1w_images)
    target_slice = prepare_slice(target_images)
    generated_slice = prepare_slice(generated_images)

    # Concatenate slices along the width (dim=-1 after removing the channel dimension)
    comparison_slice = torch.cat((flair_slice, t1w_slice, target_slice, generated_slice), dim=-1)

    # Save the image using torchvision.utils.save_image
    vutils.save_image(comparison_slice, file_path, nrow=1, normalize=False)

def save_hor_slices(input_images, target_images, generated_images, epoch, batch_idx, directory, slice_idx=None):
    """
    Splits the 2-channel input tensor into separate tensors for FLAIR and T1w images,
    then saves a slice of the FLAIR, T1w, target, and generated images side by side for comparison.

    Args:
    - input_images (Tensor): a 5D torch tensor of input images with shape (N, 2, D, H, W).
    - target_images (Tensor): a 5D torch tensor of the target images.
    - generated_images (Tensor): a 5D torch tensor of the generated images.
    - epoch (int): the current epoch number during training.
    - batch_idx (int): the index of the batch in the current epoch.
    - directory (str): the directory to save the images.
    - slice_idx (int): the index of the slice to be saved from the depth dimension.
    """
    os.makedirs(directory, exist_ok=True)
    file_name = f"comparison_hor_epoch_{epoch}_batch_{batch_idx}.png"
    print("Saving image:", file_name)
    file_path = os.path.join(directory, file_name)

    # Split the 2-channel input tensor
    flair_images = input_images[:, 0:1, :, :, :]  # Shape: (N, 1, D, H, W)
    t1w_images = input_images[:, 1:2, :, :, :]  # Shape: (N, 1, D, H, W)

    if slice_idx is None:
        slice_idx = flair_images.shape[4] // 2

    # Function to prepare each slice for concatenation and visualization
    def prepare_slice(tensor):
        slice = tensor[:, :, :, :, slice_idx]  # Select the middle slice
        slice = slice.squeeze(1)  # Remove the channel dimension for visualization
        return slice

    flair_slice = prepare_slice(flair_images)
    t1w_slice = prepare_slice(t1w_images)
    target_slice = prepare_slice(target_images)
    generated_slice = prepare_slice(generated_images)

    # Concatenate slices along the width (dim=-1 after removing the channel dimension)
    comparison_slice = torch.cat((flair_slice, t1w_slice, target_slice, generated_slice), dim=-1)

    # Save the image using torchvision.utils.save_image
    vutils.save_image(comparison_slice, file_path, nrow=1, normalize=False)

def save_loss_plot(g_mae_losses, g_bce_losses, g_losses, d_losses, filename):
    plt.figure(figsize=(10, 5))
    plt.plot(g_mae_losses, label='Generator MAE Loss')
    plt.plot(g_bce_losses, label='Generator BCE Loss')
    plt.plot(d_losses, label='Discriminator Loss')
    plt.plot(g_losses, label='Generator Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.title('Training Losses')
    plt.legend()
    plt.savefig(filename)
    plt.close()  # Close the plot to free memory


def plot_losses(g_losses, d_losses):
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(g_losses, label="G")
    plt.plot(d_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

def save_checkpoint(model, optimizer, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(checkpoint, filename)

def find_latest_checkpoint(checkpoints_dir, model_type="generator"):
    """
    Finds the latest checkpoint file for the specified model type in the given directory.

    Args:
    - checkpoints_dir (str): Directory where checkpoints are stored.
    - model_type (str): Type of the model to find the checkpoint for ('generator' or 'discriminator').

    Returns:
    - str: The path to the latest checkpoint file, or None if no checkpoint is found.
    """
    # Filter files in the directory to find checkpoint files for the specified model type
    checkpoints = [file for file in os.listdir(checkpoints_dir) if file.startswith(model_type) and file.endswith('.pth.tar')]

    if not checkpoints:
        return None

    # Sort the checkpoint files by their modification time (latest first)
    checkpoints.sort(key=lambda file: os.path.getmtime(os.path.join(checkpoints_dir, file)), reverse=True)

    # Return the latest checkpoint file
    return os.path.join(checkpoints_dir, checkpoints[0])

def load_checkpoint(checkpoint_file, 
                    model, 
                    optimizer, 
                    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), 
                    model_type = 'generator', 
                    lr=0.0002):
    
    print("=> Loading checkpoint")
    checkpoint = torch.load(checkpoint_file, map_location=device)
    if model_type is not None:
      model.load_state_dict(checkpoint[f'{model_type}_state_dict'])
    else:
      model.load_state_dict(checkpoint['state_dict'])
    if optimizer is not None:
      optimizer.load_state_dict(checkpoint['optimizer'])

      # If we don't do this then it will just have learning rate of old checkpoint
      for param_group in optimizer.param_groups:
          param_group["lr"] = lr

def rescale_intensity(image, new_min=0, new_max=1):
    old_min = np.min(image)
    old_max = np.max(image)
    scaled_image = (image - old_min) / (old_max - old_min)
    scaled_image = scaled_image * (new_max - new_min) + new_min
    return scaled_image

def z_score(image, clip_min = -2, clip_max = 3):
    mean = np.mean(image)
    std = np.std(image)
    standardized_image = (image - mean) / std
    clipped_image = np.clip(standardized_image, clip_min, clip_max)
    return clipped_image

def histogram_match(image, reference):
    matched = exposure.match_histograms(image, reference)
    return matched

class MRIImagesDataset(Dataset):
    def __init__(self, 
                flair_paths, 
                t1w_paths,
                t2w_paths, 
                ref_images=None, 
                normalize="z_score", 
                stacked_input=True,
                transform=None):
        
        self.flair_paths = flair_paths
        self.t1w_paths = t1w_paths
        self.t2w_paths = t2w_paths
        self.transform = transform
        self.normalize = normalize
        self.stacked_input = stacked_input
        self.ref_images = ref_images  # Dictionary with keys 'flair', 't1w', 't2w'

    def __len__(self):
        return len(self.t2w_paths)

    def __getitem__(self, idx):
        flair_img = nib.load(self.flair_paths[idx]).get_fdata()
        t1w_img = nib.load(self.t1w_paths[idx]).get_fdata()
        t2w_img = nib.load(self.t2w_paths[idx]).get_fdata()

        if self.transform:
            flair_img = self.transform(flair_img)
            t1w_img = self.transform(t1w_img)
            t2w_img = self.transform(t2w_img)

        # Normalize and convert to torch tensor
        if self.normalize:
            flair_img = self.apply_normalization(flair_img, 'flair')
            t1w_img = self.apply_normalization(t1w_img, 't1w')
            t2w_img = self.apply_normalization(t2w_img, 't2w')

        flair_img = torch.tensor(flair_img, dtype=torch.float32)
        t1w_img = torch.tensor(t1w_img, dtype=torch.float32)
        t2w_img = torch.tensor(t2w_img, dtype=torch.float32)

        if self.stacked_input:
            input_img = torch.stack([flair_img, t1w_img], dim=0)
            return input_img, t2w_img
        else:
            return t1w_img, flair_img, t2w_img

    def apply_normalization(self, img, modality):
        if self.normalize == 'min_max':
            return rescale_intensity(img)
        elif self.normalize == 'z_score':
            # Min-Max rescales intensity between 0-1 but is linear, preserving relationships.
            # Z-scoring allows comparinson between datasets. 
            return rescale_intensity(z_score(img))
        elif self.normalize == 'histogram_match':
            ref_img = self.ref_images.get(modality) if self.ref_images else None
            return histogram_match(img, ref_img)
        else:
            return img
        
def validate_dataset(data_path, required_files):

    missing_files = {}

    if not os.path.exists(data_path):
        return False, f"Data directory {data_path} not found."
    
    # Get list of all directories in the parent directory
    subject_dirs = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
    
    # Check each subject directory for required files
    for subject_dir in subject_dirs:
        subject_path = os.path.join(data_path, subject_dir)
        missing_in_dir = [f for f in required_files if not os.path.isfile(os.path.join(subject_path, f))]
        
        if missing_in_dir:
            missing_files[subject_dir] = missing_in_dir
    
    if missing_files:
        issues = []
        for subject, files in missing_files.items():
            issues.append(f"Subject directory '{subject}' is missing files: {', '.join(files)}")
        message = "Issues found:\n" + "\n".join(issues)
        return False, message
    
    return True, "All subject directories contain the required files."

import os

def find_training_options_file(checkpoint_file_path):
    try:
        # Extract the base directory from the checkpoint file path
        base_dir = os.path.dirname(checkpoint_file_path)
        
        # Split the path into components
        path_parts = base_dir.split(os.sep)
        
        # Find the index of the "RUN_" directory
        run_dir_index = next((i for i, part in enumerate(path_parts) if part.startswith("RUN_")), None)
        
        if run_dir_index is not None:
            
            # Construct the full path to the training options file
            training_options_file_path = os.path.join(os.sep.join(path_parts[:run_dir_index + 1]), "training_options.json")
            
            # Check if the file exists
            if os.path.isfile(training_options_file_path):
                return training_options_file_path
            else:
                raise AssertionError(f"Can not find training options for checkpoint {checkpoint_file_path}")
        else:
            raise AssertionError(f"Can not find training options for checkpoint {checkpoint_file_path}")
    except Exception as e:
        raise AssertionError(f"Can not find training options for checkpoint {checkpoint_file_path}") from e
    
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

def get_datasets(data_path, p, normalize):

      T2w_fn = 'T2toMNI.nii.gz'
      T1w_fn = 'T1toMNI.nii.gz'
      FLAIR_fn = 'FLAIRtoMNI.nii.gz'

      flair_paths, t1w_paths, t2w_paths = [], [], []

      for subject in os.listdir(data_path)[1:]:
        flair_paths.append(os.path.join(data_path, subject, FLAIR_fn))
        t1w_paths.append(os.path.join(data_path, subject, T1w_fn))
        t2w_paths.append(os.path.join(data_path, subject, T2w_fn))

      if not p == 0:
        trainset = MRIImagesDataset(flair_paths[:round(len(flair_paths)*p)], 
                                        t1w_paths[:round(len(t1w_paths)*p)],
                                        t2w_paths[:round(len(t2w_paths)*p)],
                                        normalize = normalize)
      else: trainset = None
      
      if not p >= 1:
        testset = MRIImagesDataset(flair_paths[round(len(flair_paths)*p):], 
                                       t1w_paths[round(len(t1w_paths)*p):],
                                       t2w_paths[round(len(t2w_paths)*p):],
                                       normalize = normalize)
      else: testset = None
      
      return trainset, testset
    
def get_loss(loss_name):
  if loss_name == 'mse':
    return MSELoss()
  elif loss_name == 'mae':
    return L1Loss()
  elif loss_name == 'bce':
    return BCEWithLogitsLoss()
  else:
    raise AssertionError('Unknown loss_name: %s' % loss_name)

def get_scheduler(optimizer, options):
    schedule_type = options["lr_schedule_type"]
    if schedule_type == "constant":
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    if schedule_type == "exponential":
        try:
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, options['lr_decay_rate'], last_epoch=-1)
        except KeyError: raise AssertionError("Scheduler not set up properlt. Please check options.")
    if schedule_type == "linear":
        try:
            scheduler = torch.optim.lr_scheduler.LinearLR(optimizer) #Need to implement ability to tune start and end factor
        except KeyError: raise AssertionError("Scheduler not set up properlt. Please check options.")
    return scheduler


