from trainer import Trainer
from error_maps import *
import utils
from utils import TrainingOptions
import os
import json
import argparse
import datetime

#NOT ALL OPTIONS IMPLEMENTED

task_str  = '\n1 : Run Training.'
task_str += '\n2 : Change training options.'
task_str += '\n3 : Reset training options.'
task_str += '\n4 : Load model.'
task_str += '\n5 : Show current options.'
task_str += '\n6 : Restore experiment options.'
task_str += '\n7 : Test model.'
task_str += '\n8 : Run PD testing.'
task_str += '\n9 : Exit application.'

def main(project_dir, random_seed = 42):
    """
    Runs experiment.

    NOTES:
        -If you run training and use an experiment ID that already exists, it will load models and results and continue training but it will NOT 
        update the options to match the original experiment. To ensure continuity after a crash, reload the options by entering 6 (will reload opts of the most recent run).

        -For transfer learning experiments: Run the phases of training seperately using different options but using the same experiment ID. 
        Model options must match between phases or an error will be raised.

        - Recommended use: 
            Enter 5 --> Verify ALL settings
                    (Enter 3 to change any, or edit the json file manually. 
                    DO NOT CHANGE the 'default' key-values in the options.json file, change values under the 'current' key.)
            
            Enter 1 --> Training loop begins.
            Select the dataset. 
    
    
    """

    opts_path = os.path.join(project_dir, 'src/opt/options.json')
    options = TrainingOptions(opts_path)

    while True:
        try:
            try:
                task = int(input(f"\nSelect one of the following tasks: \n{task_str}\n\n>"))
            except ValueError:
                raise AssertionError("\nPlease enter the corresponding integer.")

            if task == 1:

                final_opts = {}
                for key, _ in options.opts.items():
                    final_opts[key] = options.opts[key]['current']

                available_datasets= []
                for dir in os.listdir(f"{project_dir}/data"): 
                    if dir != '.DS_Store': available_datasets.append(dir)
                dataset = input("Select dataset ("+(', ').join(available_datasets)+"): ").strip().upper()
                if dataset == "QPN":
                    group = input("For QPN, please select patient or control: ").strip().lower()
                    datapath = os.path.join(project_dir, 'data', dataset, 'registered_data', group)
                    include_pt = input("Would you like to include other group for testing? (y/n): ").strip().lower()
                    if include_pt == "y":
                       include_pt = True
                       patient_path= os.path.join(project_dir, 'data', dataset, 'registered_data', 'patient')
                else:
                    include_pt = False
                    datapath = os.path.join(project_dir, 'data', dataset, 'registered_data')

                print("Verifying dataset...")
                required_files = []
                registration = final_opts['registration']
                for type in final_opts['image_types']:
                    required_files.append(f"{type}to{registration}.nii.gz")
                valid, m = utils.validate_dataset(datapath, required_files)
                print(f"Valid dataset found for {dataset}, with registration to {registration}.")
                if not valid:
                    raise AssertionError(m)
                else: 
                    final_opts["datapath"] = datapath
                    print(m)

                if include_pt:
                    valid, m = utils.validate_dataset(patient_path, required_files)
                    if not valid:
                        raise AssertionError(m)
                    else: 
                        final_opts["patient_set"]["include"] = True
                        final_opts["patient_set"]['dir'] = patient_path
                        print(m)

                exp_id = input(f"Experiment ID: ")
                exp_dir = os.path.join(project_dir, 'results', f'Experiment-{exp_id}')
                if not os.path.exists(exp_dir):
                    os.mkdir(exp_dir)

                    # Ask user for a description
                    description = input("Please enter a description for the experiment: ")
                    
                    # Define the path for the description file
                    file_path = os.path.join(exp_dir, f"experiment-{exp_id}_description.txt")
                    
                    # Save the description to the file
                    with open(file_path, 'w') as file:
                        file.write(description) 
                    print(f"Description saved in {file_path}")

                else:
                    # If directory exists, read and print the description
                    file_path = os.path.join(exp_dir, f"experiment-{exp_id}_description.txt")
                    
                    if os.path.exists(file_path):
                        with open(file_path, 'r') as file:
                            description = file.read()
                        print(f"Description for Experiment {exp_id}:\n{description}")
                    else:
                        print(f"Directory {exp_dir} exists but no description file found.")

                        # Ask user for a description
                        description = input("\nPlease enter a description for the experiment: ")
                        
                        # Save the description to the file
                        with open(file_path, 'w') as file:
                            file.write(description)     
                        print(f"Description saved in {file_path}")

                try: run = int(input(f"Enter run ID: "))
                except ValueError: raise AssertionError("Run ID must be an integer.")
                
                parent_dir = f"{exp_dir}/RUN_{run}"
                if os.path.exists(parent_dir):
                    if input(f"Run {run} already exists. Would you like to continue training? (y/n): ").lower() == 'n':
                        raise AssertionError("Restarting.")
                else:
                    os.mkdir(parent_dir)
                final_opts['parent_dir'] = parent_dir

                trainer = Trainer(final_opts)

                try:
                    trainer.run()
                    trainer.save_info("Finished Training.")
                except KeyboardInterrupt:
                    trainer.save_info("User-Interrupted.")

                raise AssertionError("\n\nDone training.\n\n")

            if task == 2:

                options.changing = True
                while options.changing:
                    user_input = input("Enter the option you want to change (or 'done' to finish): ").strip()
                    if user_input.lower() == 'done':
                        options.changing = False
                    elif user_input.lower() == 'reset':
                        options.set_defaults()
                    elif user_input in options.opts:
                        new_value = input(f"Enter new value for {user_input}: ").strip()
                        try:
                            options.change_option(user_input, new_value)
                        except ValueError as e:
                            print(e)
                    else:
                        print(f"{user_input} is not a valid option.")
                
                options.save_options()
                print("Options saved.")
            
            if task == 3:
                print("\nReseting options to default...\n")
                options.set_defaults()
                options.save_options()

            if task == 4:
                if input("Are you sure you want to load model? (y/n): ").strip().lower() == "y": 
                    load_exp_id = input("Enter experiment ID for loaded model: ").strip().lower()
                    load_run_id = input('Enter run ID for loaded model: ').strip().lower()
                    load_model_dir = os.path.join(project_dir, 'results', f'Experiment-{load_exp_id}', f"RUN_{load_run_id}")
                    options.opts["load_model"]["excute"] = True
                    options.opts["load_model"]['dir'] = load_model_dir

            if task == 5:
                options.print_opts()

            if task == 6:
                pass

            if task == 7: 
                exp_id = input("Please enter your experiment ID: ")
                exp_dir = os.path.join(project_dir, 'results', "Experiment-"+exp_id)
                try:
                    run_id = int(input("Enter run ID: "))
                except ValueError:
                    raise AssertionError("Run ID must be an Integer.")
                
                parent_dir = os.path.join(exp_dir, f"RUN_{run_id}")
                if not os.path.exists(parent_dir):
                    raise AssertionError(f"Training Session: Experiment-{exp_id}, RUN-{run_id} does not exist. Cannot load.")
                
                info_fn = os.path.join(parent_dir, "training_options.json")
                try:
                    with open(info_fn, 'r') as file:
                        info = json.load(file)
                    start_fold = int(info["Training Termination"]['Fold'])
                    start_epoch = int(info["Training Termination"]['Epoch'])

                    fold_dir = os.path.join(parent_dir, f"fold_{start_fold + 1}")
                    checkpoint_file = os.path.join(fold_dir, 'checkpoints', f"checkpoint_epoch_{start_epoch - 1}.pth")

                    final_opts = info
                    final_opts["load_model"]["execute"] = True
                    final_opts["load_model"]["fn"] = checkpoint_file
                    final_opts["start_epoch"] = start_epoch
                    final_opts["start_fold"] = start_fold

                except KeyError:
                    raise AssertionError("Training options file in improper format.")
                
                trainer = Trainer(final_opts)
                
                try:
                    trainer.run()
                    trainer.save_info("Finished Training.")
                except KeyboardInterrupt:
                    trainer.save_info("User-Interrupted.")

                raise AssertionError("\n\nDone training.\n\n")

            if task == 8:
                model_checkpoint = input("Enter checkpoint path: ")
                exp_id = int(input("Checkpoint experiment ID: "))
                run_id = int(input("Checkpoint run number: "))
                #model_checkpoint = os.path.join(project_dir, 'results', f'Experiment-{exp_id}', f"RUN_{run_id}", "fold_1/checkpoints/last_checkpoint.pth'")
                #if not os.path.isfile(model_checkpoint): raise AssertionError(f"No checkpoint found as {model_checkpoint}")
                print(f"Loading model from: {model_checkpoint}")

                control_dir = f'{project_dir}/data/QPN/registered_data/control'
                patient_dir = f'{project_dir}/data/QPN/registered_data/patient'
                if not (os.path.exists(control_dir) and os.path.exists(patient_dir)): raise AssertionError(f"Subject directories not found.")
                print(f"Using control subjects from: {control_dir}")
                print(f"Using patient subjects from: {patient_dir}")

                qpn_atlas_fn = f'{project_dir}/files/QPN_atlas/Whole_brain_segmentation_DGM.nii'
                if not os.path.exists(qpn_atlas_fn): raise AssertionError(f"QPN atlas {qpn_atlas_fn} not found")

                results_fn = os.path.join(project_dir, "results", f'Experiment-{exp_id}', f"RUN_{run_id}", "qpn_p_map.nii.gz")
                print(f"Results will be saved to {results_fn}...")

                roi_p_maps(results_fn, qpn_atlas_fn, model_checkpoint, control_dir, patient_dir, method = 'mean', correction = 'fdr_by')

            if task == 9:
                print("Exiting...")
                break

        except AssertionError as e:
            print(e)
            if input("Press \'y\' to continue, anything else to exit: ").strip().lower() == "y":
                continue
            else:
                print('Exiting application...')
                break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run Application.')
    parser.add_argument('-p', '--project_dir', 
                        type=str, 
                        help='Path to base project directory.')
    parser.add_argument('--random_seed', 
                        type=int,
                        default=42 ,
                        help='Set random seed')
    args = parser.parse_args()
    torch.manual_seed(args.random_seed)
    main(args.project_dir, random_seed = args.random_seed)


