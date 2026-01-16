import time
from utils import *
from torch.nn import L1Loss, BCEWithLogitsLoss, MSELoss
from torch.amp import GradScaler, autocast
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from models import UNet, ConditionalDiscriminator, get_generator, get_discriminator, CustomGenerator
from sklearn.model_selection import KFold
import pickle
import pandas as pd
import json
import math
import datetime as dt

class Trainer():

    def __init__(self, options):

      self.opts = options
      self.is_train = True

      #Set up generator loss types. See get_losses method for supported loss types.
      if len(options['g_losses']) != len(options['lambdas']):
         raise AssertionError("Number of generator losses provided does not match the number of lambda values given.")
      self.g_losses = []
      self.lambdas = []
      for i, loss in enumerate(options['g_losses']):
        self.g_losses.append(get_loss(loss))
        self.lambdas.append(options['lambdas'][i])

      self.d_loss = get_loss(options['d_loss'])

      self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
      self.scaler = GradScaler()

      self.num_epochs = options['num_epochs']
      self.verbose = options['verbose']
      self.batch_size = options['batch_size']

      self.save_interval = options['save_interval']
      self.parent_dir = options['parent_dir']
      
      self.k_folds = options['k_folds']
      if self.k_folds > 1: self.kf = KFold(n_splits=self.k_folds, shuffle=False)
      else: self.kf = None

      self.trainset, self.testset = get_datasets(options['datapath'], options['train_split'], options["normalization"])
      if options['train_factor'] != 0:
        train_size = len(self.trainset)//(2 ** options['train_factor'])
        dropped_size = len(self.trainset) - train_size
        self.trainset, _ = random_split(self.trainset, [train_size, dropped_size])

      if options["patient_set"]["include"]:
        self.use_pts = True
        _, self.patient_set = get_datasets(options["patient_set"]["dir"], options["patient_set"]["split"], options["normalization"])
        self.save_pt_interval = options["patient_set"]["save_pt_interval"]
      else:
        self.use_pts = False
        self.patient_set = None
        self.save_pt_interval = None
      
    def run(self):

      if not self.is_train:
        raise ValueError('Trainer not trainable. Please set is_train=True.')
      
      if self.kf is None:
        num_subjects = len(self.trainset)
        val_idx = torch.randint(0, num_subjects, (1,))
        train_idx = torch.tensor([i for i in range(num_subjects) if i != val_idx.item()])
        self.run_fold(0, train_idx, val_idx)

      else:
        for fold, (train_idx, val_idx) in enumerate(self.kf.split(self.trainset)):
          self.run_fold(fold, train_idx, val_idx)

    def run_fold(self, fold, train_idx, val_idx):
        self.fold = fold
        self.setup_fold_env()

        # Define the data loaders for the current fold
        self.train_loader = DataLoader(
            dataset=self.trainset,
            batch_size=self.batch_size,
            sampler=torch.utils.data.SubsetRandomSampler(train_idx),
        )
      
        self.val_loader = DataLoader(
            dataset=self.trainset,
            batch_size=1,
            sampler=torch.utils.data.SubsetRandomSampler(val_idx),
        )

        if self.use_pts:
           self.patient_loader = DataLoader(dataset = self.patient_set, batch_size = 1)

        self.generator = self.get_generator()
        self.discriminator = self.get_discriminator()

        self.generator.to(self.device)
        self.discriminator.to(self.device)

        self.g_optimizer = optim.Adam(self.generator.parameters(), lr=self.opts["lr_g"], betas=(0.5, 0.999))
        self.d_optimizer = optim.Adam(self.discriminator.parameters(), lr=self.opts["lr_d"], betas=(0.5, 0.999))

        self.scheduler = get_scheduler(self.g_optimizer, self.opts)

        if self.opts["load_model"]["execute"]:
          self.load_base_model(self.opts["load_model"]["fn"])

        vis_input, vis_target = next(iter(self.val_loader))
        self.vis_input, self.vis_target = vis_input.to(self.device), vis_target.unsqueeze(0).to(self.device)

        if self.use_pts:
          pt_vis_input, pt_vis_target = next(iter(self.patient_loader))
          self.pt_vis_input, self.pt_vis_target = pt_vis_input.to(self.device), pt_vis_target.unsqueeze(0).to(self.device)

        #Check to see if fold has already started. Load if necessary.
        self.start_epoch = 0
        self.start_fold = 0
        latest_path = os.path.join(self.checkpoints_dir, 'last_checkpoint.pth')
        if os.path.exists(latest_path):
          self.load_checkpoint(latest_path)
          self.start_epoch = self.epoch
          if self.verbose:print(f"Training already started... Starting at fold {self.fold}, epoch {self.epoch}")
          if self.start_epoch == (self.num_epochs):return

        if os.path.exists(self.results_fn):
          prev_results = pd.read_pickle(self.results_fn)
          self.results = prev_results
        else:
          self.results = {}
          self.results['g_losses'] = []
          self.results['g_mse_losses'] = []
          self.results['g_bce_losses'] = []
          self.results['d_losses'] = []
          self.results['val_mse_losses'] = []
          self.results['val_mse_stds'] = []
          if self.use_pts:
             self.results['pt_mse_losses'] = []
             self.results['pt_mse_stds'] = []

        for epoch in range(self.start_epoch, self.num_epochs):
          self.epoch = epoch
          for batch_idx, (input_image, target_image) in enumerate(self.train_loader):
            input_image, target_image = input_image.to(self.device), target_image.to(self.device).unsqueeze(0)
            self.batch_idx = batch_idx
          
            if self.verbose:
              print(f"Fold {self.fold + 1} : Epoch {self.epoch}")
              print("-------")
              print(f'Batch Idx : {self.batch_idx}')
              print(f"Training...")
              start_time = time.time()

            # Train Generator
            self.g_optimizer.zero_grad()
            with autocast(input_image.device.type):  # Mixed precision training
                fake_image = self.generator(input_image)
                fake_pred = self.discriminator(torch.cat((input_image, fake_image), 1))
                g_loss_mse = self.g_losses[0](fake_image, target_image)
                g_loss_bce = self.g_losses[1](fake_pred, torch.ones_like(fake_pred))
                g_loss = self.lambdas[0] * g_loss_bce +  self.lambdas[1] * g_loss_mse

            self.scaler.scale(g_loss).backward()
            self.scaler.step(self.g_optimizer)
            self.scaler.update()
            if self.scheduler.get_last_lr()[0] > self.opts['lr_asym']:
              self.scheduler.step()

            # Train Discriminator
            self.d_optimizer.zero_grad()
            with autocast(input_image.device.type):  # Mixed precision training
                real_pred = self.discriminator(torch.cat((input_image, target_image), 1))
                d_loss_real = self.d_loss(real_pred, torch.ones_like(real_pred))
                fake_pred = self.discriminator(torch.cat((input_image, fake_image.detach()), 1))
                d_loss_fake = self.d_loss(fake_pred, torch.zeros_like(fake_pred))
                d_loss = d_loss_real + d_loss_fake

            self.scaler.scale(d_loss).backward()
            self.scaler.step(self.d_optimizer)
            self.scaler.update()

            if self.verbose:
              print("--- %s seconds ---" % (time.time() - start_time))
              print(f'Saving Losses')
              start_time = time.time()
            # Save losses
            self.results['g_losses'].append(g_loss.item())
            self.results['g_mse_losses'].append(g_loss_mse.item())
            self.results['g_bce_losses'].append(g_loss_bce.item())
            self.results['d_losses'].append(d_loss.item())

            if self.verbose:
              print("--- %s seconds ---" % (time.time() - start_time))

            if self.batch_idx % self.save_interval == 0:
                if self.verbose:
                  print("Saving validation images...")
                  start_time = time.time()
                with torch.no_grad():
                  self.generator.eval()  # Switch to evaluation mode
                  vis_fake = self.generator(self.vis_input.to(self.device)).to(self.device)
                  self.generator.train()  # Switch back to training mode

                save_sag_slices(self.vis_input, self.vis_target, vis_fake, self.epoch, self.batch_idx, self.img_dirs[0])
                save_hor_slices(self.vis_input, self.vis_target, vis_fake, self.epoch, self.batch_idx, self.img_dirs[1])
                save_cor_slices(self.vis_input, self.vis_target, vis_fake, self.epoch, self.batch_idx, self.img_dirs[2])

                if self.verbose:
                  print("--- %s seconds ---" % (time.time() - start_time))

                self.get_val_error()

            if self.use_pts and self.batch_idx % self.save_pt_interval == 0:
              self.get_val_error(is_val = False, single_val = False)
              if self.verbose:
                print("Saving validation images...")
                start_time = time.time()
              with torch.no_grad():
                self.generator.eval()  # Switch to evaluation mode
                pt_vis_fake = self.generator(self.pt_vis_input).to(self.device)
                self.generator.train()  # Switch back to training mode

                save_sag_slices(self.pt_vis_input, self.pt_vis_target, pt_vis_fake, self.epoch, self.batch_idx, self.pt_img_dirs[0])
                save_hor_slices(self.pt_vis_input, self.pt_vis_target, pt_vis_fake, self.epoch, self.batch_idx, self.pt_img_dirs[1])
                save_cor_slices(self.pt_vis_input, self.pt_vis_target, pt_vis_fake, self.epoch, self.batch_idx, self.pt_img_dirs[2])

                if self.verbose:
                  print("--- %s seconds ---" % (time.time() - start_time))

          with open(self.results_fn, 'wb') as f:
            pickle.dump(self.results, f)

          self.save_reload_epoch()
       
    def setup_fold_env(self):
        
        self.best_val_loss = 10e10
        self.best_val_epoch = 0
        if self.use_pts:
           self.best_pt_loss = 10e10
           self.best_pt_epoch = 0
        else:
          self.best_pt_loss = None
          self.best_pt_epoch = None

        training_dir = f"{self.parent_dir}/fold_{self.fold+1}"
        if not os.path.exists(training_dir):
          os.mkdir(training_dir)

        self.results_fn = os.path.join(training_dir,f'results_fold_{self.fold}.pkl')

        self.checkpoints_dir = os.path.join(training_dir, "checkpoints")
        if not os.path.exists(self.checkpoints_dir):
             os.mkdir(self.checkpoints_dir)

        if not self.use_pts:
          images_dir = os.path.join(training_dir, "saved_images")
          if not os.path.exists(images_dir):
              os.mkdir(images_dir)
          slice_types = ['sagittal', 'horizontal', 'coronal']
          img_dirs = []
          for plane in slice_types:
              img_dir = os.path.join(images_dir, plane)
              img_dirs.append(img_dir)
              if not os.path.exists(img_dir):
                  os.mkdir(img_dir)
          self.img_dirs = img_dirs

        else:
          images_dir = os.path.join(training_dir, "saved_images")
          if not os.path.exists(images_dir):
              os.mkdir(images_dir)

          val_images_dir = os.path.join(images_dir, "val_images")
          if not os.path.exists(val_images_dir):
              os.mkdir(val_images_dir)

          pt_images_dir = os.path.join(images_dir, "pt_images")
          if not os.path.exists(pt_images_dir):
              os.mkdir(pt_images_dir)

          slice_types = ['sagittal', 'horizontal', 'coronal']
          img_dirs = []
          pt_img_dirs = []
          for plane in slice_types:
            img_dir = os.path.join(val_images_dir, plane)
            img_dirs.append(img_dir)
            if not os.path.exists(img_dir):
              os.mkdir(img_dir)  

            pt_img_dir = os.path.join(pt_images_dir, plane)       
            pt_img_dirs.append(pt_img_dir)
            if not os.path.exists(pt_img_dir):
              os.mkdir(pt_img_dir)
          self.img_dirs = img_dirs
          self.pt_img_dirs = pt_img_dirs

    def get_val_error(self, is_train = True, single_val = False, is_val = True):
      if is_val:
        dataloader = self.val_loader
        mean_key = 'val_mse_losses'
        std_key = "val_mse_stds"
      else: 
        if self.use_pts: 
          dataloader = self.patient_loader
          mean_key = 'pt_mse_losses'
          std_key = 'pt_mse_stds'
        else:
          raise ValueError("No patient loader available.")
        
      if is_train:
        self.generator.eval()

      if self.verbose:
        print("Finding validation error")

      with torch.no_grad():
          if single_val:
              input_image, target_image = next(iter(dataloader))
              input_image, target_image = input_image.to(self.device), target_image.to(self.device).unsqueeze(0)
              fake_img = self.generator(input_image)
              g_loss_mse = self.g_losses[0](fake_img, target_image)
              val_mse = g_loss_mse.item()
              self.results[mean_key].append(val_mse)
              
          else:
              mses = []
              for i, (input_image, target_image) in enumerate(dataloader):
                if i % 10 == 0 : print(f"Validation: {i}")
                input_image, target_image = input_image.to(self.device), target_image.to(self.device).unsqueeze(0)
                fake_img = self.generator(input_image)
                g_loss_mse = self.g_losses[0](fake_img, target_image)
                print(g_loss_mse.item())
                if math.isnan(g_loss_mse.item()): continue
                mses.append(g_loss_mse.item())
              val_mse = np.mean(mses)
              self.results[mean_key].append(val_mse)
              self.results[std_key].append(np.std(mses))

      if is_val and (val_mse <= self.best_val_loss):
        self.best_val_epoch = self.epoch
        self.best_val_loss = val_mse
        best_val_path = os.path.join(self.checkpoints_dir, 'best_val_checkpoint.pth')
        self.save_checkpoint(best_val_path)
        if self.verbose: print(f"\n New best validation score at epoch {self.best_val_epoch}: {self.best_val_loss}\n ")
          
      if not is_val and self.use_pts and (val_mse <= self.best_pt_loss):
        self.best_pt_epoch = self.epoch
        self.best_pt_loss = val_mse
        best_pt_path = os.path.join(self.checkpoints_dir, 'best_pt_checkpoint.pth')
        self.save_checkpoint(best_pt_path)

      if is_train:
        self.generator.train()

    def save_info(self, e):
      self.opts['Training Termination'] = {'Fold'  : self.fold,
                                           'Epoch' : self.epoch,
                                           'Batch' : self.batch_idx,
                                           "Best Val Loss": self.best_val_loss,
                                           "Best Val Epoch": self.best_val_epoch,
                                           'Reason': e}
      
      now = dt.datetime.now()
      dt_string = now.strftime("%d/%m/%Y-%H:%m")
      options_fn = os.path.join(self.parent_dir, f'training_options_{dt_string}.json')
      with open(options_fn, 'w') as file:
        json.dump(self.opts, file, indent=4)

    def load_results(self):
      loaded_dict = pd.read_pickle(self.results_fn)
      for key, value in loaded_dict.items():
         self.results[key] += value
          
    def get_generator(self):
      g_opts = self.opts["generator_options"]
      try:
          in_channels = g_opts['in_channels']
          out_channels = g_opts['out_channels']
          model_name = g_opts['model_name']

          if g_opts['build_generator']:
              model = CustomGenerator(g_opts)
          elif model_name.lower() == 'unet':
              model = UNet(in_channels, out_channels)
          elif model_name.lower() == 'convit':
              pass
          elif model_name.lower() == 'siren':
              pass
          else:
              raise ValueError(f'Unknown model: {model_name}')
          return model
          
      except KeyError as e:
          raise AssertionError(f'Invalid generator options: {e}')
        
    def get_discriminator(self):
        d_opts = self.opts["discriminator_options"]
        try:
            in_channels = d_opts['in_channels']
            model_name = d_opts['model_name']
            if model_name == 'cd':
                model = ConditionalDiscriminator(in_channels)
            #elif model_name == '':
              # --------
            else:
              raise ValueError(f'Invalid model: {model_name}')
        except KeyError:
            raise AssertionError("Missing option for discriminator.")
        return model
    
    def save_checkpoint(self, fn):
      torch.save({
            'fold': self.fold,
            'epoch': self.epoch,
            'batch_idx': self.batch_idx,
            'best_val_loss': self.best_val_loss,
            'best_val_epoch':self.best_val_epoch,
            "best_pt_loss": self.best_pt_loss,
            "best_pt_epoch": self.best_pt_epoch,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.g_optimizer.state_dict(),
            'optimizer_d_state_dict': self.d_optimizer.state_dict(),
            'scheduler_state_dict' : self.scheduler.state_dict()
      }, fn)

    def load_checkpoint(self, fn):

      self.generator = self.get_generator()
      self.discriminator = self.get_discriminator()

      self.generator.to(self.device)
      self.discriminator.to(self.device)

      self.g_optimizer = torch.optim.Adam(self.generator.parameters(), lr=self.opts["lr_g"], betas=(0.5, 0.999))
      self.d_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=self.opts["lr_d"], betas=(0.5, 0.999))

      self.scheduler = get_scheduler(self.g_optimizer, self.opts)

      checkpoint = torch.load(fn, map_location = self.device)
      self.generator.load_state_dict(checkpoint['generator_state_dict'])
      self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
      self.g_optimizer.load_state_dict(checkpoint['optimizer_g_state_dict'])
      self.d_optimizer.load_state_dict(checkpoint['optimizer_d_state_dict'])
      self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
      self.epoch = checkpoint['epoch']
      self.fold = checkpoint['fold']
      self.best_val_epoch = checkpoint['best_val_epoch']
      self.best_val_loss = checkpoint['best_val_loss']

    def save_reload_epoch(self):
      latest_checkpoint_path = os.path.join(self.checkpoints_dir, f'last_checkpoint.pth')

      self.save_checkpoint(latest_checkpoint_path)
      #clear cache and refresh memory
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
        del self.generator, self.discriminator, self.g_optimizer, self.d_optimizer, self.scheduler
        torch.cuda.empty_cache()
      self.load_checkpoint(latest_checkpoint_path)

    def load_base_model(self, model_fn):
      try:
        self.load_checkpoint(model_fn)
      except Exception:
        raise AssertionError('Could not load checkpoint %s' % model_fn)
      self.epoch = 0
      self.fold = 0
              