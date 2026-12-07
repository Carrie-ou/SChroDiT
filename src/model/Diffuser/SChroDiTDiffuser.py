'''
Greg Schuette 2024
'''
import torch
import os
from pathlib import Path
from .GaussianDiffusion import GaussianDiffusion
from .Unet import Unet
from .DiT import DiT
from .UDiT import UDiT
from .Trainer import Trainer
from .training_utils.DataLoader import DataLoader
from .training_utils.EmbeddedRegions import EmbeddedRegions
from .training_utils.ConfigDataset import ConfigDataset
from ...Conformations._Distances import Distances
from collections import OrderedDict

def pprint(message,flush=True,silent=False):
    if silent:
        return
    print(message,flush=flush)

###########################################
# Sample-generating diffusion model
class SChroDiTDiffuser(GaussianDiffusion):

    def __init__(
        self,
        filepath=None,
        silent=False,
        *,
        dim=64,
        cond_drop_prob = 0.5,
        init_dim = None,
        out_dim = None,
        dim_mults=(1, 2, 4, 8),
        channels = 2,
        resnet_block_groups = 8,
        learned_variance = False,
        learned_sinusoidal_cond = False,
        random_fourier_features = False,
        learned_sinusoidal_dim = 16,
        attn_dim_head = 32,
        attn_heads = 4,
        embedding_dimensions=(1, 256, 256),
        null_parameter=None,
        # GaussianDiffusion parameters
        image_size=32,
        timesteps = 1000,
        sampling_timesteps = None,
        objective = 'pred_noise',
        beta_schedule = 'cosine',
        ddim_sampling_eta = 1.,
        offset_noise_strength = 0.,
        min_snr_loss_weight = False,
        min_snr_gamma = 5,
        # [INS-AWARE] Insulation-aware loss
        use_insulation_loss = False,
        lambda_ins = 0.1,
        # [INS-EVAL] Eval-aligned insulation aux loss on TARGET
        use_insulation_eval_loss = False,
        lambda_ins_eval = 0.0,
        # [DISTILL] Knowledge distillation
        distill_teacher = None,
        lambda_distill = 0.0,
        distill_mode = 'x0',
        distill_feature_pairs = None,
        # [LRW] Long-range-weighted primary diffusion loss (SepRamp)
        sep_weight = False,
        sep_alpha = 3.0,
        # [MSL] Multi-scale auxiliary loss (Tier-1 Scheme 2)
        multiscale_loss = False,
        multiscale_weights = (0.5, 0.5, 0.5),
        # [FREQ] Frequency-domain auxiliary loss (Tier-1 Scheme 3)
        freq_loss = False,
        freq_lambda = 0.5,
        freq_eps = 1e-3,
        # Data parameters
        dtype=torch.float,
        device='cpu',
        model=None
    ):

        self.silent=silent

        # U-Net parameters
        if model is None:
            unet = Unet(
                dim=dim,
                cond_drop_prob = cond_drop_prob,
                init_dim = init_dim,
                out_dim = out_dim,
                dim_mults=dim_mults,
                channels = channels,
                resnet_block_groups = resnet_block_groups,
                learned_variance = learned_variance,
                learned_sinusoidal_cond = learned_sinusoidal_cond,
                random_fourier_features = random_fourier_features,
                learned_sinusoidal_dim = learned_sinusoidal_dim,
                attn_dim_head = attn_dim_head,
                attn_heads = attn_heads,
                embedding_dimensions=embedding_dimensions,
                null_parameter=null_parameter
            )
        else:
            unet = model


        # GaussianDiffusion parameters
        super().__init__(
            model=unet,
            image_size=image_size,
            timesteps = timesteps,
            sampling_timesteps = sampling_timesteps,
            objective = objective,
            beta_schedule = beta_schedule,
            ddim_sampling_eta = ddim_sampling_eta,
            offset_noise_strength = offset_noise_strength,
            min_snr_loss_weight = min_snr_loss_weight,
            min_snr_gamma = min_snr_gamma,
            use_insulation_loss = use_insulation_loss,
            lambda_ins = lambda_ins,
            use_insulation_eval_loss = use_insulation_eval_loss,
            lambda_ins_eval = lambda_ins_eval,
            distill_teacher = distill_teacher,
            lambda_distill = lambda_distill,
            distill_mode = distill_mode,
            distill_feature_pairs = distill_feature_pairs,
            sep_weight = sep_weight,
            sep_alpha = sep_alpha,
            multiscale_loss = multiscale_loss,
            multiscale_weights = multiscale_weights,
            freq_loss = freq_loss,
            freq_lambda = freq_lambda,
            freq_eps = freq_eps,
            embedding_dimensions = embedding_dimensions,
        )

        if filepath is not None:
            self.load(filepath)

    @property
    def dtype(self):
        for p in self.parameters():
            return p.dtype

    @property
    def device(self):
        for p in self.parameters():
            return p.device
    
    def load(self,filepath_or_ordered_dict,strict=True):
        if isinstance(filepath_or_ordered_dict,(str,Path)):
            filepath_or_ordered_dict = torch.load(filepath_or_ordered_dict,map_location=self.device)
            if isinstance(filepath_or_ordered_dict,dict):
                assert 'model' in filepath_or_ordered_dict, 'The file appears to be improperly formatted for a SChroDiTDiffuser.'
                filepath_or_ordered_dict = filepath_or_ordered_dict['model']
        assert isinstance(filepath_or_ordered_dict,OrderedDict), f'Expected path to file or OrderedDict. Received {type(filepath_or_ordered_dict).__name__}.'
        # Backwards-compat: older DiT checkpoints named the position-bias module
        # `grpb`; current code renamed it to `pos_bias`. Remap the prefix so
        # external checkpoints (e.g. --init_from from a pre-rename run) load.
        if any(k.startswith('model.grpb.') for k in filepath_or_ordered_dict):
            filepath_or_ordered_dict = OrderedDict(
                (k.replace('model.grpb.', 'model.pos_bias.') if k.startswith('model.grpb.') else k, v)
                for k, v in filepath_or_ordered_dict.items()
            )
        # Drop keys whose shape differs from the current model's params. With
        # strict=False, torch still raises on shape mismatch (it only tolerates
        # missing/unexpected keys). Dropping them turns them into missing keys so
        # they keep their constructed init -- the intended behaviour for
        # warm-starting across an arch change (e.g. patch_size 4->1 makes
        # patch_embed.proj (384,2,4,4)->(384,2,1,1); channels 32->2 makes
        # output_proj (32,384)->(2,384), and output_proj stays zero-init so the
        # step-0 prediction equals the dit_base noise prediction, safe).
        own_state = self.state_dict()
        shape_mismatch = [k for k in list(filepath_or_ordered_dict.keys())
                          if k in own_state
                          and filepath_or_ordered_dict[k].shape != own_state[k].shape]
        if shape_mismatch:
            print(f'[load] strict=False: {len(shape_mismatch)} shape-mismatched key(s) '
                  f'dropped (kept their init), e.g. {shape_mismatch[:6]}', flush=True)
            filepath_or_ordered_dict = OrderedDict(
                (k, v) for k, v in filepath_or_ordered_dict.items()
                if k not in shape_mismatch
            )
        missing, unexpected = self.load_state_dict(filepath_or_ordered_dict, strict=strict)
        if not strict:
            # Used by --init_from to warm-start a model that has newly-added
            # modules (e.g. global_residual) absent from the source checkpoint;
            # those params keep their constructed init (zero-init final layer).
            if missing:
                print(f'[load] strict=False: {len(missing)} missing key(s) kept their init, e.g. {missing[:6]}', flush=True)
            if unexpected:
                print(f'[load] strict=False: {len(unexpected)} unexpected key(s) ignored, e.g. {unexpected[:6]}', flush=True)
        return missing, unexpected

    @staticmethod
    def from_dict(data):
        if isinstance(data,OrderedDict):
            # Use default values. Likely from before configurations saved. 
            schrodit_diffuser = SChroDiTDiffuser()
        else:
            assert isinstance(data,dict), f'Expected data to be a dict or OrderedDict. Received {type(data).__name__}.'
            assert 'model' in data, 'Expected data dictionary to contain "model" key.'
            assert isinstance(data['model'],OrderedDict), (
                'The "model" key in the passed dictionary should contain an OrderedDict. '
                f'It is actually a(n) {type(data["model"]).__name__}.'
            )
            if 'unet_config' in data or 'diffusion_config' in data:
                # Loading from file that was created by the refined class
                not_present = ''
                not_present+= '' if 'unet_config' in data else 'unet_config'
                not_present+= '' if 'diffusion_config' in data else 'diffusion_config'
                if not_present:
                    present = 'unet_config' if not_present == 'diffusion_config' else 'diffusion_config'
                    raise Exception(
                        'Regardless, a passed dictionary should have a "model" key containing the OrderedDict '
                        'with the diffuser\'s model parameters (which appears to be satisfied). '
                        'Otherwise, expected the dictionary to contain either BOTH "unet_config" and '
                        '"diffusion_config" keys (corresponding to files created by this class) or '
                        'NEITHER of these keys (corresponding to files created by legacy code). However, the '
                        f'provided dict contains "{present}" but not "{not_present}".'
                    )

                unet_config = data['unet_config']
                # Detect model type by config keys
                if unet_config.get('u_dit', False):
                    # U-DiT model
                    udit = UDiT(**unet_config)
                    schrodit_diffuser = SChroDiTDiffuser(
                        model=udit,
                        **data['diffusion_config']
                    )
                elif 'patch_size' in unet_config:
                    # Backward compat: old checkpoints use use_genomic_bias
                    if 'use_genomic_bias' in unet_config:
                        unet_config['position_bias'] = 'grpb' if unet_config.pop('use_genomic_bias') else 'none'
                    dit = DiT(**unet_config)
                    schrodit_diffuser = SChroDiTDiffuser(
                        model=dit,
                        **data['diffusion_config']
                    )
                else:
                    # Trainer-saved U-Net checkpoints record embedding_dimensions in BOTH
                    # unet_config and diffusion_config (same value, 2026-11-12 unet_600k
                    # first instance); merging both as kwargs collides with
                    # "got multiple values for keyword argument" -> unet_config wins overlap.
                    diff_cfg = {k: v for k, v in data['diffusion_config'].items()
                                if k not in data['unet_config']}
                    schrodit_diffuser = SChroDiTDiffuser(
                        **data['unet_config'],
                        **diff_cfg
                    )
                data = data['model']
            else:
                return SChroDiTDiffuser.from_dict(data['model'])
        # Backward compat: old checkpoints used 'grpb' as attribute name
        if any(k.startswith('model.grpb.') for k in data):
            data = {k.replace('model.grpb.', 'model.pos_bias.') if k.startswith('model.grpb.') else k: v for k, v in data.items()}
        schrodit_diffuser.load_state_dict(data)
        return schrodit_diffuser
    
    @staticmethod
    def from_file(filepath,dtype=torch.float,device='cpu'):
        data = torch.load(filepath, map_location='cpu')
        return SChroDiTDiffuser.from_dict(data)

    def get_dataloader(self,embeddings_directory,configuration_filepath,**kwargs):
        # Auto-detect rank/world_size from environment (avoid creating Accelerator here
        # to prevent double-init conflict with Trainer)
        if 'rank' not in kwargs and 'world_size' not in kwargs:
            # accelerate launch sets these env vars
            rank_env = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', -1)))
            ws_env = int(os.environ.get('WORLD_SIZE', -1))
            if rank_env >= 0 and ws_env > 1:
                kwargs['rank'] = rank_env
                kwargs['world_size'] = ws_env
        # Auto-detect sp_size from env if not provided
        if 'sp_size' not in kwargs:
            sp_env = int(os.environ.get('SP_SIZE', 1))
            if sp_env > 1:
                kwargs['sp_size'] = sp_env
        return SChroDiTDiffuserDataLoader(
            embeddings_directory=embeddings_directory,
            configuration_filepath=configuration_filepath,
            **kwargs
        )

    def sample(self, embeddings, cond_scale = 6., rescaled_phi = 0.7, coordinates=True):
        samples = Distances(super().sample(embeddings, cond_scale = cond_scale, rescaled_phi = rescaled_phi)) # Runs with torch.no_grad
        samples.unfold_().unnormalize_()
        # If coordinates are desired, return coordinates. Otherwise, return the raw (uncorrected) distance maps
        if coordinates:
            return samples.coordinates # Runs with gradients active
        return samples
    
    def get_trainer(
        self,
        data_loader=None,
        save_folder=None,
        results_folder=None,
        *,
        embeddings_directory=None,
        configuration_filepath=None,
        **kwargs
    ):
        # Silent should really only need to be passed when THIS object is initialized, 
        # but consider the case in which it was specified separately. 
        if 'silent' not in kwargs:
            kwargs['silent'] = self.silent

        # Get the results folder
        assert (results_folder is None) ^ (save_folder is None), (
            'One of save_folder or results_folder MUST be defined. However, they are '
            'synonyms, so ONLY ONE of them may be defined. '
            f'Received {type(results_folder)} and {type(save_folder)} for results_folder and save_folder, respectively.'
        )
        results_folder = results_folder if save_folder is None else save_folder
        assert isinstance(results_folder,(str,Path)), (
            'results_folder (synonym: save_folder) must be a string or pathlib.Path instance. '
            f'Received {type(results_folder)}'
        )
        
        # Handle the DataLoader if need be. 
        if data_loader is None:
            assert isinstance(embeddings_directory,(str,Path)) and isinstance(configuration_filepath,(str,Path)), (
                'If no DataLoader instance is passed via the data_loader argument, then both '
                'embeddings_directory and configuration_filepath must be passed as either pathlib.Path '
                'or str instances, indicating the location of each relevant training data. However, '
                f'embeddings_directory and configuration_filepath are {type(embeddings_directory)} '
                f'and {type(configuration_filepath)} instances, respectively.'
            )
            data_loader = self.get_dataloader(
                embeddings_directory=embeddings_directory,
                configuration_filepath=configuration_filepath,
                **kwargs
            )

        # Initialize the Trainer. 
        return SChroDiTDiffuserTrainer(
            schrodit_diffuser=self,
            data_loader=data_loader,
            results_folder=str(results_folder),
            **kwargs
        )

###########################################
# Dataloader
class SChroDiTDiffuserDataLoader(DataLoader):

    def __init__(
        self,
        embeddings_directory,
        configuration_filepath,
        silent=False,
        *,
        # EmbeddedRegions AND ConfigDataset arguments
        chromosomes=[str(k) for k in range(1,23)],
        # ConfigDataset arguments
        segment_length=64,
        remove_diagonal=False,
        normalize_distances=True,
        geos=None,
        organisms=None,
        cell_types=None,
        cell_numbers=None,
        replicates=None,
        allow_overlap=True,
        two_channels=False,
        try_GPU=True,
        mean_dist_fp=str(Path(__file__).parent/'support_data/mean_distance_by_separation.pt'),
        mean_sq_dist_fp=str(Path(__file__).parent/'support_data/mean_square_distance_by_separation.pt'),
        # DataLoader arguments
        drop_unmatched_pairs=True,
        shuffle = True,
        batch_size=128,
        n_batches_to_queue = 25,
        max_workers = 8,
        # Sharded loading: each rank loads only its chromosome subset
        rank=0,
        world_size=1,
        sp_size=1,
        **kwargs
    ):
        # Shard chromosomes across DP groups (SP group members share the same data)
        _all_chroms = sorted(chromosomes, key=lambda c: int(c))
        dp_rank = rank // sp_size
        dp_size = world_size // sp_size
        my_chroms = _all_chroms[dp_rank::dp_size] if dp_size > 1 else _all_chroms
        if dp_size > 1:
            pprint(f'Sharded loading: dp_rank {dp_rank}/{dp_size} (global rank {rank}, sp_size {sp_size}), chromosomes {my_chroms}', silent=silent)

        pprint('Loading Configuration Dataset',silent=silent)
        config_ds = ConfigDataset(
            configuration_filepath,
            segment_length=segment_length,
            remove_diagonal=remove_diagonal,
            batch_size=0,
            normalize_distances=normalize_distances,
            geos=geos,
            organisms=organisms,
            cell_types=cell_types,
            cell_numbers=cell_numbers,
            chroms=my_chroms,
            replicates=replicates,
            shuffle=False,
            allow_overlap=allow_overlap,
            two_channels=two_channels,
            try_GPU=try_GPU,
            mean_dist_fp=mean_dist_fp,
            mean_sq_dist_fp=mean_sq_dist_fp
        )

        pprint('Loading Embeddings',silent=silent)
        er = EmbeddedRegions(
            directory=embeddings_directory,
            chroms=my_chroms
        )

        pprint('Constructing DataLoader',silent=silent)
        super().__init__(
            config_ds,
            er,
            drop_unmatched_pairs=drop_unmatched_pairs,
            shuffle = shuffle,
            batch_size=batch_size,
            n_batches_to_queue = 25,
            max_workers = 8)

        pprint('DataLoader fully initialized',silent=silent)

# Sample-generating diffusion model's Trainer
class SChroDiTDiffuserTrainer(Trainer):

    def __init__(
        self,
        schrodit_diffuser,
        data_loader,
        results_folder,
        *,
        gradient_accumulate_every = 1,
        train_lr = 1e-4,
        train_num_steps = 600_000,
        adam_betas = (0.9, 0.99),
        save_and_sample_every = 5000,
        save_folder = None,
        amp = False,
        mixed_precision_type = 'fp16',
        split_batches = True,
        max_grad_norm = 1.,
        save_latest_only = False,
        load_and_save_in_parallel = False,
        sp_world_size = 1,
        compile_model = True,
        **kwargs
    ):

        super().__init__(
            schrodit_diffuser,
            data_loader,
            gradient_accumulate_every = gradient_accumulate_every,
            train_lr = train_lr,
            train_num_steps = train_num_steps,
            adam_betas = adam_betas,
            save_and_sample_every = save_and_sample_every,
            results_folder = results_folder,
            amp = amp,
            mixed_precision_type = mixed_precision_type,
            split_batches = split_batches,
            max_grad_norm = max_grad_norm,
            save_latest_only = save_latest_only,
            load_and_save_in_parallel=load_and_save_in_parallel,
            sp_world_size = sp_world_size,
            compile_model = compile_model,
        )


        

        
        