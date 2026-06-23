"""
Generation script for T(N)SBG
Generate samples using trained models
"""

import torch
import torch.nn as nn
import numpy as np
import os
import argparse
from typing import Optional
from tqdm import tqdm

from config import load_config, ExperimentConfig
from models import UNet
from samplers import TSMLDSampler, TNSBGSampler, AnnealedSampler
from data_loader import save_image_grid, unnormalize

def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """
    Load trained model from checkpoint

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        model, config, ema_shadow
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config_dict = checkpoint.get('config', {})

    config = ExperimentConfig()
    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)

    from models import get_channel_multipliers, RefineNetNCSN, CondRefineNetDilated, RefineNetDilated

    architecture = config.model.architecture
    prediction_target = getattr(config.model, 'prediction_target', 'score')

    if architecture == 'refinenet':
        if prediction_target == 'unconditional':
            print("Building RefineNetDilated (Unconditional - no noise level input)...")
            model = RefineNetDilated(config)
        else:
            print("Building CondRefineNetDilated (NCSNv2 architecture)...")
            model = CondRefineNetDilated(config)
    elif architecture == 'refinenet_ncsn':

        model = RefineNetNCSN(
            in_channels=config.data.channels,
            out_channels=config.data.channels,
            channels=config.model.channels,
            num_res_blocks=config.model.num_res_blocks,
            dropout=0.0,  
            attention_resolutions=config.model.attention_resolutions,
            image_size=config.data.image_size,
            num_classes=config.noise.num_levels,
            use_single_downsample=config.model.use_single_downsample,
            normalization=getattr(config.model, 'normalization', 'batch_norm')
        )
    else:

        channel_multipliers = get_channel_multipliers(config.model.depth)

        dilation_rates = None
        if not config.model.use_dilation:
            dilation_rates = [1] * len(channel_multipliers)

        model = UNet(
            in_channels=config.data.channels,
            out_channels=config.data.channels,
            channels=config.model.channels,
            channel_multipliers=channel_multipliers,
            num_res_blocks=2,
            dropout=0.0,  
            attention_resolutions=config.model.attention_resolutions,
            dilation_rates=dilation_rates,
            image_size=config.data.image_size,
            conditional=True
        )

    model = model.to(device)
    

    model.load_state_dict(checkpoint['model_state_dict'])
    

    ema_shadow = checkpoint.get('ema_shadow', None)
    
    print(f"Model loaded from: {checkpoint_path}")
    print(f"Trained for {checkpoint.get('epoch', 0)} epochs, {checkpoint.get('global_step', 0)} steps")
    
    return model, config, ema_shadow

def apply_ema_weights(model: nn.Module, ema_shadow: dict):
    """
    Apply EMA weights to model
    
    Args:
        model: PyTorch model
        ema_shadow: Dictionary of EMA parameters
    """
    if ema_shadow is not None:
        for name, param in model.named_parameters():
            if name in ema_shadow:
                param.data = ema_shadow[name]
        print("EMA weights applied")

def generate_samples(
    model: nn.Module,
    config: ExperimentConfig,
    num_samples: int = 16,
    batch_size: int = 16,
    device: torch.device = torch.device('cpu'),
    verbose: bool = True
) -> torch.Tensor:
    """
    Generate samples using trained model
    
    Args:
        model: Trained score model
        config: Experiment configuration
        num_samples: Total number of samples to generate
        batch_size: Batch size for generation
        device: Device for computation
        verbose: Show progress bar
    
    Returns:
        Generated samples tensor
    """
    model.eval()

    log_sigma_min = np.log(config.noise.sigma_min)
    log_sigma_max = np.log(config.noise.sigma_max)
    log_sigmas = np.linspace(log_sigma_max, log_sigma_min, config.noise.num_levels)
    sigma_schedule = np.exp(log_sigmas)

    dual_head = getattr(config.model, 'dual_head', False)

    def score_fn(x, sigma, q):
        with torch.no_grad():

            if isinstance(sigma, torch.Tensor):
                sigma_val = sigma.item()
            else:
                sigma_val = float(sigma)

            level_idx = int(np.argmin(np.abs(sigma_schedule - sigma_val)))

            batch_size = x.shape[0]
            level_idx_batch = torch.full((batch_size,), level_idx,
                                        dtype=torch.long, device=x.device)

            output = model(x, level_idx_batch)

            if isinstance(output, tuple):
                return output[0]  
            return output

    prediction_target = getattr(config.model, 'prediction_target', 'score')
    print(f"Prediction target: {prediction_target}")

    update_clip_enabled = getattr(config.sampling, 'update_clip_enabled', False)
    update_clip_rms = getattr(config.sampling, 'update_clip_rms', 0.1)
    dynamic_thresh_enabled = getattr(config.sampling, 'dynamic_thresh_enabled', False)
    dynamic_thresh_quantile = getattr(config.sampling, 'dynamic_thresh_quantile', 0.995)
    dynamic_thresh_at_level_end = getattr(config.sampling, 'dynamic_thresh_at_level_end', True)

    if update_clip_enabled:
        print(f"Update clipping enabled: RMS threshold = {update_clip_rms}")
    if dynamic_thresh_enabled:
        print(f"Dynamic thresholding enabled: quantile = {dynamic_thresh_quantile}")

    if config.noise.algorithm == 'TSMLD':
        base_sampler = TSMLDSampler(
            score_fn=score_fn,
            q0=config.noise.q0,
            base_step_size=config.sampling.step_size,
            D0=config.sampling.D0,
            device=device,
            step_scaling=config.sampling.step_scaling,
            prediction_target=prediction_target,
            update_clip_enabled=update_clip_enabled,
            update_clip_rms=update_clip_rms,
            dynamic_thresh_enabled=dynamic_thresh_enabled,
            dynamic_thresh_quantile=dynamic_thresh_quantile,
            dynamic_thresh_at_level_end=dynamic_thresh_at_level_end,
        )
    else:  
        base_sampler = TNSBGSampler(
            score_fn=score_fn,
            sigma_min=config.noise.sigma_min,
            sigma_max=config.noise.sigma_max,
            lambda_param=config.noise.lambda_param,
            kappa=config.noise.kappa,
            base_step_size=config.sampling.step_size,
            D0=config.sampling.D0,
            device=device,
            step_scaling=config.sampling.step_scaling,
            prediction_target=prediction_target,
            update_clip_enabled=update_clip_enabled,
            update_clip_rms=update_clip_rms,
            dynamic_thresh_enabled=dynamic_thresh_enabled,
            dynamic_thresh_quantile=dynamic_thresh_quantile,
            dynamic_thresh_at_level_end=dynamic_thresh_at_level_end,
        )
    
    sampler = AnnealedSampler(
        base_sampler,
        num_levels=config.noise.num_levels,
        sigma_min=config.noise.sigma_min,
        sigma_max=config.noise.sigma_max
    )
    

    all_samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    if verbose:
        pbar = tqdm(total=num_samples, desc="Generating samples")
    
    for i in range(num_batches):
        current_batch_size = min(batch_size, num_samples - i * batch_size)

        samples = sampler.sample_batch(
            batch_size=current_batch_size,
            shape=(config.data.channels,
                   config.data.image_size,
                   config.data.image_size),
            num_steps_per_level=config.noise.steps_per_level,
            verbose=False
        )
        
        all_samples.append(samples)
        
        if verbose:
            pbar.update(current_batch_size)
    
    if verbose:
        pbar.close()
    

    all_samples = torch.cat(all_samples, dim=0)
    
    return all_samples

def main():
    parser = argparse.ArgumentParser(description='Generate samples using trained T(N)SBG model')
    parser.add_argument('checkpoint', type=str,
                        help='Path to model checkpoint')
    parser.add_argument('--num_samples', type=int, default=100,
                        help='Number of samples to generate')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for generation')
    parser.add_argument('--output_dir', type=str, default='./generated',
                        help='Directory to save generated samples')
    parser.add_argument('--grid_size', type=int, default=10,
                        help='Grid size for visualization (grid_size x grid_size)')
    parser.add_argument('--grid_rows', type=int, default=None,
                        help='Number of rows for grid (overrides grid_size)')
    parser.add_argument('--grid_cols', type=int, default=None,
                        help='Number of columns for grid (overrides grid_size)')
    parser.add_argument('--use_ema', action='store_true',
                        help='Use EMA weights if available')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use for generation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--save_all', action='store_true',
                        help='Save all individual samples (default: only first 100)')

    args = parser.parse_args()
    

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    

    os.makedirs(args.output_dir, exist_ok=True)
    

    model, config, ema_shadow = load_model(args.checkpoint, device)
    

    if args.use_ema and ema_shadow is not None:
        apply_ema_weights(model, ema_shadow)
    

    print(f"\nGenerating {args.num_samples} samples...")
    print(f"Algorithm: {config.noise.algorithm}")
    print(f"Dataset: {config.data.dataset}")
    print(f"Image size: {config.data.image_size}x{config.data.image_size}")
    
    samples = generate_samples(
        model, config,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=device,
        verbose=True
    )
    
    print(f"Generated {samples.shape[0]} samples")
    

    individual_dir = os.path.join(args.output_dir, 'individual')
    os.makedirs(individual_dir, exist_ok=True)

    num_to_save = samples.shape[0] if args.save_all else min(100, samples.shape[0])
    print(f"Saving {num_to_save} individual images...")
    for i in tqdm(range(num_to_save), desc="Saving images"):
        sample_path = os.path.join(individual_dir, f'sample_{i:05d}.png')
        save_image_grid(samples[i:i+1], sample_path, nrow=1)
    

    if args.grid_rows and args.grid_cols:

        grid_rows, grid_cols = args.grid_rows, args.grid_cols
        grid_samples = samples[:grid_rows * grid_cols]
        grid_path = os.path.join(args.output_dir, f'grid_{grid_rows}x{grid_cols}.png')
        save_image_grid(grid_samples, grid_path, nrow=grid_cols)
        print(f"Grid visualization ({grid_rows}x{grid_cols}) saved to: {grid_path}")
    else:

        grid_samples = samples[:args.grid_size**2]
        grid_path = os.path.join(args.output_dir, f'grid_{args.grid_size}x{args.grid_size}.png')
        save_image_grid(grid_samples, grid_path, nrow=args.grid_size)
        print(f"Grid visualization saved to: {grid_path}")
    

    all_path = os.path.join(args.output_dir, 'all_samples.pt')
    torch.save(samples, all_path)
    print(f"All samples saved to: {all_path}")
    

    print("\nSample statistics:")
    print(f"  Shape: {samples.shape}")
    print(f"  Range: [{samples.min():.3f}, {samples.max():.3f}]")
    print(f"  Mean: {samples.mean():.3f}")
    print(f"  Std: {samples.std():.3f}")
    
    print("\nGeneration completed!")

if __name__ == "__main__":
    main()
