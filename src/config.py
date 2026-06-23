"""
Configuration for T(N)SBG experiments
"""

import torch
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

@dataclass
class ModelConfig:
    """Neural network model configuration"""
    architecture: str = 'unet'
    channels: int = 128
    depth: int = 4
    attention_resolutions: list = field(default_factory=lambda: [16, 8])
    use_dilation: bool = True
    dropout: float = 0.1
    use_ema: bool = True
    ema_decay: float = 0.9999

    num_res_blocks: int = 2
    use_single_downsample: bool = False

    normalization: str = 'batch_norm'  

    ngf: int = 128  
    num_classes: int = 232  
    logit_transform: bool = False  

    prediction_target: str = 'score'  

    dual_head: bool = False  

    dual_head_mode: str = 'vector'

@dataclass
class NoiseConfig:
    """Noise and sampling configuration"""
    sigma_min: float = 0.01
    sigma_max: float = 50.0
    num_levels: int = 20
    steps_per_level: int = 200

    algorithm: str = 'TNSBG'  

    q0: float = 1.3  

    lambda_param: float = 0.6
    kappa: float = 0.9

    schedule_method: str = 'log_linear'  

    quantile_beta: float = 2.0  
    quantile_overlap: float = 0.05  

    epsilon: float = 1e-12
    score_clip: Optional[float] = None  

@dataclass
class SamplingConfig:
    """Sampling dynamics configuration"""
    step_size: float = 2e-5  
    D0: float = 0.5  
    step_scaling: str = 'sigma_ratio_squared'  
    denoise: bool = True  

    update_clip_enabled: bool = False
    update_clip_rms: float = 0.1  

    dynamic_thresh_enabled: bool = False
    dynamic_thresh_quantile: float = 0.995  
    dynamic_thresh_at_level_end: bool = True  

    langevin_clamp_enabled: bool = False
    langevin_clamp_min: float = 0.0  
    langevin_clamp_max: float = 1.0  

    langevin_clamp_mode: str = 'every_step'

@dataclass
class TrainingConfig:
    """Training configuration"""
    batch_size: int = 128
    num_epochs: int = 1000
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    gradient_clip: Optional[float] = 1.0
    

    optimizer: str = 'adam'
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    

    lr_schedule: str = 'cosine'  
    warmup_steps: int = 1000  

    lr_warmup_steps: int = 5000  

    ema_warmup_steps: int = 5000  
    

    log_interval: int = 100
    save_interval: int = 5000
    eval_interval: int = 5000
    sample_interval: int = 1000
    num_eval_samples: int = 50000  
    

    use_loss_weight: bool = True
    loss_weight_type: str = 'sigma_inverse_squared'  

    lambda_q: float = 0.01  

    tsallis_weight_delay_steps: int = 0  
    tsallis_weight_warmup_steps: int = 1000  
    log_weight_clip_enabled: bool = True  
    log_weight_clip_min: float = -10.0  
    log_weight_clip_max: float = 10.0   
    weight_uniform_mix: float = 0.0  

@dataclass
class ContaminationConfig:
    """
    Contamination configuration for robustness testing.

    Supports two types:
    - 'block': Localized patch contamination (simulates occlusions, artifacts)
    - 'pixel': Random scattered pixel contamination (simulates salt-and-pepper noise)

    The contamination is DISABLED by default (epsilon=0.0). To enable, set
    epsilon > 0 in the YAML config.

    Reference: Huber contamination model for heavy-tailed robustness testing.
    """

    enabled: bool = False  

    type: str = 'block'

    epsilon: float = 0.0

    patch_size: int = 6

    num_pixels: int = 36

    amplitude: float = 0.5

    seed: Optional[int] = None

@dataclass
class DataConfig:
    """Data configuration"""
    dataset: str = 'cifar10'  
    data_dir: str = './data'
    image_size: int = 32
    channels: int = 3

    use_augmentation: bool = False
    horizontal_flip: bool = True
    random_crop: bool = False

    normalize_to_01: bool = True  
    use_dequantization: bool = True  
    logit_transform: bool = False  

    max_train_samples: int = None

    contamination: ContaminationConfig = field(default_factory=ContaminationConfig)

@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    name: str = 'tnsbg_experiment'
    seed: int = 42
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    runs_root: str = './training_runs'
    run_name: Optional[str] = None
    run_dir: Optional[str] = None

    use_noise_cache: bool = False  
    noise_cache_workers: int = 16  
    noise_file: Optional[str] = None  

    model: ModelConfig = field(default_factory=ModelConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    output_dir: str = './outputs'
    checkpoint_dir: str = './checkpoints'
    sample_dir: str = './samples'
    log_dir: str = './logs'

def get_mnist_config() -> ExperimentConfig:
    """Configuration for MNIST dataset"""
    config = ExperimentConfig(name='tnsbg_mnist')
    

    config.data.dataset = 'mnist'
    config.data.image_size = 32
    config.data.channels = 1
    

    config.noise.num_levels = 15
    config.noise.steps_per_level = 200
    config.noise.sigma_min = 0.01
    config.noise.sigma_max = 10.0
    

    config.model.channels = 64
    config.model.depth = 4
    

    config.training.batch_size = 256
    config.training.num_epochs = 500
    
    return config

def get_cifar10_config() -> ExperimentConfig:
    """Configuration for CIFAR-10 dataset"""
    config = ExperimentConfig(name='tnsbg_cifar10')
    

    config.data.dataset = 'cifar10'
    config.data.image_size = 32
    config.data.channels = 3
    

    config.noise.num_levels = 20
    config.noise.steps_per_level = 200
    config.noise.sigma_min = 0.01
    config.noise.sigma_max = 50.0
    

    config.model.channels = 128
    config.model.depth = 4
    

    config.training.batch_size = 128
    config.training.num_epochs = 1000
    
    return config

def get_celeba_config() -> ExperimentConfig:
    """Configuration for CelebA dataset"""
    config = ExperimentConfig(name='tnsbg_celeba')
    

    config.data.dataset = 'celeba'
    config.data.image_size = 64
    config.data.channels = 3
    

    config.noise.num_levels = 30
    config.noise.steps_per_level = 200
    config.noise.sigma_min = 0.01
    config.noise.sigma_max = 100.0
    

    config.model.channels = 256
    config.model.depth = 5
    config.model.attention_resolutions = [32, 16, 8]
    

    config.training.batch_size = 64
    config.training.num_epochs = 500
    config.training.gradient_clip = 1.0
    
    return config

def get_config(dataset: str = 'cifar10', algorithm: str = 'TNSBG') -> ExperimentConfig:
    """
    Get configuration for specific dataset and algorithm
    
    Args:
        dataset: Dataset name ('mnist', 'cifar10', 'celeba')
        algorithm: Algorithm type ('TSMLD' or 'TNSBG')
    
    Returns:
        ExperimentConfig object
    """

    if dataset.lower() == 'mnist':
        config = get_mnist_config()
    elif dataset.lower() in ['cifar10', 'cifar-10']:
        config = get_cifar10_config()
    elif dataset.lower() == 'celeba':
        config = get_celeba_config()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    

    config.noise.algorithm = algorithm.upper()
    config.name = f"{algorithm.lower()}_{dataset.lower()}"
    
    return config

def save_config(config: ExperimentConfig, path: str):
    """Save configuration to file"""
    import json
    from dataclasses import asdict
    
    config_dict = asdict(config)
    with open(path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    print(f"Configuration saved to {path}")

def load_config(path: str) -> ExperimentConfig:
    """Load configuration from file (supports both JSON and YAML)"""
    import json

    if path.endswith('.yaml') or path.endswith('.yml'):
        import yaml
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
    else:
        with open(path, 'r') as f:
            config_dict = json.load(f)

    def dict_to_dataclass(cls, data):
        from dataclasses import is_dataclass
        if isinstance(data, dict):

            if hasattr(cls, '__dataclass_fields__'):
                fieldtypes = {f.name: f.type for f in cls.__dataclass_fields__.values()}

                field_mapping = {'D_0': 'D0'}
                normalized_data = {}
                for k, v in data.items():
                    normalized_key = field_mapping.get(k, k)
                    field_type = fieldtypes.get(normalized_key, type(v))

                    if hasattr(field_type, '__dataclass_fields__') and isinstance(v, dict):
                        normalized_data[normalized_key] = dict_to_dataclass(field_type, v)
                    else:
                        normalized_data[normalized_key] = dict_to_dataclass(field_type, v)
                return cls(**normalized_data)
            return data
        return data

    config = dict_to_dataclass(ExperimentConfig, config_dict)
    print(f"Configuration loaded from {path}")
    return config

def print_config(config: ExperimentConfig):
    """Print configuration in a readable format"""
    import json
    from dataclasses import asdict
    
    print("\n" + "="*60)
    print(f"Experiment Configuration: {config.name}")
    print("="*60)
    
    config_dict = asdict(config)
    for section, params in config_dict.items():
        if isinstance(params, dict):
            print(f"\n{section.upper()}:")
            for key, value in params.items():
                print(f"  {key}: {value}")
        else:
            print(f"\n{section}: {params}")
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":

    print("Testing Configuration Module")
    print("-" * 40)
    

    mnist_config = get_config('mnist', 'TSMLD')
    print_config(mnist_config)
    

    cifar_config = get_config('cifar10', 'TNSBG')
    print_config(cifar_config)
    

    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = os.path.join(tmpdir, 'test_config.json')
        save_config(cifar_config, config_path)
        loaded_config = load_config(config_path)
        print("Config successfully saved and loaded!")
