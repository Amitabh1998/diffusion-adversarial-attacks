"""
Prompt-to-Prompt (P2P) adversarial attacks.
Combines diffusion-based weather generation with latent space optimization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler

from src.config import (
    DEVICE, MEAN, STD, RANDOM_SEED,
    DIFFUSION_MODEL_ID,
    P2P_ITERATIONS, P2P_LEARNING_RATE, P2P_MSE_WEIGHT, P2P_ATTACK_WEIGHT
)


class P2PAttacker:
    """Prompt-to-Prompt adversarial attacker with latent optimization."""
    
    WEATHER_CONFIGS = {
        'fog': {
            'prompt': (
                "a traffic sign in thick dense fog, "
                "heavy foggy atmosphere, "
                "gray misty haze covering the scene, "
                "reduced visibility, fog particles in the air, "
                "atmospheric fog effect, realistic foggy weather"
            ),
            'strength': 0.36,
            'guidance_scale': 11.0
        },
        'snow': {
            'prompt': (
                "a traffic sign in heavy snowfall, "
                "snow covered, white snowflakes falling, "
                "winter blizzard conditions, snowy weather, "
                "frost and ice, cold winter atmosphere"
            ),
            'strength': 0.30,
            'guidance_scale': 11.0
        },
        'rain': {
            'prompt': (
                "a traffic sign in heavy rain, "
                "raindrops and water streaks, "
                "wet surface reflections, rainy weather, "
                "storm conditions"
            ),
            'strength': 0.35,
            'guidance_scale': 11.0
        }
    }
    
    NEGATIVE_PROMPT = (
        "clear weather, sunny, blue sky, high contrast, sharp edges, "
        "distorted, corrupted, noise, artifacts, blurry text"
    )
    
    def __init__(self, model_id=DIFFUSION_MODEL_ID, device=DEVICE):
        """
        Initialize P2P attacker.
        
        Args:
            model_id: HuggingFace model ID
            device: Device to use
        """
        self.device = device
        
        # Load pipeline
        print("Loading Stable Diffusion pipeline for P2P...")
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None
        ).to(device)
        
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        
        if hasattr(self.pipe, 'enable_attention_slicing'):
            self.pipe.enable_attention_slicing()
        
        # Get scheduler alphas for latent manipulation
        self.pipe.scheduler.set_timesteps(1000)
        self.alphas_cumprod = self.pipe.scheduler.alphas_cumprod.to(device).float()
        
        print("✅ P2P Pipeline loaded")
        
        # Normalization
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(STD).view(1, 3, 1, 1).to(device)
    
    def denormalize(self, tensor):
        """Denormalize tensor to [0, 1]."""
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return (tensor * self.std + self.mean).clamp(0, 1)
    
    def normalize(self, tensor):
        """Normalize tensor."""
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return (tensor - self.mean) / self.std
    
    def tensor_to_pil(self, tensor):
        """Convert tensor to PIL."""
        tensor = self.denormalize(tensor)
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        array = (tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        return Image.fromarray(array)
    
    def pil_to_tensor(self, pil_image):
        """Convert PIL to tensor."""
        array = np.array(pil_image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(self.device)
        return tensor
    
    def attack(self, image, label, models, weather_type='fog',
               iterations=P2P_ITERATIONS, lr=P2P_LEARNING_RATE,
               mse_weight=P2P_MSE_WEIGHT, attack_weight=P2P_ATTACK_WEIGHT):
        """
        Run P2P attack on a single image.
        
        Args:
            image: Input image tensor (normalized)
            label: True label
            models: Dictionary of target models
            weather_type: Weather type for base perturbation
            iterations: Number of optimization iterations
            lr: Learning rate for latent optimization
            mse_weight: Weight for MSE loss (preservation)
            attack_weight: Weight for attack loss
            
        Returns:
            tuple: (adversarial_pil, adversarial_normalized, adversarial_raw)
        """
        config = self.WEATHER_CONFIGS.get(weather_type, self.WEATHER_CONFIGS['fog'])
        
        # Convert to PIL and resize for SD
        pil_image = self.tensor_to_pil(image)
        original_size = pil_image.size
        pil_resized = pil_image.resize((512, 512), Image.LANCZOS)
        
        # Encode to latent
        with torch.no_grad():
            img_tensor = self.pil_to_tensor(pil_resized).unsqueeze(0) * 2 - 1
            latent = self.pipe.vae.encode(img_tensor.half()).latent_dist.sample() * 0.18215
        
        # Encode prompt
        prompt_embeds = self.pipe._encode_prompt(
            config['prompt'], self.device, 1, True, self.NEGATIVE_PROMPT
        )
        
        # Optimizable perturbation
        delta = torch.zeros_like(latent, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=lr)
        
        for iteration in range(iterations):
            optimizer.zero_grad()
            
            # Add perturbation
            perturbed_latent = latent + delta
            
            # Decode
            with torch.no_grad():
                decoded = self.pipe.vae.decode(perturbed_latent / 0.18215).sample
                decoded = (decoded / 2 + 0.5).clamp(0, 1)
            
            # Resize to model input size
            decoded_resized = F.interpolate(decoded, size=(224, 224), mode='bilinear')
            decoded_norm = self.normalize(decoded_resized)
            
            # Attack loss - maximize misclassification across all models
            attack_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            
            for model in models.values():
                model.eval()
                logits = model(decoded_norm.float())
                if hasattr(logits, 'logits'):
                    logits = logits.logits
                
                # Cross-entropy loss (minimize correct class probability)
                target = torch.tensor([label], device=self.device)
                ce_loss = F.cross_entropy(logits, target)
                attack_loss = attack_loss - ce_loss  # Negative because we want to maximize
            
            # MSE loss for preservation
            with torch.no_grad():
                orig_decoded = self.pipe.vae.decode(latent / 0.18215).sample
                orig_decoded = (orig_decoded / 2 + 0.5).clamp(0, 1)
            
            mse_loss = F.mse_loss(decoded, orig_decoded.detach())
            
            # Total loss
            total_loss = attack_weight * attack_loss + mse_weight * mse_loss
            
            # Backward (approximate gradients through VAE decoder)
            delta_grad = torch.autograd.grad(total_loss, delta, retain_graph=True)[0]
            delta.grad = delta_grad
            
            optimizer.step()
            
            # Clamp perturbation
            with torch.no_grad():
                delta.data = delta.data.clamp(-1, 1)
        
        # Generate final adversarial with diffusion
        with torch.no_grad():
            final_latent = latent + delta
            result = self.pipe(
                prompt=config['prompt'],
                negative_prompt=self.NEGATIVE_PROMPT,
                image=pil_resized,
                strength=config['strength'],
                guidance_scale=config['guidance_scale'],
                num_inference_steps=50,
                generator=torch.Generator(device=self.device).manual_seed(RANDOM_SEED)
            ).images[0]
        
        # Resize back
        result = result.resize(original_size, Image.LANCZOS)
        
        # Convert to tensors
        result_raw = self.pil_to_tensor(result)
        result_norm = self.normalize(result_raw).squeeze(0)
        
        return result, result_norm, result_raw
    
    def evaluate(self, test_loader, models, weather_type='fog', num_samples=64):
        """
        Evaluate P2P attack on test set.
        
        Args:
            test_loader: Test data loader
            models: Dictionary of models
            weather_type: Weather type
            num_samples: Number of samples to attack
            
        Returns:
            dict: Results including ASR per model
        """
        results = {name: {'correct': 0, 'fooled': 0} for name in models.keys()}
        sample_count = 0
        
        for images, labels in tqdm(test_loader, desc=f"P2P {weather_type}"):
            if sample_count >= num_samples:
                break
                
            images, labels = images.to(self.device), labels.to(self.device)
            
            for i in range(images.size(0)):
                if sample_count >= num_samples:
                    break
                
                image = images[i]
                label = labels[i].item()
                
                # Check if all models classify correctly
                all_correct = True
                for model in models.values():
                    model.eval()
                    with torch.no_grad():
                        pred = model(image.unsqueeze(0))
                        if hasattr(pred, 'logits'):
                            pred = pred.logits
                        if pred.argmax(1).item() != label:
                            all_correct = False
                            break
                
                if not all_correct:
                    continue
                
                # Run attack
                try:
                    _, adv_norm, _ = self.attack(image, label, models, weather_type)
                    adv_tensor = adv_norm.unsqueeze(0).to(self.device)
                    
                    # Evaluate
                    for name, model in models.items():
                        model.eval()
                        with torch.no_grad():
                            pred = model(adv_tensor)
                            if hasattr(pred, 'logits'):
                                pred = pred.logits
                            adv_pred = pred.argmax(1).item()
                            
                            results[name]['correct'] += 1
                            if adv_pred != label:
                                results[name]['fooled'] += 1
                    
                    sample_count += 1
                    
                except Exception as e:
                    print(f"Error attacking sample: {e}")
                    continue
        
        # Calculate ASR
        for name in results:
            correct = results[name]['correct']
            if correct > 0:
                results[name]['asr'] = 100.0 * results[name]['fooled'] / correct
            else:
                results[name]['asr'] = 0.0
        
        return results


def run_p2p_attacks(models, test_loader, weather_types=['fog', 'snow'],
                    num_samples=64, device=DEVICE):
    """
    Run P2P attacks with multiple weather types.
    
    Args:
        models: Dictionary of models
        test_loader: Test data loader
        weather_types: List of weather types
        num_samples: Samples per weather type
        device: Device to use
        
    Returns:
        dict: All results
    """
    attacker = P2PAttacker(device=device)
    all_results = {}
    
    for weather in weather_types:
        print(f"\n{'='*50}")
        print(f"Running P2P {weather} attack")
        print('='*50)
        
        results = attacker.evaluate(test_loader, models, weather, num_samples)
        all_results[weather] = results
        
        for name, res in results.items():
            print(f"  {name}: ASR = {res['asr']:.2f}%")
    
    return all_results
