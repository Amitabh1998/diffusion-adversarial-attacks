"""
Diffusion-based adversarial attacks using Stable Diffusion.
Generates semantic weather perturbations (fog, rain, snow).
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm

from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler

from src.config import (
    DEVICE, MEAN, STD, RANDOM_SEED,
    DIFFUSION_MODEL_ID, DIFFUSION_INFERENCE_STEPS,
    DIFFUSION_STRENGTH_VALUES, DIFFUSION_GUIDANCE_SCALE
)


class DiffusionAttacker:
    """Diffusion-based adversarial attacks using weather perturbations."""
    
    # Weather prompts
    WEATHER_PROMPTS = {
        'fog': (
            "traffic sign in extremely thick dense fog, "
            "heavy gray haze covering everything, "
            "very low visibility, foggy atmosphere, "
            "misty air particles, atmospheric fog effect"
        ),
        'rain': (
            "traffic sign in heavy rain, "
            "raindrops and water streaks, "
            "wet surface reflections, rainy weather, "
            "storm conditions, water droplets"
        ),
        'snow': (
            "traffic sign in heavy snowfall, "
            "snow covered, white snowflakes falling, "
            "winter blizzard conditions, frost and ice, "
            "snowy weather, cold winter atmosphere"
        ),
        'haze': (
            "traffic sign in thick atmospheric haze, "
            "smoggy conditions, reduced visibility, "
            "dusty air particles, pollution haze"
        )
    }
    
    NEGATIVE_PROMPT = (
        "clear weather, sunny, bright, high contrast, "
        "sharp, clean, distorted, corrupted, artifacts"
    )
    
    def __init__(self, model_id=DIFFUSION_MODEL_ID, device=DEVICE):
        """
        Initialize diffusion attacker.
        
        Args:
            model_id: HuggingFace model ID for Stable Diffusion
            device: Device to run on
        """
        self.device = device
        self.model_id = model_id
        
        # Load pipeline
        print(f"Loading Stable Diffusion pipeline: {model_id}")
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None
        ).to(device)
        
        # Use DDIM scheduler for faster inference
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        
        # Enable memory optimizations
        if hasattr(self.pipe, 'enable_attention_slicing'):
            self.pipe.enable_attention_slicing()
        
        print("✅ Pipeline loaded")
        
        # Image normalization
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(STD).view(1, 3, 1, 1).to(device)
    
    def denormalize(self, tensor):
        """Convert normalized tensor to [0, 1] range."""
        return (tensor * self.std + self.mean).clamp(0, 1)
    
    def normalize(self, tensor):
        """Normalize tensor using ImageNet stats."""
        return (tensor - self.mean) / self.std
    
    def tensor_to_pil(self, tensor):
        """Convert tensor to PIL Image."""
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        tensor = self.denormalize(tensor.unsqueeze(0)).squeeze(0)
        array = (tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        return Image.fromarray(array)
    
    def pil_to_tensor(self, pil_image):
        """Convert PIL Image to normalized tensor."""
        array = np.array(pil_image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return self.normalize(tensor)
    
    def get_generator(self, seed=RANDOM_SEED):
        """Get seeded generator for reproducibility."""
        return torch.Generator(device=self.device).manual_seed(seed)
    
    def apply_weather(self, image, weather_type='fog', strength=0.65, 
                      guidance_scale=DIFFUSION_GUIDANCE_SCALE, 
                      num_inference_steps=DIFFUSION_INFERENCE_STEPS):
        """
        Apply weather effect to image using diffusion.
        
        Args:
            image: Input image (tensor or PIL)
            weather_type: Type of weather ('fog', 'rain', 'snow', 'haze')
            strength: How much to transform (0-1)
            guidance_scale: Classifier-free guidance scale
            num_inference_steps: Number of denoising steps
            
        Returns:
            tuple: (adversarial_pil, adversarial_tensor)
        """
        # Convert to PIL if tensor
        if isinstance(image, torch.Tensor):
            pil_image = self.tensor_to_pil(image)
        else:
            pil_image = image
        
        # Resize for SD
        original_size = pil_image.size
        pil_image = pil_image.resize((512, 512), Image.LANCZOS)
        
        # Get prompt
        prompt = self.WEATHER_PROMPTS.get(weather_type, self.WEATHER_PROMPTS['fog'])
        
        # Generate
        result = self.pipe(
            prompt=prompt,
            negative_prompt=self.NEGATIVE_PROMPT,
            image=pil_image,
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=self.get_generator()
        ).images[0]
        
        # Resize back
        result = result.resize(original_size, Image.LANCZOS)
        
        # Convert to tensor
        result_tensor = self.pil_to_tensor(result).squeeze(0)
        
        return result, result_tensor
    
    def evaluate_attack(self, test_loader, models, weather_type='fog', 
                        strength=0.65, num_samples=64):
        """
        Evaluate diffusion attack on multiple models.
        
        Args:
            test_loader: Test data loader
            models: Dictionary of models to evaluate
            weather_type: Weather type for attack
            strength: Diffusion strength
            num_samples: Number of samples to evaluate
            
        Returns:
            dict: Results per model
        """
        results = {name: {'clean_correct': 0, 'adv_correct': 0, 'total': 0} 
                   for name in models.keys()}
        
        sample_count = 0
        
        for images, labels in tqdm(test_loader, desc=f"Diffusion {weather_type}"):
            if sample_count >= num_samples:
                break
                
            images, labels = images.to(self.device), labels.to(self.device)
            
            for i in range(images.size(0)):
                if sample_count >= num_samples:
                    break
                    
                image = images[i]
                label = labels[i].item()
                
                # Generate adversarial
                _, adv_tensor = self.apply_weather(image, weather_type, strength)
                adv_tensor = adv_tensor.unsqueeze(0).to(self.device)
                
                # Evaluate on all models
                for name, model in models.items():
                    model.eval()
                    with torch.no_grad():
                        # Clean
                        clean_out = model(image.unsqueeze(0))
                        if hasattr(clean_out, 'logits'):
                            clean_out = clean_out.logits
                        clean_pred = clean_out.argmax(1).item()
                        
                        # Adversarial
                        adv_out = model(adv_tensor)
                        if hasattr(adv_out, 'logits'):
                            adv_out = adv_out.logits
                        adv_pred = adv_out.argmax(1).item()
                        
                        if clean_pred == label:
                            results[name]['clean_correct'] += 1
                            results[name]['total'] += 1
                            if adv_pred != label:
                                results[name]['adv_correct'] += 1
                
                sample_count += 1
        
        # Calculate ASR
        for name in results:
            total = results[name]['total']
            if total > 0:
                results[name]['asr'] = 100.0 * results[name]['adv_correct'] / total
            else:
                results[name]['asr'] = 0.0
        
        return results


def run_diffusion_attacks(models, test_loader, weather_types=['fog', 'rain', 'snow'],
                          strength_values=DIFFUSION_STRENGTH_VALUES, device=DEVICE):
    """
    Run diffusion attacks with multiple weather types and strengths.
    
    Args:
        models: Dictionary of models to attack
        test_loader: Test data loader
        weather_types: List of weather types
        strength_values: List of strength values
        device: Device to use
        
    Returns:
        dict: All results
    """
    attacker = DiffusionAttacker(device=device)
    all_results = {}
    
    for weather in weather_types:
        for strength in strength_values:
            key = f"{weather}_s{strength}"
            print(f"\n{'='*50}")
            print(f"Running {weather} attack with strength={strength}")
            print('='*50)
            
            results = attacker.evaluate_attack(
                test_loader, models, weather, strength
            )
            
            all_results[key] = results
            
            for name, res in results.items():
                print(f"  {name}: ASR = {res['asr']:.2f}%")
    
    return all_results
