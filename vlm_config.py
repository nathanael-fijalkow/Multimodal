import os
import torch 
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv


@dataclass
class VLMSettings:
    """Configuration settings for VLM models and applications"""
    
    # Hugging Face settings
    hf_api_key: Optional[str] = None
    
    # Model selection
    clip_model: str = "openai/clip-vit-base-patch32"  # CLIP model for embeddings
    vlm_model: str = "HuggingFaceTB/SmolVLM-256M-Base"  # VLM for generation
    use_small_model: bool = True  # Use smaller models for faster experimentation
    
    # Device settings
    device: str = "mps" # or "cuda"  or "cpu"
    torch_dtype: str = "bfloat16"
    
    # Training settings
    learning_rate: float = 2e-4
    num_epochs: int = 2
    batch_size: int = 4
    max_new_tokens: int = 256
    
    # LoRA settings
    lora_rank: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.1
    
    # Paths
    output_dir: str = "outputs"
    data_dir: str = "./data"


def get_vlm_settings() -> VLMSettings:
    """Load VLM settings from environment variables"""
    load_dotenv()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    return VLMSettings(
        hf_api_key=os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN"),
        clip_model=os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32"),
        vlm_model=os.getenv("VLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Base"),
        use_small_model=os.getenv("USE_SMALL_MODEL", "true").lower() == "true",
        output_dir=os.getenv("OUTPUT_DIR", "outputs"),
        data_dir=os.getenv("DATA_DIR", "./data"),
        device=device,
    )
