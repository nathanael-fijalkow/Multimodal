"""
Vision-Language Model (VLM) Utilities
Functions for working with generative VLMs
"""

import torch
from typing import Dict, Any, List, Optional
from PIL import Image


def format_vlm_data(
    data: Dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    add_assistant_message: bool = True
) -> List[Dict[str, Any]]:
    """
    Format data into chat-style messages for VLM.
    
    Args:
        data: Dictionary containing product/image data
        system_prompt: System instruction for the VLM
        user_prompt: User prompt template with placeholders
        add_assistant_message: Whether to include assistant response
    
    Returns:
        List of message dictionaries in chat format
    """
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": user_prompt.format(**{k: v for k, v in data.items() if isinstance(v, str)}),
                },
                {
                    "type": "image",
                    "image": "<image>",
                },
            ],
        }
    ]
    
    if add_assistant_message and "description" in data:
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": data["description"]}],
        })
    
    return messages


def prepare_text_for_vlm(
    data: Dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    processor,
    use_for_training: bool
) -> str:
    """
    Prepare text prompt for VLM inference or training.
    
    Args:
        data: Data dictionary
        system_prompt: System prompt
        user_prompt: User prompt template
        processor: VLM processor with apply_chat_template
        use_for_training: If True, include assistant message
    
    Returns:
        Formatted text prompt
    """
    if use_for_training:
        formatted_data = format_vlm_data(data, system_prompt, user_prompt, add_assistant_message=True)
        text = processor.apply_chat_template(formatted_data, add_generation_prompt=False, tokenize=False)
    else:
        formatted_data = format_vlm_data(data, system_prompt, user_prompt, add_assistant_message=False)
        text = processor.apply_chat_template(formatted_data, add_generation_prompt=True, tokenize=False)
    
    return text


def generate_vlm_response(
    query_prompt: str,
    image: Image.Image,
    model,
    processor,
    max_new_tokens: int = 256,
    device: str = "cuda",
    **generation_kwargs
) -> str:
    """
    Generate response from VLM given a prompt and image.
    
    Args:
        query_prompt: Text prompt for the model
        image: Input image
        model: VLM model
        processor: VLM processor
        max_new_tokens: Maximum tokens to generate
        device: Device to use
        **generation_kwargs: Additional generation parameters
    
    Returns:
        Generated text response
    """
    # Preprocess inputs
    inputs = processor(
        text=[query_prompt],
        images=[image],
        return_tensors="pt",
        padding=True
    ).to(device)
    
    # Generation settings
    model_kwargs = dict(
        disable_compile=True,
        max_new_tokens=max_new_tokens,
        **generation_kwargs
    )
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(**inputs, **model_kwargs)
    
    # Trim input from output
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    # Decode
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )
    
    return output_text[0]


def create_vlm_collate_fn(processor):
    """
    Create a collate function for VLM training.
    
    Args:
        processor: VLM processor
    
    Returns:
        Collate function for DataLoader
    """
    def collate_fn(examples):
        texts = []
        images = []
        
        for example in examples:
            prompt, image = example
            texts.append(prompt.strip())
            images.append(image)
        
        # Tokenize texts and process images
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        
        # Create labels for training
        labels = batch["input_ids"].clone()
        
        # Get special token IDs
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
        pad_token_id = processor.tokenizer.pad_token_id
        
        # Mask padding and image tokens
        labels[labels == pad_token_id] = -100
        labels[labels == image_token_id] = -100
        labels[labels == 262144] = -100  # Additional special token
        
        batch["labels"] = labels
        
        return batch
    
    return collate_fn


def setup_lora_config(
    lora_rank: int = 8,
    lora_alpha: int = 8,
    lora_dropout: float = 0.1,
    target_modules: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Create LoRA configuration for efficient fine-tuning.
    
    Args:
        lora_rank: Rank of LoRA matrices
        lora_alpha: Scaling factor for LoRA
        lora_dropout: Dropout probability
        target_modules: List of module names to apply LoRA to
    
    Returns:
        LoRA configuration dictionary
    """
    if target_modules is None:
        target_modules = [
            'down_proj', 'o_proj', 'k_proj', 'q_proj',
            'gate_proj', 'up_proj', 'v_proj'
        ]
    
    from peft import LoraConfig
    
    return LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        use_dora=True,
        init_lora_weights="gaussian"
    )


def load_vlm_model(
    model_id: str,
    chat_template_model_id: Optional[str] = None,
    quantize: bool = False,
    device: str = "cuda"
):
    """
    Load a VLM model and processor.
    
    Args:
        model_id: HuggingFace model ID
        chat_template_model_id: Model ID for chat template (if different)
        quantize: Whether to use 4-bit quantization
        device: Device to load model on
    
    Returns:
        Tuple of (model, processor)
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    
    if chat_template_model_id is None:
        chat_template_model_id = model_id
    
    processor = AutoProcessor.from_pretrained(chat_template_model_id)
    
    kwargs = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
        "_attn_implementation": "eager",
    }
    
    if quantize:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        kwargs["quantization_config"] = bnb_config
    
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    
    return model, processor
