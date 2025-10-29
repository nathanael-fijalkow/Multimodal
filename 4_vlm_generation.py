"""
Part 4: VLM Description Generation
Demonstrates using a Vision-Language Model for generating descriptions
"""

import torch
from datasets import load_dataset
from vlm_utils import (
    load_vlm_model,
    prepare_text_for_vlm,
    generate_vlm_response
)


def product_description_demo(
    use_small_model: bool = True,
    num_examples: int = 3
):
    """
    Demonstrate zero-shot product description generation with VLM.
    
    Args:
        use_small_model: Whether to use SmolVLM (faster) or larger model
        num_examples: Number of examples to generate descriptions for
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Select model
    if use_small_model:
        model_id = "HuggingFaceTB/SmolVLM-256M-Base"
        chat_template_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    else:
        model_id = "google/gemma-3-4b-pt"
        chat_template_id = "google/gemma-3-4b-it"
    
    # Load model
    print(f"Loading VLM: {model_id}...")
    model, processor = load_vlm_model(
        model_id=model_id,
        chat_template_model_id=chat_template_id,
        quantize=False,
        device=device
    )
    print("Model loaded successfully!\n")
    
    # Load dataset
    print("Loading Amazon product descriptions dataset...")
    dataset = load_dataset("philschmid/amazon-product-descriptions-vlm", split="train")
    print(f"Dataset loaded: {len(dataset)} samples\n")
    
    # Define prompts
    system_prompt = "You are an expert product description writer for Amazon."
    
    user_prompt = """Create a short product description based on the provided product and category and image.
Only return description. The description should be SEO optimized.

<PRODUCT>
{Product Name}
</PRODUCT>

<CATEGORY>
{Category}
</CATEGORY>
"""
    
    # Generate descriptions for examples
    print("="*70)
    print("Generating Product Descriptions (Zero-Shot)")
    print("="*70)
    
    for idx in range(min(num_examples, len(dataset))):
        data = dataset[idx]
        
        print(f"\nExample {idx + 1}:")
        print("-" * 70)
        print(f"Product Name: {data['Product Name']}")
        print(f"Category: {data['Category']}")
        print(f"\nGround Truth Description:")
        print(f"  {data['description']}")
        
        # Prepare prompt
        query_prompt = prepare_text_for_vlm(
            data=data,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            processor=processor,
            use_for_training=False
        )
        
        # Generate description
        image = data['image'].convert('RGB')
        generated_description = generate_vlm_response(
            query_prompt=query_prompt,
            image=image,
            model=model,
            processor=processor,
            max_new_tokens=64,
            device=device
        )
        
        print(f"\nGenerated Description (Zero-Shot):")
        print(f"  {generated_description}")
        print("-" * 70)
    
    print("\n" + "="*70)
    print("Demo completed!")
    print("="*70)


def custom_prompt_comparison():
    """Compare different prompting strategies for product descriptions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load small model
    model_id = "HuggingFaceTB/SmolVLM-256M-Base"
    chat_template_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    
    print("Loading VLM...")
    model, processor = load_vlm_model(
        model_id=model_id,
        chat_template_model_id=chat_template_id,
        quantize=False,
        device=device
    )
    
    # Load dataset
    dataset = load_dataset("philschmid/amazon-product-descriptions-vlm", split="train")
    data = dataset[0]
    
    # Different prompting strategies
    prompts = {
        "Minimal": "Describe this product.",
        "Detailed": "Create a detailed product description for Amazon. Product: {Product Name}, Category: {Category}",
        "SEO-focused": "Write an SEO-optimized product description for: {Product Name} in category: {Category}",
    }
    
    system_prompt = "You are a product description writer."
    
    print("\n" + "="*70)
    print("Comparing Prompting Strategies")
    print("="*70)
    print(f"Product: {data['Product Name']}")
    print(f"Category: {data['Category']}\n")
    
    for strategy_name, user_prompt in prompts.items():
        print(f"\nStrategy: {strategy_name}")
        print("-" * 70)
        
        # Format prompt
        formatted_prompt = user_prompt.format(**{
            k: v for k, v in data.items() if isinstance(v, str)
        })
        
        # Create full data dict
        prompt_data = {**data, 'formatted_prompt': formatted_prompt}
        
        query_prompt = prepare_text_for_vlm(
            data=prompt_data,
            system_prompt=system_prompt,
            user_prompt=formatted_prompt,
            processor=processor,
            use_for_training=False
        )
        
        # Generate
        image = data['image'].convert('RGB')
        generated = generate_vlm_response(
            query_prompt=query_prompt,
            image=image,
            model=model,
            processor=processor,
            max_new_tokens=48,
            device=device
        )
        
        print(f"Generated: {generated}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    print("VLM Product Description Generation\n")
    
    # Run basic demo
    product_description_demo(use_small_model=True, num_examples=2)
    
    # Note: Uncomment to compare prompting strategies
    # print("\n")
    # custom_prompt_comparison()
