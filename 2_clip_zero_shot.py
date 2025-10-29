"""
Part 2: CLIP Zero-Shot Classification
"""

import torch
from transformers import CLIPProcessor, CLIPModel
from torchvision import datasets, transforms
from clip_utils import (
    embed_text_for_cosine_similarity,
    embed_images_for_cosine_similarity,
    predict_labels
)


def zero_shot_classification_demo(
    use_small_model: bool = True,
    num_test_samples: int = 500
):
    """
    Demonstrate zero-shot classification with CLIP on Imagenette dataset.
    
    Args:
        use_small_model: Whether to use TinyCLIP (faster) or full CLIP
        num_test_samples: Number of test samples to evaluate
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load CLIP model
    print("Loading CLIP model...")
    if use_small_model:
        model_id = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
    else:
        model_id = "openai/clip-vit-base-patch16"
    
    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    
    print(f"Loaded model: {model_id}")
    pytorch_total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {pytorch_total_params:,}\n")
    
    # Load Imagenette dataset
    print("Loading Imagenette dataset...")
    loading_transform = transforms.Compose([
        processor.image_processor,
        lambda x: x['pixel_values'][0]
    ])
    
    test_dataset = datasets.Imagenette(
        root='./data',
        split='val',
        size='160px',
        download=True,
        transform=loading_transform,
    )
    
    imagenette_classes = [c[0] for c in test_dataset.classes]
    print(f"Classes: {imagenette_classes}\n")
    
    # Create class prompts
    class_prompts = [f"a photo of a {c.lower()}" for c in imagenette_classes]
    print(f"Class prompts: {class_prompts}\n")
    
    # Embed class prompts
    print("Encoding class prompts...")
    class_emb = embed_text_for_cosine_similarity(
        class_prompts, model, processor, device
    )
    
    # Evaluate on test samples
    print(f"Evaluating on {num_test_samples} test samples...")
    dataset_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )
    
    correct = 0
    total = 0
    
    for idx, (images, labels) in enumerate(dataset_loader):
        if total >= num_test_samples:
            break
        
        labels = labels.to(device)
        
        # Embed images
        image_emb = embed_images_for_cosine_similarity(images.to(device), model)
        
        # Predict labels
        predicted = predict_labels(image_emb, class_emb)
        
        # Calculate accuracy
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    accuracy = 100 * correct / total
    
    print("\n" + "="*50)
    print(f"Zero-Shot Classification Results")
    print("="*50)
    print(f"Model: {model_id}")
    print(f"Samples evaluated: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print("="*50)
    
    return accuracy


def compare_prompting_strategies():
    """Compare different prompting strategies for zero-shot classification."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    # Load model
    model_id = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    
    # Load small dataset
    loading_transform = transforms.Compose([
        processor.image_processor,
        lambda x: x['pixel_values'][0]
    ])
    
    test_dataset = datasets.Imagenette(
        root='./data',
        split='val',
        size='160px',
        download=True,
        transform=loading_transform,
    )
    
    imagenette_classes = [c[0] for c in test_dataset.classes]
    
    # Different prompting strategies
    strategies = {
        "Simple": [c.lower() for c in imagenette_classes],
        "A photo of": [f"a photo of a {c.lower()}" for c in imagenette_classes],
        "Descriptive": [f"an image showing a {c.lower()}" for c in imagenette_classes],
    }
    
    print("\nComparing Prompting Strategies:")
    print("="*50)
    
    results = {}
    for strategy_name, prompts in strategies.items():
        class_emb = embed_text_for_cosine_similarity(prompts, model, processor, device)
        
        correct = 0
        total = 0
        
        dataset_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32)
        
        for images, labels in dataset_loader:
            if total >= 200:  # Quick evaluation
                break
            
            labels = labels.to(device)
            image_emb = embed_images_for_cosine_similarity(images.to(device), model)
            predicted = predict_labels(image_emb, class_emb)
            
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        accuracy = 100 * correct / total
        results[strategy_name] = accuracy
        print(f"{strategy_name:15s}: {accuracy:.2f}%")
    
    print("="*50)
    return results


if __name__ == "__main__":
    print("CLIP Zero-Shot Classification\n")
    
    # Run basic demo
    accuracy = zero_shot_classification_demo(use_small_model=True, num_test_samples=500)
    
    # Compare prompting strategies
    print("\n")
    compare_prompting_strategies()
