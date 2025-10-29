import torch
from PIL import Image
import requests
from io import BytesIO

print("="*70)
print("VLM Codebase - Quick Start Example")
print("="*70)
print()

# Check PyTorch and CUDA availability
print(f"PyTorch version: {torch.__version__}")
print()

# Example 1: Build a simple Vision Transformer
print("Example 1: Creating a Vision Transformer")
print("-"*70)

from vit_model import VisionTransformer

model = VisionTransformer(
    img_size=224,
    patch_size=16,
    in_channels=3,
    num_classes=10,
    embed_dim=256,
    num_heads=8,
    num_layers=6,
    mlp_dim=512
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Created ViT model with {total_params:,} parameters")

# Test forward pass
batch_size = 4
sample_input = torch.randn(batch_size, 3, 224, 224)
with torch.no_grad():
    output = model(sample_input)
print(f"Input shape: {sample_input.shape}")
print(f"Output shape: {output.shape}")
print("✓ Vision Transformer working correctly!")
print()

# Example 2: CLIP Zero-Shot Classification
print("Example 2: CLIP Zero-Shot Classification")
print("-"*70)

try:
    from transformers import CLIPProcessor, CLIPModel
    from clip_utils import embed_text_for_cosine_similarity, predict_labels
    
    # Load a small CLIP model
    model_id = "openai/clip-vit-base-patch32"
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Loading CLIP model: {model_id}")
    clip_model = CLIPModel.from_pretrained(model_id).to(device)
    clip_processor = CLIPProcessor.from_pretrained(model_id)
    print("✓ CLIP model loaded successfully!")
    
    # Download a sample image
    image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    response = requests.get(image_url)
    image = Image.open(BytesIO(response.content)).convert("RGB")
    print(f"✓ Downloaded sample image from COCO dataset")
    
    # Define possible classes
    classes = ["cat", "dog", "bird", "car", "tree"]
    class_prompts = [f"a photo of a {c}" for c in classes]
    
    # Embed text
    text_emb = embed_text_for_cosine_similarity(
        class_prompts, clip_model, clip_processor, device
    )
    
    # Process and embed image
    inputs = clip_processor(images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        image_emb = clip_model.get_image_features(**inputs)
        image_emb = torch.nn.functional.normalize(image_emb, dim=-1)
    
    # Predict
    predicted_idx = predict_labels(image_emb, text_emb)
    predicted_class = classes[predicted_idx.item()]
    
    print(f"\nPrediction: '{predicted_class}'")
    print("✓ Zero-shot classification working!")
    
except Exception as e:
    print(f"⚠ CLIP example skipped (requires internet connection): {e}")

print()

# Example 3: Calculate CLIP Loss
print("Example 3: CLIP Contrastive Loss")
print("-"*70)

from clip_utils import clip_loss

# Simulate batch of aligned image-text pairs
batch_size = 8
embedding_dim = 512

# Perfect alignment (identity matrix)
image_features = torch.randn(batch_size, embedding_dim)
text_features = image_features.clone() + torch.randn(batch_size, embedding_dim) * 0.1

loss = clip_loss(image_features, text_features, temperature=0.07)
print(f"CLIP loss for aligned pairs: {loss.item():.4f}")

# Random alignment (high loss)
random_text_features = torch.randn(batch_size, embedding_dim)
loss_random = clip_loss(image_features, random_text_features, temperature=0.07)
print(f"CLIP loss for random pairs: {loss_random.item():.4f}")

print("✓ CLIP loss calculation working!")
print()

# Summary
print("="*70)
print("Quick Start Complete!")
print("="*70)
print()
print("Next steps:")
print("  1. Run demo_1_vit_training.py - Train ViT on MNIST")
print("  2. Run demo_2_clip_zero_shot.py - Zero-shot classification")
print("  3. Run demo_3_semantic_search.py - Semantic image search")
print("  4. Run demo_4_vlm_generation.py - Product descriptions")
print()
