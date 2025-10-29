# Vision-Language Models (VLMs)

A codebase for learning and experimenting with Vision-Language Models

## Overview

This codebase provides clean, modular implementations of key Vision-Language Model concepts:

1. **Vision Transformer (ViT)** - Image understanding through transformers
2. **CLIP** - Contrastive learning for vision and language
3. **Generative VLMs** - Image-to-text generation and fine-tuning

## Quick Start

### Configuration

Create a `.env` file in the Multimodal directory:

```bash
HUGGINGFACE_API_KEY=your_hf_token_here
USE_SMALL_MODEL=true
```

### Quick Start

```bash
python quick_start.py
```

This will test all core components and ensure everything is working correctly.

### Running Demos

#### Demo 1: Train Vision Transformer on MNIST

```python
python 1_vit_training.py
```

This demo trains a ViT from scratch on MNIST, demonstrating:
- Image patchification and embedding
- Position encoding
- Transformer encoder architecture
- Classification head

**Expected output:** ~90% accuracy after 5 epochs

#### Demo 2: CLIP Zero-Shot Classification

```python
python 2_clip_zero_shot.py
```

Demonstrates:
- Zero-shot image classification without training
- Comparing different prompting strategies
- Text and image embedding alignment

#### Demo 3: Semantic Image Search

```python
python 3_semantic_search.py
```

Shows how to:
- Search images using natural language queries
- Retrieve most relevant images from a collection
- Use CLIP embeddings for similarity search

#### Demo 4: VLM Product Descriptions

```python
python 4_vlm_generation.py
```

Illustrates:
- Generative VLM usage
- Zero-shot product description generation
- Prompt engineering for better results

## Core Modules

### `vit_model.py` - Vision Transformer

**Key Components:**

```python
from vit_model import VisionTransformer

# Create a ViT model
model = VisionTransformer(
    img_size=224,
    patch_size=16,
    in_channels=3,
    num_classes=1000,
    embed_dim=768,
    num_heads=12,
    num_layers=12,
    mlp_dim=3072
)

# Forward pass
outputs = model(images)  # (batch_size, num_classes)
```

**Implemented Classes:**
- `ImagePatchificationAndEmbedding` - Convert images to patch tokens
- `ImageEmbedding` - Complete image embedding with positional encoding
- `MultiHeadSelfAttention` - Self-attention mechanism
- `TransformerEncoderBlock` - Single transformer layer
- `VisionTransformer` - Complete ViT model

### `clip_utils.py` - CLIP Applications

**Key Functions:**

```python
from clip_utils import (
    clip_loss,
    semantic_image_search,
    embed_text_for_cosine_similarity,
    predict_labels
)

# Zero-shot classification
text_emb = embed_text_for_cosine_similarity(class_prompts, model, processor)
predictions = predict_labels(image_emb, text_emb)

# Semantic search
top_images = semantic_image_search(
    text_query="a dog playing",
    image_collection=images,
    clip_processor=processor,
    clip_model=model
)

# Calculate CLIP loss
loss = clip_loss(image_features, text_features, temperature=0.07)
```

### `vlm_utils.py` - Generative VLMs

**Key Functions:**

```python
from vlm_utils import (
    load_vlm_model,
    generate_vlm_response,
    prepare_text_for_vlm,
    setup_lora_config
)

# Load VLM
model, processor = load_vlm_model(
    model_id="HuggingFaceTB/SmolVLM-256M-Base",
    quantize=True
)

# Generate response
response = generate_vlm_response(
    query_prompt=prompt,
    image=image,
    model=model,
    processor=processor,
    max_new_tokens=128
)

# Setup LoRA for efficient fine-tuning
lora_config = setup_lora_config(lora_rank=8)
```

## Experiments & Extensions

### Experiment 1: Improve ViT Performance

Try different:
- Patch sizes (8x8, 16x16, 32x32)
- Model depths (6, 12, 24 layers)
- Attention heads (4, 8, 12, 16)

```python
model = VisionTransformer(
    patch_size=8,      # Smaller patches = more detail
    num_layers=12,     # Deeper = more capacity
    num_heads=16       # More heads = richer representations
)
```

### Experiment 2: CLIP Prompt Engineering

Test prompts:
```python
prompts = [
    "{class}",                          # Simple
    "a photo of a {class}",            # Standard
    "a high quality photo of a {class}", # Descriptive
    "an image showing a {class}",      # Alternative
]
```

### Experiment 3: VLM Fine-tuning

Fine-tune on custom datasets:
1. Prepare data in chat format
2. Configure LoRA parameters
3. Train with SFTTrainer
4. Evaluate on test set

## Performance Benchmarks

### Vision Transformer (MNIST)
- Model: ViT-Small (6 layers, 192 dim)
- Dataset: 10K training samples
- Accuracy: ~90% after 5 epochs
- Training time: ~5 min on GPU

### CLIP Zero-Shot (Imagenette)
- TinyCLIP (25M params): ~65-70% accuracy
- OpenAI CLIP (150M params): ~80-85% accuracy
- No training required!

### VLM Generation
- SmolVLM (256M): Fast, reasonable quality
- Gemma-3-4B: Higher quality, slower
- Fine-tuning improves task-specific performance significantly

## Advanced Topics

### Custom ViT Architectures

Modify `vit_model.py` to experiment with:
- Hierarchical Vision Transformers
- Window-based attention
- Shifted windows (Swin Transformer style)

### CLIP Extensions

Implement in `clip_utils.py`:
- Multi-modal retrieval
- Image-to-image search via text
- Visual question answering

### VLM Fine-tuning Strategies

Explore in `vlm_utils.py`:
- QLoRA (4-bit quantization + LoRA)
- Full fine-tuning vs adapter methods
- Multi-task learning

## Troubleshooting

### Common Issues

**Issue: `ModuleNotFoundError: No module named 'torch'`**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Issue: CUDA out of memory**
- Reduce batch size in demos
- Use smaller models (`use_small_model=True`)
- Enable quantization for VLMs
- Clear cache: `torch.cuda.empty_cache()`

## Resources

### Papers
- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)

### Tutorials
- [Hugging Face CLIP Tutorial](https://huggingface.co/docs/transformers/model_doc/clip)
- [PyTorch Vision Transformer Tutorial](https://pytorch.org/vision/stable/models/vision_transformer.html)
- [PEFT Documentation](https://huggingface.co/docs/peft)

### Datasets
- ImageNet: 14M images, 1000 classes
- COCO: 330K images with captions
- CC3M/CC12M: Web-scraped image-text pairs
- Imagenette: Subset of ImageNet (10 classes)
