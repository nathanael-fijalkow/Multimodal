"""
CLIP Model Utilities
Embeddings, loss functions, and applications
"""

import torch
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np
from PIL import Image


def clip_loss(image_features: torch.Tensor, text_features: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    Computes the CLIP contrastive loss given image and text features.
    
    Args:
        image_features: Image embeddings of shape (batch_size, embedding_dim)
        text_features: Text embeddings of shape (batch_size, embedding_dim)
        temperature: Temperature scaling factor
    
    Returns:
        The CLIP loss value
    """
    # Normalize embeddings to unit sphere (L2 normalization)
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    
    # Compute logits: cosine similarities (dot product)
    logits_per_image = torch.matmul(image_features, text_features.t()) / temperature
    logits_per_text = logits_per_image.t()
    
    # Create ground truth labels (positive pairs along the diagonal)
    batch_size = image_features.shape[0]
    labels = torch.arange(batch_size, device=image_features.device)
    
    # Compute cross-entropy loss (symmetrically for both image and text)
    loss_image = F.cross_entropy(logits_per_image, labels)
    loss_text = F.cross_entropy(logits_per_text, labels)
    
    # Average the two losses
    total_loss = (loss_image + loss_text) / 2.0
    
    return total_loss


def embed_images_for_cosine_similarity(images: torch.Tensor, model) -> torch.Tensor:
    """
    Embed images and normalize for cosine similarity.
    
    Args:
        images: Input images tensor
        model: CLIP model with get_image_features method
    
    Returns:
        Normalized image embeddings
    """
    with torch.no_grad():
        image_emb = model.get_image_features(pixel_values=images)
        image_emb = F.normalize(image_emb, dim=-1)
    return image_emb


def embed_text_for_cosine_similarity(texts: List[str], model, processor, device="cuda") -> torch.Tensor:
    """
    Embed text prompts and normalize for cosine similarity.
    
    Args:
        texts: List of text prompts
        model: CLIP model with get_text_features method
        processor: CLIP processor for tokenization
        device: Device to use for computation
    
    Returns:
        Normalized text embeddings
    """
    with torch.no_grad():
        text_inputs = processor(text=texts, padding=True, return_tensors="pt").to(device)
        text_emb = model.get_text_features(**text_inputs)
        text_emb = F.normalize(text_emb, dim=-1)
    return text_emb


def predict_labels(image_emb: torch.Tensor, class_emb: torch.Tensor) -> torch.Tensor:
    """
    Predict class labels based on similarity between image and class embeddings.
    
    Args:
        image_emb: Image embeddings of shape (num_images, embedding_dim)
        class_emb: Class embeddings of shape (num_classes, embedding_dim)
    
    Returns:
        Predicted class indices
    """
    similarity_matrix = image_emb @ class_emb.T
    _, predicted = torch.max(similarity_matrix, dim=1)
    return predicted


def semantic_image_search(
    text_query: str,
    image_collection: List[Image.Image],
    clip_processor,
    clip_model,
    top_k: int = 3,
    device="cuda"
) -> List[np.ndarray]:
    """
    Perform semantic image search using CLIP.
    
    Args:
        text_query: Text query to search for
        image_collection: List of PIL images
        clip_processor: CLIP processor
        clip_model: CLIP model
        top_k: Number of top results to return
        device: Device to use
    
    Returns:
        List of top-k most similar images as numpy arrays
    """
    with torch.no_grad():
        inputs = clip_processor(
            text=[text_query],
            images=image_collection,
            return_tensors="pt",
            padding=True
        ).to(device)
        outputs = clip_model(**inputs)
    
    text_emb = outputs.text_embeds
    image_emb = outputs.image_embeds
    
    # Calculate similarities
    similarities = F.cosine_similarity(text_emb, image_emb)
    top_k_indices = torch.topk(similarities, k=top_k, dim=0).indices.squeeze()
    
    # Convert to list if single value
    if top_k_indices.dim() == 0:
        top_k_indices = [top_k_indices.item()]
    else:
        top_k_indices = top_k_indices.tolist()
    
    top_k_images = [np.asarray(image_collection[int(idx)]) for idx in top_k_indices]
    
    return top_k_images


def rank_image_captions(
    image: Image.Image,
    candidate_captions: List[str],
    clip_processor,
    clip_model,
    device="cuda"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rank candidate captions for an image using CLIP.
    
    Args:
        image: Input image
        candidate_captions: List of possible captions
        clip_processor: CLIP processor
        clip_model: CLIP model
        device: Device to use
    
    Returns:
        Tuple of (ranked_captions, ranked_scores)
    """
    with torch.no_grad():
        inputs = clip_processor(
            text=candidate_captions,
            images=[image],
            return_tensors="pt",
            padding=True
        ).to(device)
        outputs = clip_model(**inputs)
    
    text_emb = outputs.text_embeds
    image_emb = outputs.image_embeds
    
    similarities = F.cosine_similarity(image_emb, text_emb)
    ranked_indices = torch.argsort(similarities, descending=True).cpu().numpy()
    
    ranked_captions = np.array(candidate_captions)[ranked_indices]
    ranked_scores = similarities[ranked_indices].cpu().numpy()
    
    return ranked_captions, ranked_scores


def calculate_anomaly_scores(
    data_loader,
    model,
    text_embeddings: torch.Tensor,
    device="cuda"
) -> np.ndarray:
    """
    Calculate anomaly scores for a dataset.
    
    Anomaly score = 1 - max_cosine_similarity(image_embedding, inlier_text_embeddings)
    
    Args:
        data_loader: DataLoader for the dataset
        model: CLIP model
        text_embeddings: Embeddings of inlier class descriptions
        device: Device to use
    
    Returns:
        Array of anomaly scores
    """
    all_anomaly_scores = []
    
    for images, _ in data_loader:
        image_emb = embed_images_for_cosine_similarity(images.to(device), model)
        
        # Calculate cosine similarity between each image and all text embeddings
        similarities = torch.matmul(image_emb, text_embeddings.T)
        
        # Find the maximum similarity for each image
        max_similarities, _ = torch.max(similarities, dim=1)
        
        # Anomaly score is 1 - max_similarity (higher = more anomalous)
        anomaly_scores = 1.0 - max_similarities
        all_anomaly_scores.append(anomaly_scores)
    
    all_anomaly_scores = torch.cat(all_anomaly_scores, dim=0)
    return all_anomaly_scores.cpu().numpy()
