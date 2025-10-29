"""
Part 3: Semantic Image Search with CLIP
Demonstrates using CLIP for semantic image search
"""

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import requests
from io import BytesIO
from clip_utils import semantic_image_search


def download_images_from_pixabay(
    api_key: str,
    search_keyword: str,
    num_images: int = 20
):
    """
    Download images from Pixabay.
    
    Args:
        api_key: Pixabay API key
        search_keyword: Keyword to search for
        num_images: Number of images to retrieve
    
    Returns:
        List of PIL images
    """
    api_url = (
        f"https://pixabay.com/api/"
        f"?key={api_key}"
        f"&q={search_keyword.lower()}"
        f"&image_type=photo"
        f"&safesearch=true"
        f"&per_page={num_images}"
    )
    
    response = requests.get(api_url)
    output = response.json()
    
    image_collection = []
    for item in output["hits"]:
        imageurl = item["webformatURL"]
        response = requests.get(imageurl)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        image_collection.append(image)
    
    return image_collection


def semantic_search_demo(
    search_keyword: str = "Birds",
    query: str = "bird in the water",
    top_k: int = 3,
    use_pixabay: bool = False,
    pixabay_api_key: str = "22176616-358d1b190a298ff59f96b35a1"
):
    """
    Demonstrate semantic image search with CLIP.
    
    Args:
        search_keyword: Keyword for collecting images
        query: Text query for semantic search
        top_k: Number of top results to return
        use_pixabay: Whether to download images from Pixabay
        pixabay_api_key: Pixabay API key
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load CLIP model
    print("Loading CLIP model...")
    model_id = "openai/clip-vit-base-patch32"
    clip_model = CLIPModel.from_pretrained(model_id).to(device)
    clip_processor = CLIPProcessor.from_pretrained(model_id)
    print(f"Loaded: {model_id}\n")
    
    # Get image collection
    if use_pixabay:
        print(f"Downloading images from Pixabay (keyword: {search_keyword})...")
        image_collection = download_images_from_pixabay(
            pixabay_api_key,
            search_keyword,
            num_images=20
        )
        print(f"Retrieved {len(image_collection)} images\n")
    else:
        # Use some sample URLs from COCO dataset
        print("Loading sample images from COCO dataset...")
        sample_urls = [
            "http://images.cocodataset.org/val2017/000000039769.jpg",  # cats
            "http://images.cocodataset.org/val2017/000000397133.jpg",  # dog
            "http://images.cocodataset.org/val2017/000000252219.jpg",  # kitchen
            "http://images.cocodataset.org/val2017/000000087038.jpg",  # food
            "http://images.cocodataset.org/val2017/000000174482.jpg",  # bus
        ]
        
        image_collection = []
        for url in sample_urls:
            try:
                response = requests.get(url, stream=True)
                image = Image.open(response.raw).convert("RGB")
                image_collection.append(image)
            except:
                print(f"Failed to load image from {url}")
        
        print(f"Loaded {len(image_collection)} sample images\n")
    
    # Perform semantic search
    print(f"Searching for: '{query}'")
    print(f"Top-{top_k} results:")
    print("-" * 50)
    
    top_k_images = semantic_image_search(
        text_query=query,
        image_collection=image_collection,
        clip_processor=clip_processor,
        clip_model=clip_model,
        top_k=min(top_k, len(image_collection)),
        device=device
    )
    
    print(f"Found {len(top_k_images)} matching images")
    
    # Save results
    for i, img_array in enumerate(top_k_images):
        img = Image.fromarray(img_array.astype('uint8'))
        filename = f"search_result_{i+1}.jpg"
        img.save(filename)
        print(f"  Saved: {filename}")
    
    print("\n" + "="*50)
    print("Semantic Image Search completed!")
    print("="*50)
    
    return top_k_images


def multi_query_demo():
    """Demonstrate multiple search queries on the same image collection."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load CLIP
    model_id = "openai/clip-vit-base-patch32"
    clip_model = CLIPModel.from_pretrained(model_id).to(device)
    clip_processor = CLIPProcessor.from_pretrained(model_id)
    
    # Sample images
    print("Loading sample images...")
    sample_urls = [
        "http://images.cocodataset.org/val2017/000000039769.jpg",
        "http://images.cocodataset.org/val2017/000000397133.jpg",
        "http://images.cocodataset.org/val2017/000000252219.jpg",
        "http://images.cocodataset.org/val2017/000000087038.jpg",
        "http://images.cocodataset.org/val2017/000000174482.jpg",
    ]
    
    image_collection = []
    for url in sample_urls:
        try:
            response = requests.get(url, stream=True)
            image = Image.open(response.raw).convert("RGB")
            image_collection.append(image)
        except:
            pass
    
    # Multiple queries
    queries = [
        "a cat",
        "a dog",
        "food on a plate",
        "a vehicle",
        "indoor scene"
    ]
    
    print("\nTesting multiple queries:")
    print("="*50)
    
    for query in queries:
        top_images = semantic_image_search(
            text_query=query,
            image_collection=image_collection,
            clip_processor=clip_processor,
            clip_model=clip_model,
            top_k=1,
            device=device
        )
        print(f"Query: '{query}' -> Found {len(top_images)} match(es)")
    
    print("="*50)


if __name__ == "__main__":
    print("Demo 3: Semantic Image Search with CLIP\n")
    
    # Run basic demo with sample images
    semantic_search_demo(
        query="a cat or dog",
        top_k=3,
        use_pixabay=False
    )
    
    print("\n")
    
    # Run multi-query demo
    multi_query_demo()
