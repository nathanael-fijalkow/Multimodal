from PIL import Image

import matplotlib.pyplot as plt
import requests

def visualize_patches(image, patch_size):
    """
    Visualizes how an image would be divided into patches.
    This is a conceptual visualization and doesn't involve the actual
    embedding process, just the division.
    """
    img_width, img_height = image.size
    num_patches_w = img_width // patch_size
    num_patches_h = img_height // patch_size

    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(image)
    ax.set_title(f"Original Image with {patch_size}x{patch_size} Patches")

    for i in range(num_patches_w):
        for j in range(num_patches_h):
            # Draw rectangles to represent patches
            rect = plt.Rectangle((i * patch_size, j * patch_size),
                                 patch_size, patch_size,
                                 linewidth=1, edgecolor='r', facecolor='none')
            ax.add_patch(rect)
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")
    image = image.resize(size=(256, 256))

    conceptual_patch_size = 16
    visualize_patches(image, conceptual_patch_size)
    print(f"The image is conceptually divided into {conceptual_patch_size}x{conceptual_patch_size} patches.")
    print("-" * 50)