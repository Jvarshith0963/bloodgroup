import torch
import torch.nn as nn
from torchvision import models, transforms

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 8

# -------------------------------
# Image Preprocessing
# -------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image(image):
    """
    Convert PIL Image -> Tensor
    """
    image = transform(image)
    image = image.unsqueeze(0)
    return image.to(device)

# -------------------------------
# Load ConvNeXt-Tiny Model
# -------------------------------

def load_model(model_path):

    # Create model
    model = models.convnext_tiny(weights=None)

    # Replace final classifier
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, NUM_CLASSES)

    # Load trained weights
    state_dict = torch.load(
        model_path,
        map_location=device
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model