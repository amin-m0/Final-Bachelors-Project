import os
import torch
from PIL import Image
import pandas as pd
from torchvision import transforms

# Use your model2.py definitions
from model2 import create_model, CLASS_NAMES, CONFIG, get_transforms

def get_strong_transforms():
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def load_feedback_data(feedback_dir=r"feedback_data"):
    corrected_labels_path = os.path.join(feedback_dir, "incorrect", "corrected_labels.csv")
    if not os.path.exists(corrected_labels_path):
        print(" No corrected labels found at:", corrected_labels_path)
        return None
    df = pd.read_csv(corrected_labels_path)
    df['Image Index'] = df['filename']
    df['Finding Labels'] = df['labels']
    return df

def freeze_features(model):
    # Uncomment/adapt depending on your architecture
    if hasattr(model, 'features'):
        for param in model.features.parameters():
            param.requires_grad = False
        print(" Feature extractor frozen. Only classifier head will be fine-tuned.")
    # If using torchvision models like resnet, you might do:
    # for param in model.conv1.parameters(): param.requires_grad = False
    # for param in model.layer1.parameters(): param.requires_grad = False
    # etc.

def fine_tune_model(model, feedback_df, transform, device, epochs=100, freeze_head=False):
    model.train()

    if freeze_head:
        freeze_features(model)  # Optional, freeze feature extractor

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    criterion = torch.nn.BCEWithLogitsLoss()
    image_dir = r"backend\feedback_data\incorrect"

    for epoch in range(epochs):
        total_loss = 0
        for idx, row in feedback_df.iterrows():
            labels = row['labels'].split('|')
            label_tensor = torch.zeros(len(CLASS_NAMES))
            for label in labels:
                if label in CLASS_NAMES:
                    label_tensor[CLASS_NAMES.index(label)] = 1

            image_path = os.path.join(image_dir, row['filename'])
            try:
                image = Image.open(image_path).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(device)
                label_tensor = label_tensor.unsqueeze(0).to(device)

                optimizer.zero_grad()
                output = model(image_tensor)
                loss = criterion(output, label_tensor)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            except Exception as e:
                print(f"❌ Error processing {row['filename']}: {e}")

        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {total_loss/len(feedback_df):.4f}")

    # Save fine-tuned model
    save_path = r"fine_tuned_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': CLASS_NAMES
    }, save_path)

    print(f"\n Fine-tuned model saved to: {save_path}")

def run_fine_tuning():
    feedback_df = load_feedback_data()
    if feedback_df is not None and not feedback_df.empty:
        print(f"📊 Found {len(feedback_df)} feedback samples. Starting fine-tuning...")

        # Load model from previous training
        model = create_model(num_classes=len(CLASS_NAMES))
        checkpoint = torch.load(CONFIG['model_save_path'], map_location=CONFIG['device'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(CONFIG['device'])

        # Use strong augmentation transforms for small feedback data
        strong_transform = get_strong_transforms()
        fine_tune_model(
            model,
            feedback_df,
            strong_transform,
            CONFIG['device'],
            epochs=200,            # You can adjust this number as needed
            freeze_head=False      # Set to True to freeze feature extractor
        )
    else:
        print(" No feedback data to fine-tune on.")

if __name__ == "__main__":
    run_fine_tuning()
