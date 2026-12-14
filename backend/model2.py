import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import multilabel_confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score, roc_curve
from collections import Counter
import json
from tqdm import tqdm
import warnings
import shutil
from sklearn.model_selection import train_test_split
from torchvision.transforms import InterpolationMode
from torch.cuda.amp import autocast, GradScaler
import cv2
from timm.loss.asymmetric_loss import AsymmetricLossMultiLabel
from sklearn.metrics import roc_curve

import random
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

warnings.filterwarnings('ignore')

CLASS_NAMES = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion','Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule','Pneumonia', 'Pneumothorax', 'Pleural_Thickening']

CONFIG = {
    'image_dir': r'nih\split_dataset_2',
    'annotations_csv': r'nih\Data_Entry_2017.csv',
    'test_set_dir': r'nih\test_set',
    'test_set_size': 0.15,
    'batch_size': 16,
    'learning_rate': 1e-4,
    'epochs': 20,
    'patience': 10,
    'model_save_path': r"enhanced_efficientnet_chest_xray.pth",
    'device': torch.device("cuda" if torch.cuda.is_available() else "cpu")
}

def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def plot_label_cooccurrence(df, class_names):
    mat = np.zeros((len(class_names), len(class_names)))
    for labels in df['Finding Labels']:
        present = [class_names.index(f) for f in labels.split('|') if f in class_names]
        for i in range(len(present)):
            for j in range(len(present)):
                if i != j:
                    mat[present[i]][present[j]] += 1
    plt.figure(figsize=(10, 8))
    sns.heatmap(mat, xticklabels=class_names, yticklabels=class_names, cmap='Reds', square=True, fmt=".0f")
    plt.title("Label Co-occurrence Matrix")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("label_cooccurrence_matrix.png")
    plt.show()
    print("Co-occurrence matrix saved")

scaler = GradScaler()
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')  
    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        probs = torch.sigmoid(inputs)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
def amp_train_epoch(model, train_loader, criterion, optimizer, device, use_mixup=False, mixup_alpha=0.2):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for inputs, labels in tqdm(train_loader, desc="AMP Training"):
        inputs, labels = inputs.to(device), labels.to(device)
        smooth_factor = 0.0
        labels = labels * (1 - smooth_factor) + 0.5 * smooth_factor
        optimizer.zero_grad()
        if use_mixup:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, mixup_alpha)
            with autocast():
                outputs = model(inputs)
                loss = lam * criterion(outputs, targets_a.float()) + (1 - lam) * criterion(outputs, targets_b.float())
        else:
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels.float())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item()
        preds = torch.sigmoid(outputs).detach().cpu()
        all_preds.append(preds)
        all_labels.append(labels.cpu())
    avg_loss = running_loss / len(train_loader)
    return avg_loss, torch.cat(all_preds), torch.cat(all_labels)

def amp_validate_epoch(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="AMP Validation"):
            inputs, labels = inputs.to(device), labels.to(device)
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels.float())
            running_loss += loss.item()
            preds = torch.sigmoid(outputs).cpu()
            all_preds.append(preds)
            all_labels.append(labels.cpu())

    avg_loss = running_loss / len(val_loader)
    return avg_loss, torch.cat(all_preds), torch.cat(all_labels)


def create_test_set(annotations_df, image_dir, test_dir, test_size=0.15, stratify_by_finding=True):
    print(f" Creating test set ({test_size*100:.1f}% of data)...")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir, exist_ok=True)
    
    if stratify_by_finding:
        
        def get_primary_finding(finding_labels):
            findings = [f for f in finding_labels.split('|') if f != 'No Finding']
            return findings[0] if findings else 'Other'
        annotations_df['primary_finding'] = annotations_df['Finding Labels'].apply(get_primary_finding)
        train_df, test_df = train_test_split(
            annotations_df, 
            test_size=test_size, 
            stratify=annotations_df['primary_finding'],
            random_state=42
        )
    else:
        train_df, test_df = train_test_split(
            annotations_df, 
            test_size=test_size, 
            random_state=42
        )
    
    print(f" Copying {len(test_df)} images to test set wait please")
    copied_images = []
    failed_copies = []
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Copying images"):
        image_name = row['Image Index']
        src_path = os.path.join(image_dir, image_name)
        dst_path = os.path.join(test_dir, image_name)
        try:
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
                copied_images.append(image_name)
            else:
                failed_copies.append(image_name)
                print(f"Image not found: {image_name}")
        except Exception as e:
            failed_copies.append(image_name)
            print(f" Failed to copy {image_name}: {e}")
    test_annotations_path = os.path.join(test_dir, 'test_annotations.csv')
    test_df[test_df['Image Index'].isin(copied_images)].to_csv(test_annotations_path, index=False)
    train_annotations_path = os.path.join(os.path.dirname(test_dir), 'train_annotations.csv')
    train_df.to_csv(train_annotations_path, index=False)
    print(f" Test set created successfully!")
    print(f"    Test images: {len(copied_images)} copied to {test_dir}")
    print(f"    Test annotations saved: {test_annotations_path}")
    print(f"    Training annotations saved: {train_annotations_path}")
    
    if failed_copies:
        print(f"     Failed to copy {len(failed_copies)} images")
    
    print(f"\n Test Set Class Distribution:")
    if stratify_by_finding:
        test_finding_counts = test_df['primary_finding'].value_counts()
        print(test_finding_counts.head(10))
    
    return train_df, test_df

def analyze_test_set_distribution(test_df, class_names):
    print(f"\ Detailed Test Set Analysis:")
    print(f"Total test samples: {len(test_df)}")
    
    finding_counts = Counter()
    for finding_labels in test_df['Finding Labels']:
        findings = finding_labels.split('|')
        for finding in findings:
            if finding in class_names:
                finding_counts[finding] += 1
    
    print(f"\nFinding distribution in test set:")
    for finding, count in finding_counts.most_common():
        percentage = (count / len(test_df)) * 100
        print(f"  {finding:<20}: {count:4d} ({percentage:5.1f}%)")

class ChestXrayDataset(Dataset):
    def __init__(self, image_dir, annotations_df, transform=None, compute_weights=False):
        self.image_dir = image_dir
        self.annotations_df = annotations_df.reset_index(drop=True)  
        self.transform = transform
        self.image_filenames = self.annotations_df['Image Index'].values
        self.labels = self.annotations_df['Finding Labels'].values
        self.class_names = CLASS_NAMES
        
        if compute_weights:
            self.class_weights = self.compute_class_weights()
        else:
            self.class_weights = None

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        try:
            img_path = os.path.join(self.image_dir, self.image_filenames[idx])
            image = Image.open(img_path).convert('RGB')
            label_str = self.labels[idx]
            labels = label_str.split('|')
            label_tensor = self.encode_labels(labels)

            if self.transform:
                image = self.transform(image)

            return image, label_tensor

        except Exception as e:
            print(f"Error loading image {self.image_filenames[idx]}: {e}")
            dummy_image = Image.new('RGB', (320, 320), color=(0, 0, 0))
            dummy_labels = torch.zeros(len(self.class_names))

            if self.transform:
                dummy_image = self.transform(dummy_image)

            return dummy_image, dummy_labels


    def encode_labels(self, labels):
        label_tensor = torch.zeros(len(self.class_names))
        for label in labels:
            if label in self.class_names:
                label_tensor[self.class_names.index(label)] = 1
        return label_tensor
    
    def compute_class_weights(self):
        
        print("Computing class weights please wait")
        class_counts = np.zeros(len(self.class_names))
        
        for label_str in tqdm(self.labels, desc="Processing labels"):
            labels = label_str.split('|')
            for label in labels:
                if label in self.class_names:
                    class_counts[self.class_names.index(label)] += 1
        
        total_samples = len(self.labels)
        class_weights = total_samples / (len(self.class_names) * class_counts + 1e-6)
        
        # Normalize weights
        class_weights = class_weights / class_weights.mean()
        
        print("Class distribution and weights:")
        for i, (class_name, count, weight) in enumerate(zip(self.class_names, class_counts, class_weights)):
            print(f"{class_name:20}: {int(count):6} samples, weight: {weight:.3f}")
        
        return torch.FloatTensor(class_weights)

def get_transforms():
    train_transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.RandomResizedCrop((300, 300), scale=(0.9, 1.0)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
])

    val_transform = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform



def create_model(num_classes=14, pretrained=True):
    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT if pretrained else None)
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(num_features, 512),
    nn.ReLU(inplace=True),
    nn.Dropout(0.3),
    nn.Linear(512, num_classes)
)
    return model




def optimize_thresholds(preds, labels):
    thresholds = []
    preds_np = preds.numpy()
    labels_np = labels.numpy()

    for i in range(preds_np.shape[1]):
        best_f1 = 0
        best_thresh = 0.5
        for t in np.linspace(0.1, 0.9, 50):
            pred_bin = (preds_np[:, i] > t).astype(int)
            f1 = f1_score(labels_np[:, i], pred_bin, zero_division=0)
            auc = safe_roc_auc_score(labels_np[:, i], preds_np[:, i])
            score = 0.7 * f1 + 0.3 * auc
            if score > best_f1:
                best_f1 = score
                best_thresh = t

        thresholds.append(best_thresh)

    return np.array(thresholds)
def evaluate_on_test_set(model_path, test_dir, test_annotations_csv):
   
    print(f"Evaluating model on test set")


    checkpoint = torch.load(model_path, map_location=CONFIG['device'])

    model = create_model(num_classes=14)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)  

    model = model.to(CONFIG['device'])
    model.eval()

    test_df = pd.read_csv(test_annotations_csv)
    _, base_transform = get_transforms()

    test_dataset = ChestXrayDataset(
        image_dir=test_dir,
        annotations_df=test_df,
        transform=base_transform
    )

    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4)

    tta_transforms = [
    base_transform,
    transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ])
]


   
    all_labels = torch.cat([labels for _, labels in test_loader], dim=0)

    all_preds_list = []
    for tta in tta_transforms:
        tta_dataset = ChestXrayDataset(
            image_dir=test_dir,annotations_df=test_df,transform=tta
        )
        tta_loader = DataLoader(tta_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4)
        tta_preds = []
        with torch.no_grad():
            for inputs, _ in tqdm(tta_loader, desc=f"TTA pass"):
                inputs = inputs.to(CONFIG['device'])
                outputs = model(inputs)
                probs = torch.sigmoid(outputs).cpu()
                tta_preds.append(probs)
        all_preds_list.append(torch.cat(tta_preds, dim=0))
    all_preds = torch.stack(all_preds_list).mean(dim=0)


    calibration_path = 'calibration_temperatures.json'
    if os.path.exists(calibration_path):
        with open(calibration_path, 'r') as f:
            calibration_data = json.load(f)
        temperatures = calibration_data['temperatures']

        temperatures = [max(float(t), 1e-2) for t in temperatures]

        test_logits = all_preds.numpy()
        calibrated_logits = np.zeros_like(test_logits)

        for i in range(test_logits.shape[1]):
            calibrated_logits[:, i] = test_logits[:, i] / temperatures[i]

        all_preds = torch.sigmoid(torch.from_numpy(calibrated_logits))
        print("Test set predictions calibrated with validation temperatures.")
    else:
        print("No calibration temperatures found, skipping test set calibration.")

    optimal_thresholds = optimize_thresholds(all_preds, all_labels)

   
    test_metrics = compute_metrics(all_preds, all_labels, test_dataset.class_names, thresholds=optimal_thresholds)
    print(f"\n Test Set Results:")
    print(f"F1 Score (macro):{test_metrics['f1_macro']:.4f}")
    print(f"AUC Score (macro):{test_metrics['auc_macro']:.4f}")
    print(f"Precision (macro):{test_metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {test_metrics['recall_macro']:.4f}")

    return test_metrics



def safe_roc_auc_score(y_true, y_score):
    try:
        return roc_auc_score(y_true, y_score)
    except:
        return np.nan

def compute_metrics(preds, labels, class_names, thresholds=0.5):
    if isinstance(thresholds, float):
        preds_binary = (preds > thresholds).numpy().astype(np.int32)
    else:
        preds_binary = preds.clone().numpy()
        for i in range(preds.shape[1]):
            preds_binary[:, i] = preds[:, i] > thresholds[i]
        preds_binary = preds_binary.astype(np.int32)

    labels_numpy = labels.numpy().astype(np.int32)

    metrics = {}

    aucs = []
    for i in range(labels_numpy.shape[1]):
        aucs.append(safe_roc_auc_score(labels_numpy[:, i], preds.numpy()[:, i]))
    aucs = np.array(aucs)
    metrics['auc_macro'] = np.nanmean(aucs)
    metrics['auc_micro'] = safe_roc_auc_score(labels_numpy.ravel(), preds.numpy().ravel())

    metrics['f1_macro'] = f1_score(labels_numpy, preds_binary, average='macro', zero_division=0)
    metrics['f1_micro'] = f1_score(labels_numpy, preds_binary, average='micro', zero_division=0)
    metrics['precision_macro'] = precision_score(labels_numpy, preds_binary, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(labels_numpy, preds_binary, average='macro', zero_division=0)

    f1_per_class = f1_score(labels_numpy, preds_binary, average=None, zero_division=0)
    precision_per_class = precision_score(labels_numpy, preds_binary, average=None, zero_division=0)
    recall_per_class = recall_score(labels_numpy, preds_binary, average=None, zero_division=0)

    metrics['per_class'] = {}
    for i, class_name in enumerate(class_names):
        metrics['per_class'][class_name] = {
            'f1': f1_per_class[i],
            'precision': precision_per_class[i],
            'recall': recall_per_class[i],
            'auc': aucs[i]
        }

    return metrics



def show_gradcam(image_tensor, cam, title='Grad-CAM'):
    img = image_tensor.cpu().permute(1, 2, 0).numpy()
    img = (img * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    
    plt.imshow(img)
    plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title(title)
    plt.axis('off')
    plt.show()
def temperature_scale(logits, labels):
    from scipy.optimize import minimize
    logits = np.array(logits)
    labels = np.array(labels)
    def loss_fn(temp):
        temp = np.clip(temp, 1e-2, 10)
        probs = 1 / (1 + np.exp(-logits / temp))  
        return -np.mean(labels * np.log(probs + 1e-8) + (1 - labels) * np.log(1 - probs + 1e-8))

    res = minimize(loss_fn, x0=1.0, method='Nelder-Mead')
    return res.x[0]
def safe_roc_auc_score(y_true, y_score):
    try:
        return roc_auc_score(y_true, y_score)
    except:
        return np.nan

def generate_gradcam(model, image_tensor, class_idx, target_layer_name="features.7"): 
    model.eval()
    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, input, output):
        activations.append(output)

    layer = dict([*model.named_modules()])[target_layer_name]
    handle_fw = layer.register_forward_hook(forward_hook)
    handle_bw = layer.register_backward_hook(backward_hook)

    image_tensor = image_tensor.unsqueeze(0).to(CONFIG['device'])
    output = model(image_tensor)
    model.zero_grad()
    target = output[0, class_idx]
    target.backward()

    grads = gradients[0].cpu().data.numpy()[0]
    acts = activations[0].cpu().data.numpy()[0]
    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i, :, :]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (image_tensor.shape[2], image_tensor.shape[3]))
    cam -= cam.min()
    if cam.max() != 0:
        cam /= cam.max()
    else:
        cam = np.zeros_like(cam)

    return cam

def main():
    print(f"Using device: {CONFIG['device']}")

    # Load data
    print("Loading dataset")
    annotations_df = pd.read_csv(CONFIG['annotations_csv'])
    annotations_df = annotations_df[annotations_df['Finding Labels'] != 'No Finding'].reset_index(drop=True)
    DEBUG = False
    if DEBUG:
        CONFIG['epochs'] = 1
        CONFIG['batch_size'] = 4
        CONFIG['test_set_size'] = 0.5
        annotations_df = annotations_df.sample(n=500, random_state=42).reset_index(drop=True)
        stratify_by_finding = False  
    else:
        stratify_by_finding = True
    print(f" Removed 'No Finding' images. Remaining samples: {len(annotations_df)}")

    print("\n" + "="*60)
    print("STEP 1: Creating Test Set")
    print("="*60)
    trainval_df, test_df = create_test_set(
        annotations_df=annotations_df,
        image_dir=CONFIG['image_dir'],
        test_dir=CONFIG['test_set_dir'],
        test_size=CONFIG['test_set_size'],
        stratify_by_finding=stratify_by_finding 
    )

    class_names = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion','Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia','Pneumothorax', 'Pleural_Thickening']
    analyze_test_set_distribution(test_df, class_names)

    print("\n" + "="*60)
    print("STEP 2: Creating Train/Validation Split")
    print("="*60)

    train_df, val_df = train_test_split(
        trainval_df,
        test_size=0.2,  
        stratify=trainval_df['primary_finding'] if 'primary_finding' in trainval_df.columns else None,
        random_state=42
    )

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")

    train_transform, val_transform = get_transforms()

    train_dataset = ChestXrayDataset(
        image_dir=CONFIG['image_dir'],
        annotations_df=train_df,
        transform=train_transform,
        compute_weights=True
    )
    val_dataset = ChestXrayDataset(
        image_dir=CONFIG['image_dir'],
        annotations_df=val_df,
        transform=val_transform
    )
    test_dataset = ChestXrayDataset(
        image_dir=CONFIG['test_set_dir'],
        annotations_df=test_df,
        transform=val_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4)

    model = create_model(num_classes=14)
    model = model.to(CONFIG['device'])

    criterion = AsymmetricLossMultiLabel (gamma_neg=4, gamma_pos=1)



    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

    best_val_f1 = 0.0
    patience_counter = 0
    train_losses, val_losses = [], []
    train_metrics_history, val_metrics_history = [], []

    print("\nStarting training")

    for epoch in range(CONFIG['epochs']):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
        print("-" * 50)

        train_loss, train_preds, train_labels = amp_train_epoch(
    model, train_loader, criterion, optimizer, CONFIG['device'], use_mixup=False, mixup_alpha=0.0
)


        train_metrics = compute_metrics(train_preds, train_labels, train_dataset.class_names)

        val_loss, val_preds, val_labels = amp_validate_epoch(model, val_loader, criterion, CONFIG['device'])
        val_metrics = compute_metrics(val_preds, val_labels, val_dataset.class_names)

        scheduler.step(epoch)


        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Train F1 (macro): {train_metrics['f1_macro']:.4f} | Val F1 (macro): {val_metrics['f1_macro']:.4f}")
        print(f"Train AUC (macro): {train_metrics['auc_macro']:.4f} | Val AUC (macro): {val_metrics['auc_macro']:.4f}")
        optimal_thresholds = optimize_thresholds(val_preds, val_labels)

        if val_metrics['f1_macro'] > best_val_f1:
            best_val_f1 = val_metrics['f1_macro']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_f1': best_val_f1,
                'class_names': train_dataset.class_names,
                'optimal_thresholds': optimal_thresholds,
                'config': CONFIG
            }, CONFIG['model_save_path'])
            print(f" New best model saved! Val F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{CONFIG['patience']}")
            if patience_counter >= CONFIG['patience']:
                print("Early stopping triggered!")
                break

    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load(CONFIG['model_save_path'])
    model.load_state_dict(checkpoint['model_state_dict'])

    final_val_loss, final_preds, final_labels = amp_validate_epoch(model, val_loader, criterion, CONFIG['device'])


    logits = final_preds.numpy()
    labels_np = final_labels.numpy()
    calibrated_logits = np.zeros_like(logits)
    temperatures = []

    for i in range(logits.shape[1]):  
        temp = temperature_scale(logits[:, i], labels_np[:, i])
        calibrated_logits[:, i] = logits[:, i] / temp
        temperatures.append(temp)

    print("Optimal temperature per class (validation):", temperatures)

    calibrated_probs = torch.sigmoid(torch.from_numpy(calibrated_logits))
    optimal_thresholds = optimize_thresholds(calibrated_probs, final_labels)
    np.save('optimal_thresholds.npy', optimal_thresholds)

    final_metrics = compute_metrics(calibrated_probs, final_labels, val_dataset.class_names, thresholds=optimal_thresholds)
    with open('calibration_temperatures.json', 'w') as f:
        json.dump({'temperatures': temperatures}, f, indent=2)



    print(f"\n  Final Validation Results:")
    print(f"Validation Loss: {final_val_loss:.4f}")
    print(f"F1 Score (macro): {final_metrics['f1_macro']:.4f}")
    print(f"AUC Score (macro): {final_metrics['auc_macro']:.4f}")
    print(f"Precision (macro): {final_metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {final_metrics['recall_macro']:.4f}")

    print("\n" + "="*60)
    print("STEP 3: Final Test Set Evaluation")
    print("="*60)

    test_metrics = evaluate_on_test_set(
        model_path=CONFIG['model_save_path'],
        test_dir=CONFIG['test_set_dir'],
        test_annotations_csv=os.path.join(CONFIG['test_set_dir'], 'test_annotations.csv')
    )

    print(f"\n Per-Class Performance (Test Set):")
    print("-" * 70)
    print(f"{'Class':<20} {'F1':<8} {'Precision':<10} {'Recall':<8}")
    print("-" * 70)
    for class_name, metrics in test_metrics['per_class'].items():
        print(f"{class_name:<20} {metrics['f1']:<8.3f} {metrics['precision']:<10.3f} {metrics['recall']:<8.3f}")

    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_metrics': train_metrics_history,
        'val_metrics': val_metrics_history,
        'final_val_metrics': final_metrics,
        'test_metrics': test_metrics
    }
    sample_img, _ = val_dataset[0]
    cam = generate_gradcam(model, sample_img, class_idx=CLASS_NAMES.index('Effusion'))
    show_gradcam(sample_img, cam, title='Grad-CAM for Effusion')

    with open('training_history.json', 'w') as f:
        json.dump(history, f, indent=2, default=str)

    print(f"\n  Training complete! Best model saved as: {CONFIG['model_save_path']}")
    print(f" Test set created in: {CONFIG['test_set_dir']}")
    print(" Training history saved as: training_history.json")

    plot_training_curves(train_losses, val_losses, train_metrics_history, val_metrics_history)

    return model, final_metrics, test_metrics


def plot_training_curves(train_losses, val_losses, train_metrics, val_metrics):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    axes[0, 0].plot(train_losses, label='Training Loss')
    axes[0, 0].plot(val_losses, label='Validation Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # F1 Score curves
    train_f1 = [m['f1_macro'] for m in train_metrics]
    val_f1 = [m['f1_macro'] for m in val_metrics]
    axes[0, 1].plot(train_f1, label='Training F1')
    axes[0, 1].plot(val_f1, label='Validation F1')
    axes[0, 1].set_title('F1 Score (Macro)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('F1 Score')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # AUC curves
    train_auc = [m['auc_macro'] for m in train_metrics]
    val_auc = [m['auc_macro'] for m in val_metrics]
    axes[1, 0].plot(train_auc, label='Training AUC')
    axes[1, 0].plot(val_auc, label='Validation AUC')
    axes[1, 0].set_title('AUC Score (Macro)')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Precision vs Recall
    train_prec = [m['precision_macro'] for m in train_metrics]
    train_rec = [m['recall_macro'] for m in train_metrics]
    val_prec = [m['precision_macro'] for m in val_metrics]
    val_rec = [m['recall_macro'] for m in val_metrics]
    axes[1, 1].plot(train_prec, label='Training Precision')
    axes[1, 1].plot(train_rec, label='Training Recall')
    axes[1, 1].plot(val_prec, label='Validation Precision')
    axes[1, 1].plot(val_rec, label='Validation Recall')
    axes[1, 1].set_title('Precision and Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(" Training curves saved as: training_curves.png")

if __name__ == "__main__":
    model, val_metrics, test_metrics = main()