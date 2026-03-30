"""
Загрузка и предобработка датасета таблеток
"""

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from typing import Tuple, Dict

def get_data_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def load_data(data_dir: str = './dataset', 
              val_split: float = 0.2,
              batch_size: int = 32) -> Tuple[DataLoader, DataLoader, Dict]:
    train_transform, val_transform = get_data_transforms()
    
    full_dataset = datasets.ImageFolder(
        root=data_dir,
        transform=train_transform  
    )
    train_dataset = datasets.ImageFolder(
    root='./dataset_classified/train', 
    transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        root='./dataset_classified/val', 
        transform=val_transform
    )
   
    class_names =  train_dataset.classes
    num_classes = len(class_names)
    
    print(f"Всего изображений: {len(full_dataset)}")
    print(f"Количество классов: {num_classes}")
    print(f"Классы: {class_names[:10]}...") 
    
    val_size = int(len(val_dataset))
    train_size = len(train_dataset)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    class_info = {
        'num_classes': num_classes,
        'class_names': class_names,
        'train_size': train_size,
        'val_size': val_size
    }
    
    return train_loader, val_loader, class_info

if __name__ == "__main__":
    train_loader, val_loader, info = load_data('./dataset', batch_size=32)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")