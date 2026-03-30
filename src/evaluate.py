"""
Метрики и анализ результатов
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

def evaluate_model(model: nn.Module,
                   dataloader: DataLoader,
                   device: torch.device,
                   class_names: List[str]) -> Dict:
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels
    }

def print_metrics(results: Dict, class_names: List[str]):
    """
    Печатает метрики для каждого класса
    """
    print("\n" + "="*60)
    print("МЕТРИКИ КЛАССИФИКАЦИИ")
    print("="*60)
    print(f"\nОбщая точность (Accuracy): {results['accuracy']*100:.2f}%")
    
    print("\n" + "-"*60)
    print(f"{'Класс':<30} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*60)
    
    for i, class_name in enumerate(class_names):
        if str(i) in results['classification_report']:
            metrics = results['classification_report'][str(i)]
            print(f"{class_name[:28]:<30} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1-score']:<12.4f}")
    
    print("-"*60)

def plot_confusion_matrix(results: Dict, class_names: List[str], top_n: int = 10):
    """
    Визуализация матрицы ошибок (показываем топ-N классов)
    """
    cm = results['confusion_matrix']
    
    errors = cm.sum(axis=1) - np.diag(cm)
    worst_classes_idx = np.argsort(errors)[-top_n:][::-1]
    worst_classes_names = [class_names[i] for i in worst_classes_idx]
    
    cm_subset = cm[np.ix_(worst_classes_idx, worst_classes_idx)]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_subset, annot=True, fmt='d', cmap='Blues',
                xticklabels=worst_classes_names,
                yticklabels=worst_classes_names)
    plt.title(f'Confusion Matrix - Top {top_n} Classes with Most Errors')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    return worst_classes_idx, worst_classes_names

def analyze_errors(results: Dict, class_names: List[str], top_n: int = 5):
    cm = results['confusion_matrix']
    
    errors_per_class = cm.sum(axis=1) - np.diag(cm)
    
    worst_idx = np.argsort(errors_per_class)[-top_n:][::-1]
    worst_classes = [(class_names[i], errors_per_class[i]) for i in worst_idx]
    
    print("\n" + "="*60)
    print(f"АНАЛИЗ ОШИБОК: ТОП-{top_n} КЛАССОВ С НАИБОЛЬШИМ КОЛИЧЕСТВОМ ОШИБОК")
    print("="*60)
    for class_name, error_count in worst_classes:
        print(f"   {class_name}: {int(error_count)} ошибок")
    
    perfect_classes = [(class_names[i], cm[i][i]) for i in range(len(class_names)) 
                       if errors_per_class[i] == 0 and cm[i][i] > 0]
    
    print("\n" + "="*60)
    print("✨ КЛАССЫ БЕЗ ОШИБОК")
    print("="*60)
    for class_name, correct_count in perfect_classes:
        print(f"   {class_name}: {correct_count} правильных предсказаний")
    
    return worst_classes, perfect_classes