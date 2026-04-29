# -*- coding: utf-8 -*-
"""
Inference script using pre-trained weights
Loads the saved model and performs classification without training
Shows random samples of buses and cars to evaluate model performance
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict

# Define the same CNN architecture that was used for training
class CnNet(nn.Module):
    def __init__(self, num_classes=2):
        nn.Module.__init__(self)
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        # After three pooling layers: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.fc = nn.Linear(8*8*64, num_classes)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out

def get_random_samples_by_class(dataset, class_names, samples_per_class=5):
    """
    Get random samples from each class
    Returns: list of (image, label, index) tuples
    """
    # Group indices by class
    class_indices = defaultdict(list)
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        class_indices[label].append(idx)

    # Randomly select samples from each class
    random_samples = []
    for class_idx, class_name in enumerate(class_names):
        if len(class_indices[class_idx]) >= samples_per_class:
            selected_indices = random.sample(class_indices[class_idx], samples_per_class)
            for idx in selected_indices:
                image, label = dataset[idx]
                random_samples.append((image, label, idx, class_name))
        else:
            # If not enough samples, take all available
            for idx in class_indices[class_idx]:
                image, label = dataset[idx]
                random_samples.append((image, label, idx, class_name))

    return random_samples

if __name__ == '__main__':
    print("Loading pre-trained model for inference...")

    # Set device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load test dataset with the same transforms as during training
    data_transforms = transforms.Compose([
                            transforms.Resize(68),
                            transforms.CenterCrop(64),
                            transforms.ToTensor()])

    test_dataset = torchvision.datasets.ImageFolder(root='./data/test',
                                                 transform=data_transforms)

    # Get class names
    class_names = test_dataset.classes
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    # Identify which class is bus and which is car (assuming binary classification)
    bus_class_name = None
    car_class_name = None

    for name in class_names:
        if 'bus' in name.lower():
            bus_class_name = name
        elif 'car' in name.lower() or 'auto' in name.lower():
            car_class_name = name

    # If specific names not found, use the first two classes
    if bus_class_name is None:
        bus_class_name = class_names[0]
    if car_class_name is None:
        car_class_name = class_names[1] if len(class_names) > 1 else class_names[0]

    print(f"Bus class: {bus_class_name}")
    print(f"Car class: {car_class_name}")

    # Create data loader
    batch_size = 10
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size,
                                           shuffle=False, num_workers=0)

    # Initialize the model
    net = CnNet(num_classes=num_classes).to(device)

    # Load pre-trained weights
    weights_file = 'CnNet.ckpt'
    if os.path.exists(weights_file):
        net.load_state_dict(torch.load(weights_file, map_location=device))
        print(f"Successfully loaded weights from '{weights_file}'")
    else:
        print(f"Error: Weights file '{weights_file}' not found!")
        print("Please make sure you've run the training script first.")
        exit(1)

    # Set to evaluation mode
    net.eval()

    # Evaluate on test set
    print("\n" + "="*50)
    print("Evaluating model on test set...")
    print("="*50)

    correct_predictions = 0
    num_test_samples = len(test_dataset)
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)

            correct_predictions += (predicted == labels).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct_predictions / num_test_samples
    print(f'\nModel accuracy on test set: {accuracy:.2f}%')
    print(f'Correct predictions: {correct_predictions}/{num_test_samples}')

    # Display random samples from each class
    print("\n" + "="*50)
    print("Displaying random samples from each class...")
    print("="*50)

    # Set random seed for reproducibility (optional)
    # random.seed(42)

    # Define how many samples to show from each class
    samples_per_class = 5  # You can change this number
    total_samples = samples_per_class * len(class_names)

    print(f"Showing {samples_per_class} random {bus_class_name} and {samples_per_class} random {car_class_name}")

    # Get random samples from each class
    random_samples = get_random_samples_by_class(test_dataset, class_names, samples_per_class)

    # Shuffle the samples to mix buses and cars
    random.shuffle(random_samples)

    # Make predictions on these random samples
    plt.figure(figsize=(15, 2 * ((total_samples + 4) // 5)))
    rows = (total_samples + 4) // 5  # Ceiling division

    for idx, (image, true_label, sample_idx, class_name) in enumerate(random_samples):
        plt.subplot(rows, 5, idx + 1)

        # Prepare image for model
        image_batch = image.unsqueeze(0).to(device)

        # Make prediction
        with torch.no_grad():
            output = net(image_batch)
            _, predicted = torch.max(output, 1)

        # Display image
        img_display = image.numpy().transpose((1, 2, 0))
        plt.imshow(img_display)

        true_class = class_names[true_label]
        pred_class = class_names[predicted.cpu().numpy()[0]]

        # Color code: green for correct, red for incorrect
        color = 'green' if true_class == pred_class else 'red'

        # Add class icon to title
        class_icon = "" if true_class == bus_class_name else ""
        correct_icon = "" if true_class == pred_class else ""

        plt.title(f'{class_icon} True: {true_class}\n{correct_icon} Pred: {pred_class}',
                  color=color, fontsize=9)
        plt.axis('off')

    plt.tight_layout()
    plt.show()

    # Calculate and display per-class accuracy on random samples
    print("\n" + "="*50)
    print("Performance on random samples:")
    print("="*50)

    class_correct_random = defaultdict(int)
    class_total_random = defaultdict(int)

    for image, true_label, _, class_name in random_samples:
        image_batch = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = net(image_batch)
            _, predicted = torch.max(output, 1)

        true_class = class_names[true_label]
        pred_class = class_names[predicted.cpu().numpy()[0]]

        if true_class == pred_class:
            class_correct_random[true_class] += 1
        class_total_random[true_class] += 1

    for class_name in class_names:
        if class_total_random[class_name] > 0:
            acc = 100 * class_correct_random[class_name] / class_total_random[class_name]
            icon = "🚌" if class_name == bus_class_name else "🚗"
            print(f'{icon} {class_name:15s}: {acc:.2f}% ({class_correct_random[class_name]}/{class_total_random[class_name]})')

    # Display sample predictions with more details
    print("\n" + "="*50)
    print("Detailed random sample predictions:")
    print("="*50)

    # Show detailed results in a table format
    print(f"\n{'#':<4} {'True Class':<12} {'Predicted':<12} {'Correct':<8} {'Confidence':<10}")
    print("-" * 55)

    for idx, (image, true_label, sample_idx, class_name) in enumerate(random_samples[:10]):  # Show first 10
        image_batch = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = net(image_batch)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        true_class = class_names[true_label]
        pred_class = class_names[predicted.cpu().numpy()[0]]
        is_correct = true_class == pred_class
        conf = confidence.cpu().numpy()[0]

        icon = "✓" if is_correct else "✗"
        print(f'{idx+1:<4} {true_class:<12} {pred_class:<12} {icon:<8} {conf*100:.1f}%')

    # Optionally, run inference on random single images from each class
    print("\n" + "="*50)
    print("Random single image inference demo:")
    print("="*50)

    # Show one random bus and one random car
    for target_class_name in [bus_class_name, car_class_name]:
        # Find index of target class
        target_class_idx = class_names.index(target_class_name)

        # Get random index of that class
        class_indices = [i for i in range(len(test_dataset)) if test_dataset[i][1] == target_class_idx]
        if class_indices:
            random_idx = random.choice(class_indices)
            sample_image, sample_label = test_dataset[random_idx]
            sample_image_batch = sample_image.unsqueeze(0).to(device)

            with torch.no_grad():
                output = net(sample_image_batch)
                probabilities = torch.nn.functional.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            # Display single image
            plt.figure(figsize=(4, 4))
            img_display = sample_image.numpy().transpose((1, 2, 0))
            plt.imshow(img_display)
            true_class = class_names[sample_label]
            pred_class = class_names[predicted.cpu().numpy()[0]]
            conf = confidence.cpu().numpy()[0]
            color = 'green' if true_class == pred_class else 'red'

            icon = "🚌" if true_class == bus_class_name else "🚗"
            plt.title(f'{icon} True: {true_class}\nPred: {pred_class}\nConf: {conf*100:.1f}%',
                      color=color)
            plt.axis('off')
            plt.show()

            print(f"\nRandom {target_class_name} sample:")
            print(f"  True class: {true_class}")
            print(f"  Predicted class: {pred_class}")
            print(f"  Confidence: {conf*100:.1f}%")
            print(f"  Correct: {'Yes' if true_class == pred_class else 'No'}")

    print("\n" + "="*50)
    print("Classification Report (Full Test Set):")
    print("="*50)

    from collections import Counter
    class_correct = Counter()
    class_total = Counter()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)

            for i in range(len(labels)):
                label = class_names[labels[i]]
                pred = class_names[predicted[i]]
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1

    for class_name in class_names:
        if class_total[class_name] > 0:
            acc = 100 * class_correct[class_name] / class_total[class_name]
            icon = "🚌" if class_name == bus_class_name else "🚗"
            print(f'{icon} {class_name:15s}: {acc:.2f}% ({class_correct[class_name]}/{class_total[class_name]})')

    print("\nInference completed successfully!")
