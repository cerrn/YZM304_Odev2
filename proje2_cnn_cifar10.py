# YZM304 Derin Öğrenme - Proje 2 / CNN, Feature Extraction, Hybrid ML
import os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", DEVICE)

FAST_MODE = False  # hızlı deneme için True, nihai teslim için False
FAST_TRAIN_SIZE = 5000
FAST_TEST_SIZE = 1000
BATCH_SIZE = 128
NUM_EPOCHS = 5
LEARNING_RATE = 1e-3
NUM_WORKERS = 2

ROOT_DIR = Path(".")
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
FEATURE_DIR = OUTPUT_DIR / "features"
FIGURE_DIR = OUTPUT_DIR / "figures"
for d in [DATA_DIR, OUTPUT_DIR, FEATURE_DIR, FIGURE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
train_dataset = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=train_transform)
test_dataset = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=test_transform)
classes = train_dataset.classes
num_classes = len(classes)
print("Sınıflar:", classes)
print("Train uzunluğu:", len(train_dataset), "Test uzunluğu:", len(test_dataset))
if FAST_MODE:
    train_dataset = Subset(train_dataset, list(range(FAST_TRAIN_SIZE)))
    test_dataset = Subset(test_dataset, list(range(FAST_TEST_SIZE)))
    print("FAST_MODE aktif:", len(train_dataset), len(test_dataset))
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

class LeNetLikeCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5), nn.ReLU(), nn.AvgPool2d(2, 2),
            nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(), nn.AvgPool2d(2, 2),
            nn.Flatten())
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))

class ImprovedLeNetCNN(nn.Module):
    def __init__(self, num_classes=10, dropout_p=0.3):
        super().__init__()
        # Model 1 ile aynı conv/fc hiperparametreleri korunur; sadece BatchNorm ve Dropout eklenir.
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5), nn.BatchNorm2d(6), nn.ReLU(), nn.AvgPool2d(2, 2),
            nn.Conv2d(6, 16, kernel_size=5), nn.BatchNorm2d(16), nn.ReLU(), nn.AvgPool2d(2, 2),
            nn.Flatten())
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(120, 84), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(84, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))

def create_resnet18_for_cifar10(num_classes=10, pretrained=False):
    try:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(pretrained=pretrained)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

class DeepCNNClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.20),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        self.classifier = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))
    @torch.no_grad()
    def extract_features(self, x):
        self.eval()
        return self.features(x)

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train(); running_loss = correct = total = 0
    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(); outputs = model(images); loss = criterion(outputs, labels)
        loss.backward(); optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item(); total += labels.size(0)
    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval(); running_loss = correct = total = 0; all_preds = []; all_labels = []
    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images); loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item(); total += labels.size(0)
        all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.cpu().numpy())
    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels)

def fit_model(model, model_name, train_loader, test_loader, epochs=NUM_EPOCHS, lr=LEARNING_RATE):
    model = model.to(DEVICE); criterion = nn.CrossEntropyLoss(); optimizer = optim.Adam(model.parameters(), lr=lr)
    history = []; best_acc = 0.0; best_path = OUTPUT_DIR / f"{model_name}_best.pt"
    print(f"\n--- {model_name} eğitimi başlıyor ---")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, DEVICE)
        history.append({"model": model_name, "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "test_loss": test_loss, "test_acc": test_acc})
        if test_acc > best_acc:
            best_acc = test_acc; torch.save(model.state_dict(), best_path)
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | test_loss={test_loss:.4f} test_acc={test_acc:.4f}")
    history_df = pd.DataFrame(history); history_df.to_csv(OUTPUT_DIR / f"{model_name}_history.csv", index=False)
    return model, history_df, best_path

def plot_history(history_df, model_name):
    plt.figure(figsize=(8, 5)); plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss"); plt.plot(history_df["epoch"], history_df["test_loss"], marker="o", label="Test Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"{model_name} Loss"); plt.legend(); plt.grid(True); plt.savefig(FIGURE_DIR / f"{model_name}_loss.png", dpi=150, bbox_inches="tight"); plt.show()
    plt.figure(figsize=(8, 5)); plt.plot(history_df["epoch"], history_df["train_acc"], marker="o", label="Train Accuracy"); plt.plot(history_df["epoch"], history_df["test_acc"], marker="o", label="Test Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title(f"{model_name} Accuracy"); plt.legend(); plt.grid(True); plt.savefig(FIGURE_DIR / f"{model_name}_accuracy.png", dpi=150, bbox_inches="tight"); plt.show()

def save_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(10, 10)); disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    plt.title(f"{model_name} Karmaşıklık Matrisi"); plt.savefig(FIGURE_DIR / f"{model_name}_confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.show()
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(OUTPUT_DIR / f"{model_name}_confusion_matrix.csv")

models_to_train = {
    "model1_lenet_like": LeNetLikeCNN(num_classes),
    "model2_improved_lenet": ImprovedLeNetCNN(num_classes),
    "model3_resnet18": create_resnet18_for_cifar10(num_classes, pretrained=False),
    "model5_deepcnn": DeepCNNClassifier(num_classes),
}
histories = []; trained_models = {}; best_paths = {}
for name, model in models_to_train.items():
    trained_model, history_df, best_path = fit_model(model, name, train_loader, test_loader)
    histories.append(history_df); trained_models[name] = trained_model; best_paths[name] = best_path
    plot_history(history_df, name)
pd.concat(histories, ignore_index=True).to_csv(OUTPUT_DIR / "all_training_history.csv", index=False)

criterion = nn.CrossEntropyLoss(); summary_rows = []
for name, model in trained_models.items():
    test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n{name} final test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=classes))
    save_confusion_matrix(y_true, y_pred, name)
    summary_rows.append({"model": name, "test_loss": test_loss, "test_accuracy": test_acc})
results_df = pd.DataFrame(summary_rows).sort_values("test_accuracy", ascending=False)
results_df.to_csv(OUTPUT_DIR / "results_summary.csv", index=False)
print(results_df)

@torch.no_grad()
def extract_feature_dataset(cnn_model, loader, device):
    cnn_model.eval(); features_list = []; labels_list = []
    for images, labels in tqdm(loader, leave=False):
        images = images.to(device); feats = cnn_model.extract_features(images)
        features_list.append(feats.cpu().numpy()); labels_list.append(labels.numpy())
    return np.concatenate(features_list, axis=0), np.concatenate(labels_list, axis=0)

feature_source_model = trained_models["model5_deepcnn"].to(DEVICE)
X_train_features, y_train_features = extract_feature_dataset(feature_source_model, train_loader, DEVICE)
X_test_features, y_test_features = extract_feature_dataset(feature_source_model, test_loader, DEVICE)
np.save(FEATURE_DIR / "X_train_features.npy", X_train_features)
np.save(FEATURE_DIR / "y_train_labels.npy", y_train_features)
np.save(FEATURE_DIR / "X_test_features.npy", X_test_features)
np.save(FEATURE_DIR / "y_test_labels.npy", y_test_features)
print("X_train_features:", X_train_features.shape, "uzunluk:", len(X_train_features))
print("y_train_labels:", y_train_features.shape, "uzunluk:", len(y_train_features))
print("X_test_features:", X_test_features.shape, "uzunluk:", len(X_test_features))
print("y_test_labels:", y_test_features.shape, "uzunluk:", len(y_test_features))

rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
rf.fit(X_train_features, y_train_features)
rf_pred = rf.predict(X_test_features)
rf_acc = accuracy_score(y_test_features, rf_pred)
print("Model4 Hybrid CNN Features + RandomForest Accuracy:", rf_acc)
print(classification_report(y_test_features, rf_pred, target_names=classes))
save_confusion_matrix(y_test_features, rf_pred, "model4_hybrid_randomforest")
hybrid_row = pd.DataFrame([{"model": "model4_hybrid_randomforest", "test_loss": np.nan, "test_accuracy": rf_acc}])
results_df = pd.concat([results_df, hybrid_row], ignore_index=True).sort_values("test_accuracy", ascending=False)
results_df.to_csv(OUTPUT_DIR / "results_summary_with_hybrid.csv", index=False)
print(results_df)

plt.figure(figsize=(10, 5)); plt.bar(results_df["model"], results_df["test_accuracy"])
plt.xticks(rotation=30, ha="right"); plt.ylabel("Test Accuracy"); plt.title("Tüm Modellerin Test Accuracy Karşılaştırması"); plt.ylim(0, 1); plt.grid(axis="y")
plt.savefig(FIGURE_DIR / "all_models_accuracy_comparison.png", dpi=150, bbox_inches="tight"); plt.show()
print("Tüm çıktılar outputs/ klasörüne kaydedildi.")
