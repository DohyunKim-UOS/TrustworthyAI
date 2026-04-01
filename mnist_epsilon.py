import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os

class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(12544, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

def train_mnist(model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

def test_mnist(model, device, test_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    accuracy = 100. * correct / len(test_loader.dataset)
    return accuracy

def fgsm_targeted(model, x, target, eps):
    x.requires_grad_(True)
    output = model(x)
    loss = F.cross_entropy(output, target)
    model.zero_grad()
    loss.backward()
    x_adv = x - eps * x.grad.data.sign()
    return torch.clamp(x_adv, 0, 1)

def fgsm_untargeted(model, x, label, eps):
    x.requires_grad_(True)
    output = model(x)
    loss = F.cross_entropy(output, label)
    model.zero_grad()
    loss.backward()
    x_adv = x + eps * x.grad.data.sign()
    return torch.clamp(x_adv, 0, 1)

def pgd_targeted(model, x, target, k, eps, eps_step):
    x_adv = x.clone().detach()
    for _ in range(k):
        x_adv.requires_grad_(True)
        output = model(x_adv)
        loss = F.cross_entropy(output, target)
        model.zero_grad()
        loss.backward()
        x_adv = x_adv - eps_step * x_adv.grad.data.sign()
        x_adv = torch.max(torch.min(x_adv, x + eps), x - eps)
        x_adv = torch.clamp(x_adv, 0, 1).detach()
    return x_adv

def pgd_untargeted(model, x, label, k, eps, eps_step):
    x_adv = x.clone().detach()
    for _ in range(k):
        x_adv.requires_grad_(True)
        output = model(x_adv)
        loss = F.cross_entropy(output, label)
        model.zero_grad()
        loss.backward()
        x_adv = x_adv + eps_step * x_adv.grad.data.sign()
        x_adv = torch.max(torch.min(x_adv, x + eps), x - eps)
        x_adv = torch.clamp(x_adv, 0, 1).detach()
    return x_adv

def run_attack(model, device, test_loader, attack_type, eps, target_class=7):
    model.eval()
    success = 0
    total = 0
    if not os.path.exists('results'): os.makedirs('results')
    for data_batch, target_batch in test_loader:
        data_batch, target_batch = data_batch.to(device), target_batch.to(device)
        for b in range(data_batch.size(0)):
            if total >= 100: break
            data, target = data_batch[b:b+1], target_batch[b:b+1]
            if "targeted" in attack_type and target.item() == target_class: continue
            
            if attack_type == "targeted_fgsm":
                adv = fgsm_targeted(model, data, torch.tensor([target_class]).to(device), eps)
            elif attack_type == "untargeted_fgsm":
                adv = fgsm_untargeted(model, data, target, eps)
            elif attack_type == "targeted_pgd":
                adv = pgd_targeted(model, data, torch.tensor([target_class]).to(device), 40, eps, 0.01)
            elif attack_type == "untargeted_pgd":
                adv = pgd_untargeted(model, data, target, 40, eps, 0.01)
            
            output = model(adv)
            pred = output.argmax(dim=1, keepdim=True)
            if "targeted" in attack_type:
                if pred.item() == target_class: success += 1
            else:
                if pred.item() != target.item(): success += 1
            total += 1
            
            if eps == 0.3 and total <= 5:
                plt.figure(figsize=(9, 3))
                plt.subplot(1, 3, 1); plt.imshow(data.squeeze().detach().cpu().numpy(), cmap='gray')
                plt.subplot(1, 3, 2); plt.imshow(adv.squeeze().detach().cpu().numpy(), cmap='gray')
                plt.subplot(1, 3, 3); plt.imshow((adv - data).squeeze().detach().cpu().numpy(), cmap='gray')
                plt.savefig(f'results/{attack_type}_eps{eps}_{total}.png'); plt.close()
        if total >= 100: break
    return 100. * success / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([transforms.ToTensor()])
    train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=64, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=64, shuffle=False)
    
    model = MNISTModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("--- Training Model ---")
    for epoch in range(1, 6):
        train_mnist(model, device, train_loader, optimizer, epoch)
        acc = test_mnist(model, device, test_loader)
        print(f"Epoch {epoch} Accuracy: {acc:.2f}%")
        if acc >= 95.0: break

    attacks = ["targeted_fgsm", "untargeted_fgsm", "targeted_pgd", "untargeted_pgd"]
    epsilons = [0.05, 0.1, 0.2, 0.3]
    summary_results = {a: [] for a in attacks}

    print("\n--- Running Attacks ---")
    for attack in attacks:
        for eps in epsilons:
            sr = run_attack(model, device, test_loader, attack, eps)
            summary_results[attack].append(sr)

    print("\n" + "="*65)
    print(f"{'Attack Type':<20} | {'eps=0.05':<8} | {'eps=0.1':<8} | {'eps=0.2':<8} | {'eps=0.3':<8}")
    print("-" * 65)
    for attack, srs in summary_results.items():
        print(f"{attack:<20} | {srs[0]:<8.2f} | {srs[1]:<8.2f} | {srs[2]:<8.2f} | {srs[3]:<8.2f}")
    print("="*65)

if __name__ == '__main__':
    main()