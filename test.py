import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
from tqdm import tqdm # 진행률 표시를 위한 라이브러리

#  MNIST를 위한 간단한 CNN 구조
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

def train_model(model, device, train_loader, optimizer, desc):
    model.train()
    # tqdm으로 학습 진행률 표시
    pbar = tqdm(train_loader, desc=desc, leave=False)
    for data, target in pbar:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()
        pbar.set_postfix(loss=loss.item())

def test_model(model, device, test_loader, desc):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc=desc, leave=False):
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    return 100. * correct / len(test_loader.dataset)

# [cite: 35] Targeted FGSM 구현
def fgsm_targeted(model, x, target, eps):
    x.requires_grad_(True)
    output = model(x)
    loss = F.cross_entropy(output, target)
    model.zero_grad()
    loss.backward()
    x_adv = x - eps * x.grad.data.sign() # 손실 최소화를 위해 마이너스 사용 [cite: 48]
    return torch.clamp(x_adv, 0, 1)

# [cite: 60] Untargeted FGSM 구현
def fgsm_untargeted(model, x, label, eps):
    x.requires_grad_(True)
    output = model(x)
    loss = F.cross_entropy(output, label)
    model.zero_grad()
    loss.backward()
    x_adv = x + eps * x.grad.data.sign() # 손실 최대화를 위해 플러스 사용 [cite: 73]
    return torch.clamp(x_adv, 0, 1)

# [cite: 80] Targeted PGD 구현
def pgd_targeted(model, x, target, k, eps, eps_step):
    x_adv = x.clone().detach()
    for _ in range(k):
        x_adv.requires_grad_(True)
        output = model(x_adv)
        loss = F.cross_entropy(output, target)
        model.zero_grad()
        loss.backward()
        x_adv = x_adv - eps_step * x_adv.grad.data.sign()
        # [cite: 106] 원본 이미지 주변의 epsilon-ball로 투영(Projection)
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

def run_attack(model, device, test_loader, dataset_name, attack_type, eps, target_class=7):
    model.eval()
    success = 0
    total = 0
    res_dir = f'results/{dataset_name}'
    if not os.path.exists(res_dir): os.makedirs(res_dir)
    
    # 공격 진행률 표시 (최대 100개 샘플) [cite: 116]
    pbar = tqdm(total=100, desc=f"Attacking {dataset_name} ({attack_type})", leave=False)
    
    for data_batch, target_batch in test_loader:
        data_batch, target_batch = data_batch.to(device), target_batch.to(device)
        for b in range(data_batch.size(0)):
            if total >= 100: break
            data, target = data_batch[b:b+1], target_batch[b:b+1]
            if "targeted" in attack_type and target.item() == target_class: continue
            
            # 공격 유형별 실행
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
            
            # [cite: 117, 118] 공격 성공 여부 판단
            if "targeted" in attack_type:
                if pred.item() == target_class: success += 1
            else:
                if pred.item() != target.item(): success += 1
            
            total += 1
            pbar.update(1)
            
            # 시각화 저장 (5개 샘플) [cite: 121]
            if eps == 0.3 and total <= 5:
                plt.figure(figsize=(9, 3))
                img = data.squeeze().detach().cpu().numpy()
                adv_img = adv.squeeze().detach().cpu().numpy()
                if dataset_name == "CIFAR10":
                    img = img.transpose(1, 2, 0)
                    adv_img = adv_img.transpose(1, 2, 0)
                plt.subplot(1, 3, 1); plt.imshow(img, cmap='gray' if dataset_name=="MNIST" else None)
                plt.subplot(1, 3, 2); plt.imshow(adv_img, cmap='gray' if dataset_name=="MNIST" else None)
                plt.subplot(1, 3, 3); plt.imshow((adv_img - img).sum(axis=2) if dataset_name=="CIFAR10" else (adv_img-img), cmap='gray')
                plt.savefig(f'{res_dir}/{attack_type}_eps{eps}_{total}.png'); plt.close()
        if total >= 100: break
    pbar.close()
    return 100. * success / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epsilons = [0.05, 0.1, 0.2, 0.3]
    attacks = ["targeted_fgsm", "untargeted_fgsm", "targeted_pgd", "untargeted_pgd"]

    #  CIFAR-10은 사전 학습된 ResNet-18 사용
    datasets_info = {
        "MNIST": (MNISTModel(), transforms.Compose([transforms.ToTensor()])),
        "CIFAR10": (models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1), 
                    transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()]))
    }
    
    for d_name, (model, transform) in datasets_info.items():
        print(f"\n[Step] Processing {d_name}")
        if d_name == "CIFAR10":
            model.fc = nn.Linear(model.fc.in_features, 10) # 10개 클래스로 수정
        model = model.to(device)
        
        train_set = getattr(datasets, d_name)('./data', train=True, download=True, transform=transform)
        test_set = getattr(datasets, d_name)('./data', train=False, transform=transform)
        train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=64, shuffle=False)
        
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        # [cite: 28] 정확도 목표치 설정
        target_acc = 95.0 if d_name == "MNIST" else 80.0
        
        # 순차적 학습 진행 
        for epoch in range(1, 11):
            train_model(model, device, train_loader, optimizer, f"{d_name} Train Epoch {epoch}")
            acc = test_model(model, device, test_loader, f"{d_name} Testing")
            print(f"Epoch {epoch} Accuracy: {acc:.2f}% (Target: {target_acc}%)")
            if acc >= target_acc:
                print(f"Target accuracy reached for {d_name}!")
                break

        summary = {a: [] for a in attacks}
        for attack in tqdm(attacks, desc=f"Running all attacks on {d_name}"):
            for eps in epsilons:
                sr = run_attack(model, device, test_loader, d_name, attack, eps)
                summary[attack].append(sr)

        # 요약 결과 출력 
        print("\n" + "="*65)
        print(f"{d_name} Results | {'eps=0.05':<8} | {'eps=0.1':<8} | {'eps=0.2':<8} | {'eps=0.3':<8}")
        print("-" * 65)
        for attack, srs in summary.items():
            print(f"{attack:<20} | {srs[0]:<8.2f} | {srs[1]:<8.2f} | {srs[2]:<8.2f} | {srs[3]:<8.2f}")
        print("="*65)

if __name__ == '__main__':
    main()
