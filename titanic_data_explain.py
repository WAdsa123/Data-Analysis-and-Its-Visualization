import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def load_and_split_data(test_size=0.2):
    df = pd.read_csv('D:\\titanic\\titanic\\train.csv')
    age_sur = df[['Age', 'Survived']].dropna(how='any').sort_values('Age').reset_index(drop=True)
    train_data, val_data = train_test_split(
        age_sur,
        test_size=test_size,
        random_state=42,
        stratify=age_sur['Survived']
    )
    return train_data.reset_index(drop=True), val_data.reset_index(drop=True)

def datatensor(data, scaler=None):
    ages = data['Age'].values.reshape(-1, 1)
    survived = data['Survived'].values
    if scaler is None:
        scaler = MinMaxScaler()
        ages_scaled = scaler.fit_transform(ages).flatten()
    else:
        ages_scaled = scaler.transform(ages).flatten()
    ages_tensor = torch.tensor(ages_scaled, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    survived_tensor = torch.tensor(survived, dtype=torch.float32)
    return ages_tensor, survived_tensor, scaler, data['Age'].values.copy()

class ConvGroupModel(nn.Module):
    def __init__(self, num_groups, kernel_size=5, hidden_channels=16):
        super().__init__()
        self.num_groups = num_groups
        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        self.conv2 = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=num_groups,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.relu(self.conv1(x))
        weights = self.conv2(x)
        weights = torch.softmax(weights, dim=2)
        return weights

def train_model(age_tensor, survived_tensor, num_groups, epochs=3000, lr=0.001,
                         balance_weight=0.1, patience=150):
    model = ConvGroupModel(num_groups=num_groups)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    try:
        scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=80, factor=0.5, verbose=False)
    except TypeError:
        scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=80, factor=0.5)
    best_corr = -1
    best_weights = None
    early_stop_counter = 0
    train_history = {
        'correlation': [],
        'loss': [],
        'lr': []
    }
    for epoch in range(epochs):
        model.train()
        group_weights = model(age_tensor).squeeze(0)
        group_survival = []
        group_sizes = []
         
        group_survival_tensor = torch.stack(group_survival)
        group_sizes_tensor = torch.stack(group_sizes)
        group_survival_np = group_survival_tensor.detach().numpy()
        group_indices = np.arange(num_groups)
        corr, _ = pearsonr(group_indices, group_survival_np)
        corr = abs(corr)
        corr_loss = -corr
        avg_size = group_sizes_tensor.mean()
        balance_loss = torch.mean(torch.abs(group_sizes_tensor - avg_size) / (avg_size + 1e-8))
        total_loss = corr_loss + balance_weight * balance_loss
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step(total_loss)
        if corr > best_corr:
            best_corr = corr
            best_weights = group_weights.detach().clone().numpy()
            early_stop_counter = 0
        else:
            early_stop_counter += 1
        train_history['correlation'].append(corr)
        train_history['loss'].append(total_loss.item())
        train_history['lr'].append(optimizer.param_groups[0]['lr'])
        if early_stop_counter >= patience:
            print(f"早停于第{epoch + 1}轮，最佳相关度: {best_corr:.4f}")
            break
        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1:4d} | 相关度: {corr:.4f} | 损失: {total_loss.item():.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    return model, best_weights, best_corr, train_history

def get_group_result(data, original_ages, group_weights):
    num_groups = group_weights.shape[0]
    sample_groups = np.argmax(group_weights, axis=0)
    data_copy = data.copy()
    data_copy['group'] = sample_groups
    unique_groups = np.unique(sample_groups)
    if len(unique_groups) < num_groups:
        missing_groups = set(range(num_groups)) - set(unique_groups)
        print(f"警告: 存在空组 {list(missing_groups)}，进行重分配")
        for missing_group in missing_groups:
            for idx in range(len(sample_groups)):
                weights = group_weights[:, idx]
                sorted_indices = np.argsort(weights)[::-1]
                if sorted_indices[0] != missing_group and sorted_indices[1] == missing_group:
                    sample_groups[idx] = missing_group
                    break
        data_copy['group'] = sample_groups
    group_stats = data_copy.groupby('group', observed=False).agg(
        年龄范围=('Age', lambda x: f"{x.min():.1f}-{x.max():.1f}"),
        样本数=('Age', 'count'),
        平均生还率=('Survived', 'mean')
    ).reset_index().sort_values('group')
    group_stats['group'] = np.arange(len(group_stats))
    return group_stats, sample_groups

def optimize_groups(num_groups, max_iter=100, tolerance=1e-4):
    df = pd.read_csv('D:\\titanic\\titanic\\train.csv')
    age_sur = df[['Age', 'Survived']].dropna(how='any')
    age_sur = age_sur.sort_values('Age').reset_index(drop=True)
    age_min, age_max = age_sur['Age'].min(), age_sur['Age'].max()
    boundaries = np.linspace(age_min, age_max, num_groups + 1)
    best_corr = -1
    best_groups = None
    best_boundaries = boundaries.copy()
    for _ in range(max_iter):
        age_sur_copy = age_sur.copy()
        age_sur_copy['group'] = pd.cut(
            age_sur_copy['Age'],
            bins=boundaries,
            labels=np.arange(num_groups),
            include_lowest=True,
            ordered=True
        )
        group_survival = age_sur_copy.groupby('group', observed=False)['Survived'].mean()
        all_groups = pd.Series(index=np.arange(num_groups), name='Survived')
        group_survival = group_survival.reindex(all_groups.index, fill_value=0).values
        corr, _ = pearsonr(np.arange(num_groups), group_survival)
        corr = abs(corr)
        if corr > best_corr:
            best_corr = corr
            best_groups = age_sur_copy['group'].copy()
            best_boundaries = boundaries.copy()
        else:
            if num_groups > 1:
                adjust_idx = np.random.choice(range(1, num_groups), size=1)[0]
                boundaries[adjust_idx] += np.random.normal(0, 0.5)
                boundaries = np.sort(boundaries)
        if best_corr > 1 - tolerance:
            break
    final_groups = age_sur.copy()
    final_groups['group'] = best_groups
    group_stats = final_groups.groupby('group', observed=False).agg(
        年龄范围=('Age', lambda x: f"{x.min():.1f}-{x.max():.1f}" if len(x) > 0 else "无数据"),
        样本数=('Age', 'count'),
        平均生还率=('Survived', 'mean')
    ).reindex(np.arange(num_groups)).fillna(0).reset_index()
    return group_stats, best_corr

def plot_training_history(history):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
    ax1.plot(history['correlation'])
    ax1.set_title('训练相关度历史')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('相关度')
    ax1.grid(True)
    ax2.plot(history['loss'])
    ax2.set_title('训练损失历史')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('损失')
    ax2.grid(True)
    ax3.plot(history['lr'])
    ax3.set_title('学习率历史')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('学习率')
    ax3.grid(True)
    plt.tight_layout()
    plt.show()

def plot_weight_distribution(original_ages, group_weights, title):
    plt.figure(figsize=(12, 6))
    sorted_age_idx = np.argsort(original_ages)
    for i in range(min(group_weights.shape[0], 5)):
        plt.plot(original_ages[sorted_age_idx], group_weights[i][sorted_age_idx],
                 label=f'组{i + 1}', linewidth=2)
    plt.title(title)
    plt.xlabel('年龄（岁）')
    plt.ylabel('权重值')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    print("开始传统分组优化...")
    NUM_GROUPS = 5
    group_stats, max_corr = optimize_groups(num_groups=NUM_GROUPS)
    plt.figure(figsize=(10, 6))
    plt.scatter(group_stats['group'], group_stats['平均生还率'], color='blue', s=100)
    if len(group_stats) > 1:
        slope, intercept = np.polyfit(group_stats['group'], group_stats['平均生还率'], 1)
        plt.plot(group_stats['group'], slope * group_stats['group'] + intercept, 'r--', alpha=0.8)
    plt.xlabel('组序号')
    plt.ylabel('平均生还率')
    plt.title(f'传统分组：生还率与组序号（相关度：{max_corr:.4f}）')
    plt.xticks(group_stats['group'])
    plt.grid(True)
    plt.show()
    print("传统分组详情：")
    print(group_stats[['group', '年龄范围', '样本数', '平均生还率']])
    print("\n开始改进的卷积分组模型...")
    train_data, val_data = load_and_split_data(test_size=0.2)
    print(f"训练集样本数: {len(train_data)}")
    print(f"验证集样本数: {len(val_data)}")
    train_ages_tensor, train_survived_tensor, scaler, train_original_ages = datatensor(train_data)
    val_ages_tensor, val_survived_tensor, _, val_original_ages = datatensor(val_data, scaler=scaler)
    group_options = [3, 5, 7]
    best_overall_corr = -1
    best_model = None
    best_num_groups = None
    best_train_stats = None
    best_val_stats = None
    best_train_weights = None
    for num_groups in group_options:
        print(f"\n尝试 {num_groups} 个分组...")
        model, train_group_weights, train_corr, history = train_model(
            age_tensor=train_ages_tensor,
            survived_tensor=train_survived_tensor,
            num_groups=num_groups,
            epochs=3000,
            lr=0.001,
            balance_weight=0.1,
            patience=150
        )
        plot_training_history(history)
        train_group_stats, _ = get_group_result(train_data, train_original_ages, train_group_weights)
        with torch.no_grad():
            val_group_weights = model(val_ages_tensor).squeeze(0).detach().numpy()
        val_group_stats, _ = get_group_result(val_data, val_original_ages, val_group_weights)
        if len(val_group_stats) > 1:
            val_corr, _ = pearsonr(val_group_stats['group'], val_group_stats['平均生还率'])
            val_corr = abs(val_corr)
        else:
            val_corr = 0.0
        print(f"{num_groups}个分组 - 训练集相关度: {train_corr:.4f}, 验证集相关度: {val_corr:.4f}")
        if val_corr > best_overall_corr:
            best_overall_corr = val_corr
            best_model = model
            best_num_groups = num_groups
            best_train_stats = train_group_stats
            best_val_stats = val_group_stats
            best_train_weights = train_group_weights
    print(f"\n最佳分组数: {best_num_groups}, 验证集相关度: {best_overall_corr:.4f}")
    plot_weight_distribution(
        train_original_ages,
        best_train_weights,
        f'最佳模型权重分布 ({best_num_groups}个分组)'
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.scatter(best_train_stats['group'], best_train_stats['平均生还率'], color='blue', s=100)
    if len(best_train_stats) > 1:
        slope1, intercept1 = np.polyfit(best_train_stats['group'], best_train_stats['平均生还率'], 1)
        ax1.plot(best_train_stats['group'], slope1 * best_train_stats['group'] + intercept1, 'r--')
    train_corr_final, _ = pearsonr(best_train_stats['group'], best_train_stats['平均生还率'])
    ax1.set_title(f'训练集：生还率与组序号（相关度：{abs(train_corr_final):.4f}）')
    ax1.set_xlabel('组序号')
    ax1.set_ylabel('平均生还率')
    ax1.set_xticks(np.arange(len(best_train_stats)))
    ax1.grid(True)
    ax2.scatter(best_val_stats['group'], best_val_stats['平均生还率'], color='green', s=100)
    if len(best_val_stats) > 1:
        slope2, intercept2 = np.polyfit(best_val_stats['group'], best_val_stats['平均生还率'], 1)
        ax2.plot(best_val_stats['group'], slope2 * best_val_stats['group'] + intercept2, 'r--')
    ax2.set_title(f'验证集：生还率与组序号（相关度：{best_overall_corr:.4f}）')
    ax2.set_xlabel('组序号')
    ax2.set_xticks(np.arange(len(best_val_stats)))
    ax2.grid(True)
    plt.tight_layout()
    plt.show()
    print("\n最佳训练集分组详情：")
    print(best_train_stats[['group', '年龄范围', '样本数', '平均生还率']])
    print("\n最佳验证集分组详情：")
    print(best_val_stats[['group', '年龄范围', '样本数', '平均生还率']])
    print(f"\n方法对比：")
    print(f"传统分组方法相关度: {max_corr:.4f}")
    print(f"卷积分组方法相关度: {best_overall_corr:.4f}")
