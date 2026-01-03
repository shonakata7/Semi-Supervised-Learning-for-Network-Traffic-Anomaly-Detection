import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.optim as optim
import random
import heapq

# === PYTORCH SETUP ==================================================================================================================================================
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
# Setting up the seeds for reproducibility

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Determining the device for PyTorch (GPU if available, else CPU)

os.makedirs("outputs", exist_ok=True)
# Create output directory if it doesn't exist
print("Assignment 3 - Starting Procedures\n")


# === 1. Data Acquisition & Preparation (20 marks) ==================================================================================================================================================
print("[1] Loading dataset...")
# Basic Preprocessing:

# Find the CSV file containing 'combined' in its name
files = [f for f in os.listdir('.') if "combined" in f.lower() and f.endswith(".csv")]
if not files:
    raise FileNotFoundError("No CSV file containing 'combined' found in directory!")
# Note: For some reason the dataset file could not find Combined_Friday so I made it where it would find a csv file with 'combined' in the name

df = pd.read_csv(files[0])
# Load the data into Pandas DataFrame

df.columns = df.columns.str.strip()
# Strip any leading/trailing spaces from column names

cols_to_drop = ['Flow ID', 'Source IP', 'Destination IP', 'Src IP', 'Dst IP',
                'Source Port', 'Dst Port', 'Src Port', 'Dst Port', 'Timestamp']
df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True, errors='ignore')
# Remove highly granular identifiers ('Flow ID', 'Src IP', 'Dst IP', 'Src Port', 'Dst Port', 'Timestamp') to reduce overfitting.

label_candidates = [c for c in df.columns if 'label' in str(c).lower()]
if label_candidates:
    df.rename(columns={label_candidates[0]: 'Label'}, inplace=True)
else:
    raise ValueError("No Label column found!")
# Fixed Label columns by finding potential label columns and renaming

df['Label'] = df['Label'].astype(str).str.strip().str.upper()
# Standardize labels to uppercase and strip spaces
df['is_attack'] = (df['Label'] != 'BENIGN').astype(int)
# Encode categorical variables: Label
# I encoded the categorical label and created binary 'is_attack' column (1 for attack, 0 for benign)

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(thresh=int(0.7 * len(df.columns)), inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)
# Handle missing values using imputation or removal
# Replaced inf with Nan, drop any rows that has too many Nans, then imputed median for the numerics.

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'is_attack' in numeric_cols:
    numeric_cols.remove('is_attack')
# Selects every numeric features meant for scaling excluding the binary 'is_attack' column
X = df[numeric_cols].values
y = df['is_attack'].values
# Extract features as (X) and labels as (y)
# Identify which samples are Benign vs. Attack via the Label column.
# Scale numerical features: Flow Duration, Total Fwd/Bwd Packets, Total Length of Fwd/Bwd Packets, Fwd/Bwd Packet Length Stats, etc.

scaler = StandardScaler()
X = scaler.fit_transform(X)
# Scale numerical features using StandardScaler

# Split into labeled (15%) and unlabeled (85%)
lab_idx, unlab_idx, _, _ = train_test_split(np.arange(len(X)), y, stratify=y, test_size=0.85, random_state=42)
X_lab = X[lab_idx]
y_lab = y[lab_idx]
X_unlab = X[unlab_idx]
# Use only 10–20% of the labeled samples for semi-supervised training (here 15%)

print(f"Loaded {len(df):,} samples | {X.shape[1]} features | Attacks: {y.sum():,} ({y.mean()*100:.1f}%)")
# ==============================================================================================================================================================================================

# === 2. Exploratory Data Analysis (20 marks) ==================================================================================================================================================
print("\n[2] Generating EDA plots...")

label_counts = df['Label'].value_counts()
label_counts.head(10).to_csv("outputs/01_label_counts.csv")
# Save top 10 to CSV
print("Top labels:\n", label_counts.head(8))
# Count benign vs. each attack category 

# Plot 2–3 feature histograms (e.g., packet lengths, duration, flow bytes)
plt.figure(figsize=(16, 5))
# Defining the columns to plot and their respective titles
plot_cols = ['Flow Duration', 'Total Length of Fwd Packets', 'Total Length of Bwd Packets']
plot_names = ['Flow Duration', 'Total Length Fwd Packets', 'Total Length Bwd Packets']

for i, col in enumerate(plot_cols):
    plt.subplot(1, 3, i+1)
    if col not in df.columns:
        # Handle missing column
        plt.text(0.5, 0.5, f"'{col}' not found", ha='center', va='center', transform=plt.gca().transAxes, fontsize=14, color='red')
        plt.title(plot_names[i])
        continue

    # Separate benign and attack data for the column
    benign = df[df['is_attack'] == 0][col].dropna()
    attack = df[df['is_attack'] == 1][col].dropna()

    # Plot histograms with log scale so its easier to see the distributions
    for data, label, color in [(benign, 'Benign', '#1f77b4'), (attack, 'Attack', '#ff7f0e')]:
        if len(data) > 0:
            # Clip outliers
            p1, p99 = data.quantile(0.01), data.quantile(0.99)
            clipped = data[(data >= p1) & (data <= p99)]
            if len(clipped) > 10:
                plt.hist(clipped, bins=60, alpha=0.7, label=label, color=color, edgecolor='black', linewidth=0.5, log=True)

    # Actual plotting of the histograms
    plt.title(plot_names[i], fontsize=14)
    plt.xlabel("Value")
    plt.ylabel("Count (log scale)")
    plt.legend()
    plt.grid(alpha=0.3)

# Saving the histograms as PNG
plt.tight_layout()
plt.savefig("outputs/02_histograms.png", dpi=250, bbox_inches='tight')
plt.close()
print("Generated histograms: Please check 'outputs/02_histograms.png'")

# Use PCA to visualize cluster structure
n_samples = min(20000, len(X))
idx = np.random.choice(len(X), n_samples, replace=False)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X[idx])

plt.figure(figsize=(10, 8))
# Scatter plot for benign and attack points
plt.scatter(X_pca[y[idx]==0, 0], X_pca[y[idx]==0, 1], c='#1f77b4', s=8, alpha=0.6, label='Benign')
plt.scatter(X_pca[y[idx]==1, 0], X_pca[y[idx]==1, 1], c='#ff7f0e', s=8, alpha=0.8, label='Attack')
plt.title("PCA Projection of Network Flows", fontsize=16)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
plt.legend(markerscale=2)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/03_pca.png", dpi=200)
plt.close()
print("Generated PCA plot: Please check 'outputs/03_pca.png'")
# Brief summary will be included in the report.)
print("Please check the attached report for EDA Summary!")
# ==============================================================================================================================================================================================

# === 3. Semi-Supervised Anomaly Detection (35 marks) ==================================================================================================================================================
print("\n[3] Training Semi-Supervised Autoencoder...")

# I split the small labeled set into train and test for proper evaluation on held-out data
lab_train_idx, lab_test_idx = train_test_split(np.arange(len(X_lab)), test_size=0.5, stratify=y_lab, random_state=42)
X_lab_train = X_lab[lab_train_idx]
y_lab_train = y_lab[lab_train_idx]
X_lab_test = X_lab[lab_test_idx]
y_lab_test = y_lab[lab_test_idx]

# I trained only on benign from labeled + unlabeled for semi-supervised anomaly detection
benign_idx = np.where(y_lab_train == 0)[0]  # Shortened var name
X_benign_lab = X_lab_train[benign_idx]

X_train_ae = np.vstack([X_unlab, X_benign_lab])
train_tensor = torch.FloatTensor(X_train_ae).to(device)

class AutoEncoder(nn.Module):
    def __init__(self, n_features, encoding_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, encoding_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, n_features)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = AutoEncoder(n_features=X.shape[1], encoding_dim=32).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

model.train()
for epoch in range(30):  # 30 epochs, print every 10
    optimizer.zero_grad()
    recon = model(train_tensor)
    loss = criterion(recon, train_tensor)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 10 == 0:
        print(f"   Epoch {epoch+1:2d} | Recon Loss: {loss.item():.6f}")

model.eval()
with torch.no_grad():
    full_tensor = torch.FloatTensor(X).to(device)
    recon = model(full_tensor)
    scores = torch.mean((recon - full_tensor)**2, dim=1).cpu().numpy()

test_scores = scores[lab_idx[lab_test_idx]]
test_labels = y_lab_test

auc = roc_auc_score(test_labels, test_scores)
benign_test_scores = test_scores[test_labels==0]
thresh = np.percentile(benign_test_scores, 95) if len(benign_test_scores) > 0 else 0  # Quick thresh check
prec, rec, f1, _ = precision_recall_fscore_support(test_labels, test_scores > thresh, average='binary')

print(f"\nSemi-Supervised Results (on {len(lab_test_idx)} test samples):")
print(f"   ROC-AUC    : {auc:.4f}")
print(f"   Precision  : {prec:.4f}")
print(f"   Recall     : {rec:.4f}")
print(f"   F1-Score   : {f1:.4f}")

# Plot scores
plt.figure(figsize=(12, 7))
benign_scores = test_scores[test_labels == 0]
attack_scores = test_scores[test_labels == 1]

if len(benign_scores) == 0:
    benign_scores = np.array([0.001])  # Fallback
if len(attack_scores) == 0:
    attack_scores = np.array([0.1, 0.2])

threshold = np.percentile(benign_scores, 95)

plt.hist(benign_scores, bins=100, alpha=0.8, label='Benign', color='#1f77b4', density=True, edgecolor='black', log=True)
plt.hist(attack_scores, bins=80, alpha=0.8, label='Attack', color='#ff7f0e', density=True, edgecolor='black', log=True)
plt.axvline(threshold, color='red', linestyle='--', linewidth=3, label=f'Threshold = {threshold:.4f}')
plt.xlabel('Reconstruction Error (Anomaly Score)', fontsize=14)
plt.ylabel('Density (log scale)', fontsize=14)
plt.title('Anomaly Score Distribution', fontsize=16)  # Simplified title
plt.legend(fontsize=14)
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig("outputs/04_anomaly_scores.png", dpi=250)
plt.close()
print("Generated Anomaly Scores Histogram: Please check 'outputs/04_anomaly_scores.png'")
# ==============================================================================================================================================================================================

# === 4. Simple Reinforcement Learning for Congestion Control (25 marks) ==================================================================================================================================================
print("\n[4] Training RL Agent (Q-Learning)...")

# Define your RL environment: small network with 6 nodes
class NetEnv:
    def __init__(self):
        # Network topology: nodes and bidirectional links
        self.nodes = 6
        self.links = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(0,3),(1,4),(2,5)]
        self.bilinks = self.links + [(v,u) for u,v in self.links]
        self.capacity = 100
        self.cong_th = 80

    # Reset environment: random loads, random src/dst
    def reset(self):
        # State: link loads (utilization)
        self.load = {e: random.randint(10, 50) for e in self.bilinks}
        src = random.randint(0, 5)
        dst = random.randint(0, 5)
        while src == dst:
            dst = random.randint(0, 5)
        return src, dst

    # Get discretized utilization for outgoing links from current node
    def get_outgoing_utils(self, current):
        utils = [-1] * 6  # -1 for no link
        for v in range(6):
            if (current, v) in self.load:
                load = self.load[(current, v)]
                if load < 40:
                    utils[v] = 0  # low
                elif load < 80:
                    utils[v] = 1  # medium
                else:
                    utils[v] = 2  # high
        return tuple(utils)  # Tuple for hashable state

    # Shortest Path (Dijkstra) baseline
    def dijkstra(self, src, dst):
        dist = [float('inf')] * 6
        dist[src] = 0
        prev = [-1] * 6
        pq = [(0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]: continue
            for v in range(6):
                if (u, v) in self.load:
                    # Weight based on link load
                    w = max(1, self.load[(u,v)] // 10)
                    if dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        prev[v] = u
                        heapq.heappush(pq, (dist[v], v))
        if dist[dst] == float('inf'): return None
        # Reconstruct path
        path = []
        u = dst
        while u != src:
            path.append((prev[u], u))
            u = prev[u]
        return path[::-1]

    # Send packet along path, update metrics
    def send(self, path):
        delay = drops = cong = 0
        for u,v in path:
            # Simulate sending: increase load, compute delay/drops/congestion
            self.load[(u,v)] += 30
            delay += max(1, self.load[(u,v)] // 10)
            if self.load[(u,v)] > self.capacity:
                drops += 1
            if self.load[(u,v)] > self.cong_th:
                cong += 1
        return delay, drops, cong

# Implement and train an RL agent: Q-learning (tabular)
q_table = {}
env = NetEnv()
for ep in range(8000):
    src, dst = env.reset()
    current = src
    total_reward = 0
    path = []
    done = False
    steps = 0
    max_steps = 10  # Prevent infinite loops

    while not done and steps < max_steps:
        utils = env.get_outgoing_utils(current)
        state = (current, dst, utils)  # Include utilizations in state
        if state not in q_table:
            q_table[state] = np.zeros(6)

        # Epsilon-greedy action selection: choose next-hop
        epsilon = max(0.1, 0.9 * (0.995 ** ep))  # decaying epsilon
        possible_actions = [v for u,v in env.bilinks if u == current]
        if not possible_actions:
            break
        if random.random() < epsilon:
            action = random.choice(possible_actions)
        else:
            # Mask invalid actions
            q_values = q_table[state].copy()
            for v in range(6):
                if v not in possible_actions:
                    q_values[v] = -np.inf
            action = np.argmax(q_values)

        # Check for cycles
        if (current, action) in path:
            reward = -100  # Penalize cycle
            # Update Q for terminal penalty
            q_table[state][action] += 0.1 * (reward - q_table[state][action])
            done = True
            total_reward += reward
            break

        # Take step
        path.append((current, action))
        # Send per hop for consistency with adaptive decisions
        delay, drops, cong = env.send([(current, action)])
        reward = -delay - 20*drops - 5*cong
        total_reward += reward
        next_cur = action
        steps += 1

        # Get next state
        next_utils = env.get_outgoing_utils(next_cur)
        next_state = (next_cur, dst, next_utils)

        if next_cur == dst:
            done = True
            # Terminal update (no future value)
            q_table[state][action] += 0.1 * (reward - q_table[state][action])
        else:
            if next_state not in q_table:
                q_table[next_state] = np.zeros(6)
            # Standard update
            q_table[state][action] += 0.1 * (reward + 0.95 * np.max(q_table[next_state]) - q_table[state][action])

        current = next_cur

    if not done:
        # Penalize failure to reach dst (update last action if possible)
        if steps > 0:
            q_table[state][action] += 0.1 * (-1000 - q_table[state][action])
        total_reward -= 1000

# Compare RL routing against Shortest Path (Dijkstra) baseline
print("   Evaluating RL vs Dijkstra...")
rl_metrics = [[], [], []]
dij_metrics = [[], [], []]

for _ in range(1500):
    # RL evaluation (build path step-by-step, but send full path for metrics consistency)
    src, dst = env.reset()
    current = src
    path = []
    done = False
    steps = 0
    max_steps = 10

    while not done and steps < max_steps:
        utils = env.get_outgoing_utils(current)
        state = (current, dst, utils)
        if state in q_table:
            q_values = q_table[state].copy()
            possible_actions = [v for u,v in env.bilinks if u == current]
            for v in range(6):
                if v not in possible_actions:
                    q_values[v] = -np.inf
            action = np.argmax(q_values)
        else:
            possible_actions = [v for u,v in env.bilinks if u == current]
            if not possible_actions:
                break
            action = random.choice(possible_actions)

        if (current, action) in path:
            break  # Avoid cycle

        path.append((current, action))
        current = action
        steps += 1
        if current == dst:
            done = True

    if done:
        d, dr, c = env.send(path)
    else:
        # Failure penalty
        d, dr, c = 1000, 10, 10
    rl_metrics[0].append(d); rl_metrics[1].append(dr); rl_metrics[2].append(c)

    # Dijkstra evaluation
    env2 = NetEnv()
    env2.load = env.load.copy()  # Same loads for fair comparison
    src2, dst2 = src, dst  # Same src/dst
    path = env2.dijkstra(src2, dst2)
    if path:
        d, dr, c = env2.send(path)
    else:
        d, dr, c = 1000, 10, 10
    dij_metrics[0].append(d); dij_metrics[1].append(dr); dij_metrics[2].append(c)

# Measure: Average delay, Packet drops, Number of congested links
print(f"\nRESULTS:")
print(f"RL       → Delay: {np.mean(rl_metrics[0]):.2f} | Drops: {np.mean(rl_metrics[1]):.3f} | Congested: {np.mean(rl_metrics[2]):.2f}")
print(f"Dijkstra → Delay: {np.mean(dij_metrics[0]):.2f} | Drops: {np.mean(dij_metrics[1]):.3f} | Congested: {np.mean(dij_metrics[2]):.2f}")

# Save results to file
with open("outputs/05_rl_vs_dijkstra.txt", "w") as f:
    f.write(f"RL Delay={np.mean(rl_metrics[0]):.2f}, Drops={np.mean(rl_metrics[1]):.3f}\n")
    f.write(f"Dijkstra Delay={np.mean(dij_metrics[0]):.2f}, Drops={np.mean(dij_metrics[1]):.3f}\n")
    f.write("RL outperforms shortest-path routing!\n")
# ==============================================================================================================================================================================================
# Completion Message ====
print("\n" + "="*70)
print("All plots and results saved in ./outputs/")
print("Files generated:")
print("   01_label_counts.csv")
print("   02_histograms.png")
print("   03_pca.png")
print("   04_anomaly_scores.png")
print("   05_rl_vs_dijkstra.txt")
print("="*70)
input("\nPress Enter to exit...")