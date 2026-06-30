import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import pickle

# hypers 
TRAIN_DATASET_PATH = "/media/jbhayet/Data/datasets/croco-experiments/train_dataset_cartpole.npz"
VAL_DATASET_PATH = "/media/jbhayet/Data/datasets/croco-experiments/val_dataset_cartpole.npz"
N_EPOCHS = 1000
BATCH_SIZE = 256
LR = 3e-3
LAMBDA_REG = 0.1
RHO = 0.95
EVAL_EVERY = 10
WEIGHT_DECAY = 1e-4

class CartpoleEncoder(nn.Module):
    def __init__(self, latent_dim=4, img_channels=4):
        super().__init__()
        
        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(img_channels, 32, 4, stride=2),  # 64->31
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=2),            # 31->14
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 4, stride=2),           # 14->6
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, 4, stride=2),          # 6->2
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        
        # Projection head
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, latent_dim)
        )
    
    def forward(self, x):
        features = self.cnn(x)
        return self.projector(features)

def alignment_loss(h_z, h_z_prime):
    """
    L_inv = E[||h(z') - h(z)||^2]
    Minimizing distance = maximizing correlation
    """
    return torch.mean(torch.sum((h_z_prime - h_z)**2, dim=-1))

class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 128, device=self.t.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()

def evaluate_identifiability(encoder, dataset_train, dataset_val, batch_size=256):
    encoder.eval()
    device = next(encoder.parameters()).device

    # sample 10000 elements from dataset_train 
    idx = np.random.choice(len(dataset_train['observations']), size=10000, replace=False)
    obs_train = torch.FloatTensor(dataset_train['observations'][idx]).to(device)
    # latents are stored as num_frames normalized states of 4D each (one per rendered frame).
    # Use only the first state — aligned with the first channel of x.
    latents_train = dataset_train['latents'][idx, :4]

    obs_val = torch.FloatTensor(dataset_val['observations']).to(device)
    latents_val = dataset_val['latents'][:, :4]
    
    # Get all embeddings
    embeddings_train, embeddings_val = [], []
    with torch.no_grad():
        for i in range(0, len(obs_train), batch_size):
            batch = obs_train[i:i+batch_size]
            h = encoder(batch)
            embeddings_train.append(h.cpu().numpy())
        for i in range(0, len(obs_val), batch_size):
            batch = obs_val[i:i+batch_size]
            h = encoder(batch)
            embeddings_val.append(h.cpu().numpy())
    
    embeddings_train = np.concatenate(embeddings_train, axis=0)
    embeddings_val = np.concatenate(embeddings_val, axis=0)
    
    # Fit linear regression h -> z and z -> h
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    
    # R²(h -> z): can we linearly recover true latents?
    reg_hz = LinearRegression().fit(embeddings_train, latents_train)
    z_pred = reg_hz.predict(embeddings_val)
    r2_hz = r2_score(latents_val, z_pred, multioutput='uniform_average')
    
    # R²(z -> h): can we linearly predict embeddings from latents?
    reg_zh = LinearRegression().fit(latents_train, embeddings_train)
    h_pred = reg_zh.predict(latents_val)
    r2_zh = r2_score(embeddings_val, h_pred, multioutput='uniform_average')
    
    # Per-dimension R² to see which latents are recovered
    r2_per_dim = r2_score(
        latents_val, z_pred, multioutput='raw_values'
    )
    
    print(f"R²(h->z): {r2_hz:.4f} | R²(z->h): {r2_zh:.4f}")
    print(f"Per-dim R²: x={r2_per_dim[0]:.3f}, "
          f"ẋ={r2_per_dim[1]:.3f}, "
          f"θ={r2_per_dim[2]:.3f}, "
          f"θ̇={r2_per_dim[3]:.3f}")
    
    return r2_hz

def main(
    encoder,
    train_dataset_path,
    val_dataset_path,
    n_epochs=100,
    batch_size=256,
    lr=3e-3,
    lambda_reg=1e-3,
    rho=0.95,
    eval_every=10,
    weight_decay=1e-4
):
    # set device 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Using device: {device}")

    # move encoder and sigreg to device
    encoder = encoder.to(device)
    sigreg = SIGReg().to(device)
    optimizer = torch.optim.AdamW(
        encoder.parameters(), 
        lr=lr, 
        weight_decay=weight_decay
    )
    
    # Cosine annealing as in paper
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=n_epochs
    )
    
    # Prepare data
    print(f"[TRAIN] Loading dataset from {train_dataset_path}")
    dataset_train = np.load(train_dataset_path)
    obs_train = torch.FloatTensor(dataset_train['observations'])
    obs_prime_train = torch.FloatTensor(dataset_train['observations_prime'])

    print(f"[TRAIN] Loading validation dataset from {val_dataset_path}")
    dataset_val = np.load(val_dataset_path)
    
    dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(obs_train, obs_prime_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=True,
    )
    print(f"[TRAIN] Train dataset loaded with {len(dataloader)} batches")
    print(f"[TRAIN] Training for {n_epochs} epochs")
    metrics_history = []
    best_r2 = 0.0
    
    for epoch in tqdm(range(n_epochs), desc="Training"):
        encoder.train()
        epoch_metrics = {
            'total_loss': [], 
            'align_loss': [], 
            'sig_loss': []
        }
        
        for batch_obs, batch_obs_prime in dataloader:
            batch_obs = batch_obs.to(device)
            batch_obs_prime = batch_obs_prime.to(device)
            
            # Forward pass
            h_z = encoder(batch_obs)
            h_z_prime = encoder(batch_obs_prime)
            
            # Compute loss
            l_inv = alignment_loss(h_z, h_z_prime)
            l_sig = sigreg(h_z)
            loss = lambda_reg * l_sig + (1 - lambda_reg) * l_inv
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_metrics['total_loss'].append(loss.item())
            epoch_metrics['align_loss'].append(l_inv.item())
            epoch_metrics['sig_loss'].append(l_sig.item())
        
        scheduler.step()
        
        # Evaluation
        if epoch % eval_every == 0:
            r2 = evaluate_identifiability(
                encoder, dataset_train, dataset_val, batch_size
            )
            tqdm.write(f"Epoch {epoch} | "
                  f"Loss: {np.mean(epoch_metrics['total_loss']):.4f} | "
                  f"Align: {np.mean(epoch_metrics['align_loss']):.4f} | "
                  f"SIGReg: {np.mean(epoch_metrics['sig_loss']):.4f} | "
                  f"R²: {r2:.4f}")
            metrics_history.append({
                'epoch': epoch,
                'r2': r2,
                **{k: np.mean(v) for k, v in epoch_metrics.items()}
            })
            # save model with best r2
            if r2 > best_r2:
                best_r2 = r2
                torch.save(encoder.state_dict(), f"logs/dqn/debug/best_encoder_{best_r2:.4f}.pt")
                print(f"[TRAIN] Best R²: {best_r2:.4f} saved to logs/dqn/debug/best_encoder_{best_r2:.4f}.pt")
            else:
                print(f"[TRAIN] Best R²: {best_r2:.4f} not improved")
    
    # save metrics history
    with open(f"logs/dqn/debug/metrics_history.pkl", "wb") as f:
        pickle.dump(metrics_history, f)
    print(f"[TRAIN] Metrics history saved to logs/dqn/debug/metrics_history.pkl")
    
    return metrics_history

if __name__ == "__main__":
    main(
        encoder=CartpoleEncoder(img_channels=2),
        train_dataset_path=TRAIN_DATASET_PATH,
        val_dataset_path=VAL_DATASET_PATH,
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        lambda_reg=LAMBDA_REG,
        rho=RHO,
        eval_every=EVAL_EVERY,
        weight_decay=WEIGHT_DECAY
    )
