
import os, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import time

DIM=38
N_BINS=512
BIN_LIMIT=8.0
T_MAX=1.00
D_MODEL=256
HEADS=4
LAYERS=4
DROPOUT=0.1
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
GRID=torch.linspace(-BIN_LIMIT, BIN_LIMIT, N_BINS, device=DEVICE)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim=dim
    def forward(self,t):
        half=self.dim//2
        freq=torch.exp(-math.log(10000.0)*torch.arange(half,device=t.device,dtype=t.dtype)/half)
        a=t[:,None]*freq[None,:]
        return torch.cat([torch.sin(a),torch.cos(a)],dim=-1)

class BaseTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(1,D_MODEL)
        self.pos=nn.Parameter(torch.randn(1,DIM,D_MODEL)*0.02)
        self.time=nn.Sequential(TimeEmbedding(D_MODEL),nn.Linear(D_MODEL,D_MODEL),nn.GELU(),nn.Linear(D_MODEL,D_MODEL))
        layer=nn.TransformerEncoderLayer(D_MODEL,HEADS,4*D_MODEL,DROPOUT,activation="gelu",batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,LAYERS)
        self.norm=nn.LayerNorm(D_MODEL)
    def forward(self,x,t):
        h=self.inp(x.unsqueeze(-1))+self.pos+self.time(t).unsqueeze(1)
        return self.norm(self.enc(h))

class Generator(nn.Module):
    """
    Five parameterizations of a nonnegative jump-intensity measure Q[i,bin].
    """
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        self.tr=BaseTransformer()
        if kind=="collective":
            self.group=nn.Linear(D_MODEL,D_MODEL)
            self.out=nn.Linear(D_MODEL,N_BINS)
            self.group_size=4
        elif kind=="multiscale":
            self.out=nn.Linear(D_MODEL,3*N_BINS)
        elif kind=="lowrank":
            self.rank=8
            self.coord=nn.Linear(D_MODEL,self.rank)
            self.dest=nn.Linear(D_MODEL,self.rank*N_BINS)
        elif kind=="hybrid":
            self.qout=nn.Linear(D_MODEL,N_BINS)
            self.vout=nn.Linear(D_MODEL,1)
        elif kind=="displacement":
            self.out=nn.Linear(D_MODEL,N_BINS)
        else:
            self.out=nn.Linear(D_MODEL,N_BINS)

    def forward(self,x,t):
        h=self.tr(x,t)
        if self.kind=="collective":
            # Group-context conditioning: each coordinate sees the pooled
            # representation of its fixed four-coordinate block.
            chunks=[]
            for start in range(0,DIM,self.group_size):
                g=h[:,start:start+self.group_size].mean(dim=1,keepdim=True)
                chunks.append(g.expand(-1,min(self.group_size,DIM-start),-1))
            gh=torch.cat(chunks,dim=1)
            return F.softplus(self.out(h+torch.tanh(self.group(gh))))+1e-8
        if self.kind=="multiscale":
            return F.softplus(self.out(h).view(x.shape[0],DIM,3,N_BINS))+1e-8
        if self.kind=="lowrank":
            a=F.softplus(self.coord(h))+1e-6              # [B,D,R]
            b=F.softplus(self.dest(h).view(x.shape[0],DIM,self.rank,N_BINS))+1e-6
            return (a.unsqueeze(-1)*b).sum(dim=2)+1e-8   # [B,D,K]
        if self.kind=="hybrid":
            q=F.softplus(self.qout(h))+1e-8
            v=self.vout(h).squeeze(-1)
            return q,v
        if self.kind=="displacement":
            return F.softplus(self.out(h))+1e-8
        return F.softplus(self.out(h))+1e-8

def conditional_target(x,z,t,eps):
    """
    Conditional jump intensity measure from the user's baseline construction.
    Returns Q[i,j] = lambda_i * J_i(y_j).
    """
    s=(1.0-t).clamp_min(1e-5)
    e=eps
    rate=F.relu(e*(e-z)-1.0)/s[:,None]
    grid=GRID.view(1,1,-1)
    mean=t[:,None,None]*z.unsqueeze(-1)
    ss=s[:,None,None]
    negk=F.relu(ss.square()-(grid-mean)*(grid-z.unsqueeze(-1)))
    logpdf=-0.5*((grid-mean)/ss).square()-torch.log(ss)-0.5*math.log(2*math.pi)
    lw=torch.where(negk>0,torch.log(negk.clamp_min(1e-30))+logpdf,torch.full_like(negk,-1e9))
    valid=(negk>0).any(-1,keepdim=True)
    fallback=-0.5*((grid-mean)/ss).square()
    lw=torch.where(valid,lw,fallback)
    J=torch.softmax(lw,dim=-1)
    return rate.unsqueeze(-1)*J

def target_for_kind(Q,x,kind):
    if kind!="multiscale": return Q
    # Exact marked-process decomposition: partition each coordinate's
    # destination intensity by displacement magnitude. Sum_m Q_m = Q.
    delta=(GRID.view(1,1,-1)-x.unsqueeze(-1)).abs()
    masks=torch.stack([delta<1.0,(delta>=1.0)&(delta<3.0),delta>=3.0],dim=2)
    return Q.unsqueeze(2)*masks.to(Q.dtype)

def generalized_kl(target,pred):
    # D(target||pred), with 0 log 0 terms interpreted as zero.
    return (pred-target*torch.log(pred.clamp_min(1e-10))).sum(dim=-1).mean()

def train(kind,data_path,save_dir,epochs=5000,batch_size=128,lr=1e-4,workers=0):
    os.makedirs(save_dir,exist_ok=True)
    data=np.load(data_path).astype(np.float32)
    assert data.ndim==2 and data.shape[1]==DIM, f"Expected [N,{DIM}], got {data.shape}"
    ds=TensorDataset(torch.from_numpy(data))
    loader=DataLoader(ds,batch_size=batch_size,shuffle=True,drop_last=True,num_workers=workers,pin_memory=(DEVICE=="cuda"))
    model=Generator(kind).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for ep in range(1,epochs+1):
        model.train(); sums=0.; n=0
        for (z,) in loader:
            z=z.to(DEVICE,non_blocking=True); B=z.shape[0]
            eps=torch.randn_like(z); t=torch.rand(B,device=DEVICE)*T_MAX
            x=t[:,None]*z+(1-t[:,None])*eps
            with torch.no_grad():
                Q=conditional_target(x,z,t,eps)
                target=target_for_kind(Q,x,kind)
            if kind=="hybrid":
                pred,v=model(x,t)
                # Flow-matching conditional velocity for x_t=t*z+(1-t)*eps:
                # dx_t/dt = z-eps. The network receives x,t only.
                vtarget=z-eps
                loss=generalized_kl(target,pred)+0.1*F.mse_loss(v,vtarget)
            else:
                pred=model(x,t)
                loss=generalized_kl(target,pred)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            sums+=loss.item(); n+=1
        sched.step()
        if ep%1==0 or ep==epochs:
            print(f"{kind} | epoch {ep:04d} | loss {sums/max(n,1):.6f}",flush=True)
        if ep % 10000 == 0 or ep == epochs:
            torch.save({"model":model.state_dict(),"kind":kind,"epoch":ep,
                        "config":{"dim":DIM,"n_bins":N_BINS,"bin_limit":BIN_LIMIT,"t_max":T_MAX}},
                       os.path.join(save_dir,"model.pt"))

@torch.no_grad()
def sample(kind,checkpoint,out_path,n_samples=10000,steps=500,batch_size=256,seed=1234):



    torch.manual_seed(seed)
    np.random.seed(seed)
    dt = T_MAX / steps
    start_time = time.time()

    log_interval = max(1, steps // 20)  # Approximately 5% intervals

    total_batches = (n_samples + batch_size - 1) // batch_size

    print("\n" + "=" * 65)
    print(f"STARTING SAMPLING: {kind.upper()}")
    print(f"Samples       : {n_samples}")
    print(f"Steps         : {steps}")
    print(f"Batch size    : {batch_size}")
    print(f"Total batches : {total_batches}")
    print("=" * 65, flush=True)

    ck = torch.load(checkpoint,map_location=DEVICE,weights_only=False)

    model = Generator(kind).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()

    all_final = []
    all_trajectory = []

    dt = T_MAX / steps

    # --------------------------------------------------------
    # MULTISCALE CONFIGURATION
    # --------------------------------------------------------

    scale_names = ["small", "medium", "large"]

    scale_counts = np.zeros(3, dtype=np.int64)
    scale_rate_sum = np.zeros(3, dtype=np.float64)

    # --------------------------------------------------------
    # COLLECTIVE CONFIGURATION
    # --------------------------------------------------------

    group_size = 4
    n_groups = (DIM + group_size - 1) // group_size

    collective_group_counts = np.zeros(n_groups, dtype=np.int64)
    collective_group_rates = np.zeros(n_groups, dtype=np.float64)

    # --------------------------------------------------------
    # HYBRID STATISTICS
    # --------------------------------------------------------

    hybrid_jump_count = 0
    hybrid_flow_updates = 0

    # ========================================================
    # SAMPLING BATCHES
    # ========================================================

    for start in range(0, n_samples, batch_size):

        B = min(batch_size, n_samples - start)

        # Initial Gaussian noise
        x = torch.randn(B, DIM, device=DEVICE)

        # Save x_0
        trajectory = [x.cpu().numpy().copy()]

        # ====================================================
        # TIME INTEGRATION
        # ====================================================

        for k in range(steps):

            tval = k * dt

            t = torch.full((B,),tval,device=DEVICE)

            # =================================================
            # 1. COLLECTIVE SAMPLING
            # =================================================

            if kind == "collective":

                # Coordinate-wise intensities conditioned
                # on group context.
                q = model(x, t)

                # q: [B, DIM, N_BINS]
                rates = q.sum(dim=-1)

                # Process each group independently.
                for g in range(n_groups):

                    g_start = g * group_size
                    g_end = min(g_start + group_size, DIM)

                    group_rates = rates[:, g_start:g_end]

                    # Total intensity of this group.
                    total_group_rate = group_rates.sum(dim=-1)

                    # Probability of at least one group event.
                    p_group = 1.0 - torch.exp(-total_group_rate * dt)

                    group_hit = (torch.rand_like(p_group) < p_group)

                    if not group_hit.any():
                        continue

                    rows = torch.where(group_hit)[0]

                    # Select the coordinate responsible
                    # for the group event.
                    selected_rates = group_rates[rows]

                    coord_probs = selected_rates / (selected_rates.sum(dim=-1,keepdim=True).clamp_min(1e-12))

                    local_coord = torch.multinomial(coord_probs,num_samples=1).squeeze(-1)

                    global_coord = g_start + local_coord

                    # Select the destination distribution
                    # for the selected coordinate.
                    selected_q = q[rows,global_coord,:]

                    dest_probs = selected_q / (selected_q.sum(dim=-1,keepdim=True).clamp_min(1e-12))

                    dest_idx = torch.multinomial(dest_probs,num_samples=1).squeeze(-1)

                    destination = GRID[dest_idx]

                    # Update only the selected coordinate.
                    x[rows, global_coord] = destination

                    # Statistics
                    collective_group_counts[g] += len(rows)

                    collective_group_rates[g] += (total_group_rate.sum().item())

            # =================================================
            # 2. MULTISCALE SAMPLING
            # =================================================

            elif kind == "multiscale":

                # q_scales: [B, DIM, 3, N_BINS]
                q_scales = model(x, t)

                # Displacement from current position
                # to every possible destination.
                delta = (GRID.view(1, 1, -1)- x.unsqueeze(-1)).abs()

                # Same scale definitions as training:
                #
                # Scale 0: |y-x| < 1
                # Scale 1: 1 <= |y-x| < 3
                # Scale 2: |y-x| >= 3

                masks = torch.stack([delta < 1.0,(delta >= 1.0) & (delta < 3.0),delta >= 3.0],dim=2)

                masks = masks.to(q_scales.dtype)

                # Enforce scale-specific destination support.
                q_scales = q_scales * masks

                # Rate for each coordinate and scale.
                #
                # scale_rates: [B, DIM, 3]
                scale_rates = q_scales.sum(dim=-1)

                # Total coordinate-wise rate.
                rates = scale_rates.sum(dim=-1)

                # Jump probability.
                p = (rates * dt).clamp(0.0, 0.25)

                hit = torch.rand_like(p) < p

                if hit.any():

                    rows, coords = torch.where(hit)

                    # Select a scale conditional on a jump.
                    selected_scale_rates = scale_rates[rows,coords,:]

                    scale_probs = (selected_scale_rates / selected_scale_rates.sum(dim=-1,keepdim=True).clamp_min(1e-12))

                    selected_scale = torch.multinomial(scale_probs,num_samples=1).squeeze(-1)

                    # Select destination from the selected scale.
                    selected_q = q_scales[rows,coords,selected_scale,:]

                    dest_probs = (selected_q / selected_q.sum(dim=-1,keepdim=True).clamp_min(1e-12))

                    dest_idx = torch.multinomial(dest_probs,num_samples=1).squeeze(-1)

                    destination = GRID[dest_idx]

                    # Update selected coordinates.
                    x[rows, coords] = destination

                    # Scale statistics.
                    for s in range(3):

                        count = (selected_scale == s).sum().item()

                        scale_counts[s] += count

                        scale_rate_sum[s] += (scale_rates[:, :, s].sum().item())

            # =================================================
            # 3. HYBRID FLOW + JUMP SAMPLING
            # =================================================

            elif kind == "hybrid":

                # Jointly predict jump intensity and velocity.
                q, v = model(x, t)

                # ---------------------------------------------
                # Continuous flow update
                # ---------------------------------------------

                x_flow = x + dt * v

                hybrid_flow_updates += B * DIM

                # ---------------------------------------------
                # Discrete jump process
                # ---------------------------------------------

                rates = q.sum(dim=-1)

                p = (rates * dt).clamp(0.0, 0.25)

                hit = torch.rand_like(p) < p

                # Start from continuous flow prediction.
                x_new = x_flow.clone()

                if hit.any():

                    rows, coords = torch.where(hit)

                    # Destination distribution.
                    selected_q = q[rows, coords, :]

                    dest_probs = (selected_q / selected_q.sum(dim=-1,keepdim=True).clamp_min(1e-12))

                    dest_idx = torch.multinomial(dest_probs,num_samples=1).squeeze(-1)

                    destination = GRID[dest_idx]

                    # Jump overrides the flow prediction
                    # for the selected coordinate.
                    x_new[rows, coords] = destination

                    hybrid_jump_count += len(rows)

                x = x_new

            # =================================================
            # 4. LOW-RANK SAMPLING
            # =================================================

            elif kind == "lowrank":

                q = model(x, t)

                rates = q.sum(dim=-1)

                p = (rates * dt).clamp(0.0, 0.25)

                hit = torch.rand_like(p) < p

                if hit.any():

                    probs = q / q.sum(dim=-1,keepdim=True).clamp_min(1e-12)

                    idx = torch.multinomial(probs.reshape(-1, N_BINS),num_samples=1).reshape(B, DIM)

                    destination = GRID[idx]

                    x = torch.where(hit,destination,x)

            # =================================================
            # 5. DISPLACEMENT SAMPLING
            # =================================================

            elif kind == "displacement":

                q = model(x, t)

                rates = q.sum(dim=-1)

                p = (rates * dt).clamp(0.0, 0.25)

                hit = torch.rand_like(p) < p

                if hit.any():

                    probs = q / q.sum(dim=-1,keepdim=True).clamp_min(1e-12)

                    idx = torch.multinomial(probs.reshape(-1, N_BINS),num_samples=1).reshape(B, DIM)

                    displacement = GRID[idx]

                    x = torch.where(hit,x + displacement,x)

            # =================================================
            # SAVE COMPLETE TRAJECTORY
            # =================================================

            trajectory.append(x.cpu().numpy().copy())
            
            if (k + 1) % log_interval == 0 or (k + 1) == steps:

                elapsed = time.time() - start_time

                step_percent = 100.0 * (k + 1) / steps

                batch_percent = 100.0 * (start + B) / n_samples

                steps_per_sec = (k + 1) / max(elapsed, 1e-8)

                eta = ((steps - k - 1) / max(steps_per_sec, 1e-8))

                print(f"[{kind.upper()}] "
                      f"Batch {start // batch_size + 1}/{total_batches} | "
                      f"Samples {start + B}/{n_samples} "
                      f"({batch_percent:.1f}%) | "
                      f"Step {k+1}/{steps} "
                      f"({step_percent:.1f}%) | "
                      f"Elapsed {elapsed/60:.2f} min | "
                      f"ETA {eta/60:.2f} min",
                      flush=True)

        # ----------------------------------------------------
        # END OF BATCH
        # ----------------------------------------------------

        trajectory = np.stack(trajectory,axis=0)

        all_trajectory.append(trajectory)

        all_final.append(trajectory[-1])

        print(f"{kind}: completed {min(start+B,n_samples)}/{n_samples}",flush=True)
        elapsed = time.time() - start_time

        print(f"[{kind.upper()}] "
              f"Batch {start // batch_size + 1}/{total_batches} completed | "
              f"Samples {start+B}/{n_samples} | "
              f"Total elapsed: {elapsed/60:.2f} min",
              flush=True)

    # ========================================================
    # COMBINE BATCHES
    # ========================================================

    # Shape: [steps+1, n_samples, DIM]
    trajectory_arr = np.concatenate(all_trajectory,axis=1)

    # Shape: [n_samples, DIM]
    final_arr = np.concatenate(all_final,axis=0)

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    os.makedirs(os.path.dirname(out_path) or ".",exist_ok=True)

    np.save(out_path, final_arr)

    trajectory_path = out_path.replace(".npy","_trajectory.npy")

    np.save(trajectory_path,trajectory_arr)

    time_j = np.linspace(0,T_MAX,steps + 1)

    time_path = out_path.replace(".npy","_time.npy")

    np.save(time_path,time_j)

    # ========================================================
    # SAVE MULTISCALE STATISTICS
    # ========================================================

    if kind == "multiscale":

        total_jumps = scale_counts.sum()

        scale_fractions = (scale_counts / max(total_jumps, 1))

        stats_path = out_path.replace(".npy","_scale_stats.npz")

        np.savez(
            stats_path,
            scale_names=np.array(scale_names),
            scale_counts=scale_counts,
            scale_fractions=scale_fractions,
            scale_rate_sum=scale_rate_sum,
            total_jumps=total_jumps)

        print("\nMULTISCALE STATISTICS")

        for s in range(3):

            print(
                f"{scale_names[s]}: "
                f"count={scale_counts[s]}, "
                f"fraction={scale_fractions[s]:.6f}")

        print("Total jumps:", total_jumps)
        print("Saved:", stats_path)

    # ========================================================
    # SAVE COLLECTIVE STATISTICS
    # ========================================================

    if kind == "collective":

        stats_path = out_path.replace(
            ".npy",
            "_collective_stats.npz"
        )

        np.savez(
            stats_path,
            group_counts=collective_group_counts,
            group_rate_sum=collective_group_rates,
            group_size=group_size
        )

        print("\nCOLLECTIVE STATISTICS")

        for g in range(n_groups):

            print(
                f"Group {g}: "
                f"coordinates {g*group_size}:"
                f"{min((g+1)*group_size,DIM)}, "
                f"events={collective_group_counts[g]}"
            )

        print("Saved:", stats_path)

    # ========================================================
    # SAVE HYBRID STATISTICS
    # ========================================================

    if kind == "hybrid":

        stats_path = out_path.replace(
            ".npy",
            "_hybrid_stats.npz"
        )

        np.savez(
            stats_path,
            jump_count=hybrid_jump_count,
            flow_updates=hybrid_flow_updates
        )

        print("\nHYBRID STATISTICS")
        print("Continuous coordinate updates:", hybrid_flow_updates)
        print("Discrete jump events:", hybrid_jump_count)
        print("Saved:", stats_path)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\nSAMPLING COMPLETED")

    print("Model:", kind)

    print(
        "Final samples:",
        final_arr.shape,
        flush=True
    )

    print(
        "Complete trajectory:",
        trajectory_arr.shape,
        flush=True
    )

    print(
        "Time array:",
        time_j.shape,
        flush=True
    )

    print("Saved:", out_path)
    print("Saved:", trajectory_path)
    print("Saved:", time_path)
    
    
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["train","sample"],required=True)
    p.add_argument("--kind",choices=["collective","hybrid","multiscale","lowrank","displacement"],required=True)
    p.add_argument("--data",default="../../../ENHANCE_SAMPLING/TRPCAGE/10_DATA_TRPCAGE.npy")
    p.add_argument("--save-dir",default="runs")
    p.add_argument("--checkpoint",default="runs/model.pt")
    p.add_argument("--output",default="generated.npy")
    p.add_argument("--epochs",type=int,default=50000)
    p.add_argument("--batch-size",type=int,default=4096)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--n-samples",type=int,default=100)
    p.add_argument("--steps",type=int,default=200)
    a=p.parse_args()
    if a.mode=="train": train(a.kind,a.data,a.save_dir,a.epochs,a.batch_size,a.lr)
    else: sample(a.kind,a.checkpoint,a.output,a.n_samples,a.steps,a.batch_size)
if __name__=="__main__": main()
