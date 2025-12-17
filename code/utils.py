import parse
import numpy as np
import torch
import scipy.sparse as sp
import torch.nn.functional as F
from parse import args
import math


def getlabel(test_data, pred_data):
    r, recall_n = [], []
    for i in range(len(pred_data)):
        groundTrue = test_data[i]
        predictTopK = pred_data[i]
        if len(groundTrue) > 0:
            r.append(list(map(lambda x: x in groundTrue, predictTopK)))
            recall_n.append(len(groundTrue))
    return np.array(r), recall_n


def test(sorted_items, groundTrue):
    sorted_items = sorted_items.cpu().numpy()
    r, recall_n = getlabel(groundTrue, sorted_items)
    pre, recall, ndcg, ndcg2 = [], [], [], []
    for k in parse.topks:
        now_k = min(k, r.shape[1])
        pred = r[:, :now_k]
        right_pred = pred.sum(1)
        # precision
        pre.append(np.sum(right_pred / now_k))
        # recall
        recall.append(np.sum(right_pred/recall_n))
        # ndcg
        dcg = np.sum(pred * (1. / np.log2(np.arange(2, now_k + 2))), axis=1)
        d_val = [np.sum(1. / np.log2(np.arange(2, i + 2)))
                 for i in range(0, now_k + 1)]
        idcg = np.array([d_val[int(i)] for i in np.minimum(recall_n, now_k)])
        ndcg.append(np.sum(dcg / idcg))
    return torch.tensor(pre), torch.tensor(recall), torch.tensor(ndcg)


def sum_norm(indices, values, n):
    s = torch.zeros(n, device=values.device).scatter_add(0, indices[0], values)
    s[s == 0.] = 1.
    return values/s[indices[0]]


def sparse_softmax(indices, values, n):
    return sum_norm(indices, torch.clamp(torch.exp(values), min=-5, max=5), n)


class Augmentor:
    def __init__(self, drop_feat=0.1, drop_edge=0.1, drop_node=0.0):
        self.drop_feat = drop_feat
        self.drop_edge = drop_edge
        self.drop_node = drop_node

    def drop_features(self, x):
        if self.drop_feat <= 0:
            return x
        mask = (torch.rand_like(x) > self.drop_feat).float()
        return x * mask

    def drop_edges(self, edge_index):
        if self.drop_edge <= 0:
            return edge_index
        E = edge_index.shape[1]
        keep = torch.rand(E, device=edge_index.device) > self.drop_edge
        return edge_index[:, keep]

    def drop_nodes_mask(self, N):
        if self.drop_node <= 0:
            return None
        keep_mask = (torch.rand(N, device='cpu') > self.drop_node)  # CPU first, then to device if needed
        return keep_mask

    def augment(self, x, edge_index):
        # feature dropout
        x_aug = self.drop_features(x)
        # edge dropout
        edge_aug = self.drop_edges(edge_index)
        return x_aug, edge_aug
    

# def intra_cross_channel_nce(query, pos_aug, neg_other, temperature=0.2):
#     """
#     query: [N, dim] 当前通道的节点 specific embedding
#     pos_aug: [N, dim] 同通道增强视角节点 specific embedding
#     neg_other: [N, dim] 另一通道同节点 specific embedding
#     """
#     query = F.normalize(query, dim=-1)
#     pos_aug = F.normalize(pos_aug, dim=-1)
#     neg_other = F.normalize(neg_other, dim=-1)

#     # logits: query 与所有正负样本的相似度
#     # 先拼接正负样本
#     key = torch.cat([pos_aug, neg_other], dim=0)   # [2N, dim]
#     logits = query @ key.t() / temperature        # [N, 2N]

#     # labels: 正样本在第0..N-1 位置
#     labels = torch.arange(query.size(0), device=query.device)

#     loss = F.cross_entropy(logits, labels)
#     return loss


def intra_cross_channel_nce(query, query_aug, neg_cross, temperature=0.2, num_sample=512, proj_dim=None):

    device = query.device
    N = query.size(0)

# 1. Optional projection
    if proj_dim is not None and proj_dim != query.size(1):
        W = torch.randn(proj_dim, query.size(1), device=device)
        query = F.normalize(F.linear(query, W), dim=-1)
        query_aug = F.normalize(F.linear(query_aug, W), dim=-1)
        neg_cross = F.normalize(F.linear(neg_cross, W), dim=-1)
    else:
        query = F.normalize(query, dim=-1)
        query_aug = F.normalize(query_aug, dim=-1)
        neg_cross = F.normalize(neg_cross, dim=-1)

# 2. Random sampling to reduce memory
    if N > num_sample:
        idx = torch.randperm(N, device=device)[:num_sample]
        query = query[idx]
        query_aug = query_aug[idx]
        neg_cross = neg_cross[idx]
        N = num_sample

# 3. Construct logits: intra-channel positive + cross-channel negative
# logits[i, j] = sim(query[i], key[j])
    keys = torch.cat([query_aug, neg_cross], dim=0)  # [2N, D]
    logits = torch.matmul(query, keys.t()) / temperature  # [N, 2N]

# 4. labels: positives are the first N entries in keys
    labels = torch.arange(N, device=device)

    loss = F.cross_entropy(logits, labels)
    return loss


# def mmd_loss(x, y, kernel='rbf', gamma=1.0):
#     def rbf(x1, x2):
#         xx = (x1.unsqueeze(1) - x2.unsqueeze(0)).pow(2).sum(-1)
#         return torch.exp(-xx / (2 * gamma))

#     k_xx = rbf(x, x).mean()
#     k_yy = rbf(y, y).mean()
#     k_xy = rbf(x, y).mean()

#     return k_xx + k_yy - 2 * k_xy

def mmd_loss(x, y, num_sample=512, gamma=1.0):
    """
    Memory-efficient MMD using RBF kernel with random sampling.
    """
    device = x.device
    N = x.size(0)
    if N > num_sample:
        idx = torch.randperm(N, device=device)[:num_sample]
        x = x[idx]
        y = y[idx]
    
    def rbf(a, b):
        # a: [n, d], b: [m, d]
        # compute pairwise squared distances in chunks
        n, m = a.size(0), b.size(0)
        batch = 64  # 可以根据显存调节
        res = 0
        for i in range(0, n, batch):
            for j in range(0, m, batch):
                diff = a[i:i+batch, None, :] - b[None, j:j+batch, :]
                res += torch.exp(-gamma * (diff ** 2).sum(-1)).mean()
        return res / ((n // batch + 1) * (m // batch + 1))

    k_xx = rbf(x, x)
    k_yy = rbf(y, y)
    k_xy = rbf(x, y)
    return k_xx + k_yy - 2 * k_xy



# def info_nce_by_nodes(emb, emb_aug, edge_index, node_type='user', 
#                       n_nodes_user=None, n_nodes_item=None, temperature=0.2, eps=1e-8):
#     device = emb.device
#     users = edge_index[0]
#     items = edge_index[1]

#     if node_type == 'user':
#         indices = users
#     else:
#         indices = items

#     # 取出 batch 中这些节点的原始 embedding 与 augmented embedding（可能包含重复）
#     z = emb_aug[indices]        # positive view
#     x = emb[indices]            # original view

#     # 只使用 unique 列表以降低计算（但保持对齐）
#     uniq_idx, inv = torch.unique(indices, return_inverse=True)
#     x_u = emb[uniq_idx]         # [M, D]
#     z_u = emb_aug[uniq_idx]     # [M, D]

#     # similarity matrix: [M, M]
#     sim = torch.matmul(x_u, z_u.T) / temperature
#     # InfoNCE: for each row i, positive is sim[i,i]
#     labels = torch.arange(sim.size(0), device=device)
#     loss = F.cross_entropy(sim, labels)  # cross_entropy takes logits and label index of positive
#     return loss

def info_nce_by_nodes(
    emb, emb_aug, edge_index, node_type='user',
    n_nodes_user=None, n_nodes_item=None,
    temperature=0.2, chunk_size=1024):
    """
    Memory-safe InfoNCE: avoid constructing MxM similarity matrix.
    Instead compute logits row-by-row in chunks.
    """

    device = emb.device
    users = edge_index[0]
    items = edge_index[1]

    if node_type == 'user':
        indices = users
    else:
        indices = items

    # unique indices
    uniq_idx, inv = torch.unique(indices, return_inverse=True)
    x_u = emb[uniq_idx]        # [M, D]
    z_u = emb_aug[uniq_idx]    # [M, D]

    M, D = x_u.size()

    # positive logits: x_i · z_i
    pos_logits = torch.sum(x_u * z_u, dim=-1) / temperature    # [M]

    # compute negatives row-by-row
    # For stability and memory safety, compute: x[i] @ z_u.T by small chunks
    losses = []
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)

        x_chunk = x_u[start:end]                # [C, D]
        pos_chunk = pos_logits[start:end]       # [C]

        # compute sim with all z_u 
        # cost: C * M * D (but C small, e.g., 1024)
        logits = torch.matmul(x_chunk, z_u.T) / temperature     # [C, M]

        # replace diagonal (positive) to correct logits
        # labels for this chunk correspond to positions [start, end)
        labels = torch.arange(start, end, device=device)

        # cross entropy for this chunk
        loss_chunk = F.cross_entropy(logits, labels)
        losses.append(loss_chunk)

    loss = sum(losses) / len(losses)
    return loss


def intra_channel_contrastive(pos_spec, pos_spec_aug, neg_spec, neg_spec_aug, pos_edge_index, neg_edge_index,
                              n_users, n_items, temperature=0.2):
    # positive channel: user-side + item-side
    pos_user_loss = info_nce_by_nodes(pos_spec, pos_spec_aug, pos_edge_index,
                                      node_type='user', n_nodes_user=n_users, n_nodes_item=n_items,
                                      temperature=temperature)
    pos_item_loss = info_nce_by_nodes(pos_spec, pos_spec_aug, pos_edge_index,
                                      node_type='item', n_nodes_user=n_users, n_nodes_item=n_items,
                                      temperature=temperature)
    loss_pos = pos_user_loss + pos_item_loss

    # negative channel
    neg_user_loss = info_nce_by_nodes(neg_spec, neg_spec_aug, neg_edge_index,
                                      node_type='user', n_nodes_user=n_users, n_nodes_item=n_items,
                                      temperature=temperature)
    neg_item_loss = info_nce_by_nodes(neg_spec, neg_spec_aug, neg_edge_index,
                                      node_type='item', n_nodes_user=n_users, n_nodes_item=n_items,
                                      temperature=temperature)
    loss_neg = neg_user_loss + neg_item_loss

    return loss_pos, loss_neg


def aggregate_hadamard_neighbors(node_emb_u, node_emb_i, edge_index, n_total_nodes, kind='user'):
    device = node_emb_u.device
    users = edge_index[0]
    items = edge_index[1]

    if kind == 'user':
        # group by users: for each user u, sum (E_u * E_i)
        # prepare pairwise hadamard: [E, D]
        had = node_emb_u[users] * node_emb_i[items]  # elementwise product
        uniq, inv = torch.unique(users, return_inverse=True)
    else:
        # item-centric: for each item i, sum (E_u * E_i)
        had = node_emb_u[users] * node_emb_i[items]
        uniq, inv = torch.unique(items, return_inverse=True)

    # sum per group (uniq)
    M = uniq.size(0)
    D = had.size(1)
    aggs = torch.zeros(M, D, device=device)
    counts = torch.zeros(M, device=device)

    aggs.index_add_(0, inv, had)
    counts.index_add_(0, inv, torch.ones_like(inv, dtype=aggs.dtype, device=device))

    # normalize by counts (avoid divide by 0)
    counts = counts.unsqueeze(1).clamp(min=1.0)
    aggs = aggs / counts

    # L2-normalize optional (helps MMD numeric)
    aggs = F.normalize(aggs, p=2, dim=1)

    return uniq, aggs


def rbf_mmd_loss(x, y, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    RBF-kernel MMD between sets x and y (x: [m,d], y: [n,d])
    Implementation adapted for stability (median heuristic).
    """
    m = x.size(0)
    n = y.size(0)
    if m == 0 or n == 0:
        return torch.tensor(0., device=x.device)

    total = torch.cat([x, y], dim=0)
    total0 = total.unsqueeze(0)
    total1 = total.unsqueeze(1)
    L2_distance = ((total0 - total1) ** 2).sum(2)

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        # median heuristic
        pairwise = L2_distance.detach().cpu().numpy()
        median = float(np.median(pairwise[pairwise > 0]))
        bandwidth = math.sqrt(max(median, 1e-6))

    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernels = 0
    for bw in bandwidth_list:
        kernels += torch.exp(-L2_distance / (2 * (bw ** 2)))

    XX = kernels[:m, :m]
    YY = kernels[m:, m:]
    XY = kernels[:m, m:]
    YX = kernels[m:, :m]

    loss = XX.mean() + YY.mean() - XY.mean() - YX.mean()
    return loss

def rbf_mmd_loss_linear(x, y, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    Linear-time unbiased MMD with RBF kernels. 
    No O(N^2) computation. Never explodes memory.
    """
    device = x.device
    m = min(x.size(0), y.size(0))

    if m < 2:
        return torch.tensor(0., device=device)

    if m % 2 == 1:
        m -= 1

    x = x[:m]
    y = y[:m]

    # pair samples
    x1, x2 = x[0::2], x[1::2]
    y1, y2 = y[0::2], y[1::2]

    # compute bandwidth
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        # use median heuristic on a small random subset only (avoid O(N^2))
        idx = torch.randperm(m)[:min(1024, m)]
        dists = torch.cdist(x[idx], x[idx], p=2)
        median = torch.median(dists[dists > 0])
        bandwidth = median.item()

    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    mmd = 0
    for bw in bandwidth_list:
        gamma = 1.0 / (2 * (bw ** 2))

        k_x = torch.exp(-gamma * ((x1 - x2) ** 2).sum(1))
        k_y = torch.exp(-gamma * ((y1 - y2) ** 2).sum(1))
        k_xy = torch.exp(-gamma * ((x1 - y2) ** 2).sum(1))
        k_yx = torch.exp(-gamma * ((y1 - x2) ** 2).sum(1))

        mmd += (k_x + k_y - k_xy - k_yx).mean()

    return mmd

def inter_channel_alignment_loss(pos_spec, neg_spec, pos_edge_index, neg_edge_index, n_total_nodes,
                                 user_offset=0, item_offset=0):
    # user-centric aggregates
    user_ids_pos, user_aggs_pos = aggregate_hadamard_neighbors(pos_spec, pos_spec, pos_edge_index, n_total_nodes, kind='user')
    user_ids_neg, user_aggs_neg = aggregate_hadamard_neighbors(neg_spec, neg_spec, neg_edge_index, n_total_nodes, kind='user')

    # align only the intersection of users present in both (or take MMD on full sets)
    if user_aggs_pos.size(0) > 0 and user_aggs_neg.size(0) > 0:
        mmd_user = rbf_mmd_loss_linear(user_aggs_pos, user_aggs_neg)
    else:
        mmd_user = torch.tensor(0., device=pos_spec.device)

    # item-centric aggregates
    item_ids_pos, item_aggs_pos = aggregate_hadamard_neighbors(pos_spec, pos_spec, pos_edge_index, n_total_nodes, kind='item')
    item_ids_neg, item_aggs_neg = aggregate_hadamard_neighbors(neg_spec, neg_spec, neg_edge_index, n_total_nodes, kind='item')

    if item_aggs_pos.size(0) > 0 and item_aggs_neg.size(0) > 0:
        mmd_item = rbf_mmd_loss_linear(item_aggs_pos, item_aggs_neg)
    else:
        mmd_item = torch.tensor(0., device=pos_spec.device)

    return mmd_user + mmd_item