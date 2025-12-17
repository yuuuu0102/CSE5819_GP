import parse
from parse import args
import torchsparsegradutils
import utils
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import structured_negative_sampling

def got_loss_inter_channel(pos_nodes, neg_nodes, idx_pos=None, idx_neg=None,
                           lambda_cross=0.1, ot_dim=None, num_sample=1024, sinkhorn_eps=0.01,
                           sinkhorn_iter=50, device='cuda'): # sinkhorn_eps=0.05, sinkhorn_iter=20
    
    N_pos, N_neg = pos_nodes.shape[0], neg_nodes.shape[0]
    if idx_pos is None and N_pos > num_sample:
        idx_pos = torch.randperm(N_pos, device=device)[:num_sample]
    if idx_neg is None and N_neg > num_sample:
        idx_neg = torch.randperm(N_neg, device=device)[:num_sample]
    # 1. optional sampling
    x = pos_nodes[idx_pos] if idx_pos is not None else pos_nodes
    y = neg_nodes[idx_neg] if idx_neg is not None else neg_nodes

    # 2. normalize embeddings
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)

    # 3. optional projection
    if ot_dim is not None and ot_dim != x.shape[1]:
        proj_x = F.linear(x, torch.randn(ot_dim, x.shape[1], device=device))
        proj_y = F.linear(y, torch.randn(ot_dim, y.shape[1], device=device))
        x_proj = F.normalize(proj_x, dim=-1)
        y_proj = F.normalize(proj_y, dim=-1)
    else:
        x_proj, y_proj = x, y

    # 4. intra-domain costs
    Cx = 1 - torch.mm(x, x.T)
    Cy = 1 - torch.mm(y, y.T)

    # 5. cross-domain cost
    Cxy = 1 - torch.mm(x_proj, y_proj.T)

    # 6. combine costs with lambda_cross controlling alignment
    N_pos, N_neg = x.shape[0], y.shape[0]
    # intra-domain + lambda*cross-domain
    # C_total = [Cx      lambda*Cxy
    #            lambda*Cxy^T   Cy]
    C_top = torch.cat([Cx, lambda_cross * Cxy], dim=1)
    C_bottom = torch.cat([lambda_cross * Cxy.T, Cy], dim=1)
    C_total = torch.cat([C_top, C_bottom], dim=0)

    # 7. uniform marginals
    mu = torch.ones(N_pos + N_neg, device=device) / (N_pos + N_neg)
    nu = mu.clone()

    # 8. Sinkhorn
    def sinkhorn(C, mu, nu, eps, niter):
        K = torch.exp(-C / eps)
        u = torch.ones_like(mu)
        v = torch.ones_like(nu)
        for _ in range(niter):
            u = mu / (K @ v)
            v = nu / (K.T @ u)
        P = torch.diag(u) @ K @ torch.diag(v)
        return P

    P = sinkhorn(C_total, mu, nu, sinkhorn_eps, sinkhorn_iter)

    # 9. GOT loss
    D_got = torch.sum(P * C_total)
    return D_got

class SimpleAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.sqrt_dim = 1.0 / torch.sqrt(torch.tensor(hidden_dim, dtype=torch.float32))
        self.sqrt_eig = 1./torch.sqrt(torch.tensor(args.eigs_dim))
        self.lambda0 = nn.Parameter(torch.zeros(1)) # optional learnable scaling if needed
        self.my_parameters = [{'params': self.lambda0, 'weight_decay': 1e-2}]

    def forward(self, q, k, v, indices, eigs):
        src = indices[0] 
        dst = indices[1]

        score = torch.sum(q[src] * k[dst], dim=-1) * self.sqrt_dim
        if eigs is not None:
            score += self.lambda0 * torch.sum(eigs[src] * eigs[dst], dim=-1) * self.sqrt_eig
        # softmax over outgoing edges of each node
        alpha = utils.sparse_softmax(indices, score, q.shape[0])

        # sparse message passing
        out = torchsparsegradutils.sparse_mm(
            torch.sparse_coo_tensor(indices, alpha,
                                    (q.shape[0], q.shape[0])),
            v
        )
        return out


class SimpleEncoder(nn.Module):
    def __init__(self, hidden_dim, pe_dim=16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.self_attention = SimpleAttention(hidden_dim)
        self.my_parameters = self.self_attention.my_parameters

    def forward(self, x, edge_index, eigs):
        y = F.layer_norm(x, normalized_shape=(self.hidden_dim,))
        y = self.self_attention(y, y, y, edge_index, eigs)
        return y

class TwoChannelGraphTransformer(nn.Module):
    def __init__(self, hidden_dim, num_layers):
        super().__init__()
        self.hidden_dim = hidden_dim

        # positive encoder
        self.pos_layers = nn.ModuleList([
            SimpleEncoder(hidden_dim)
            for _ in range(num_layers)
        ])

        # negative encoder
        self.neg_layers = nn.ModuleList([
            SimpleEncoder(hidden_dim)
            for _ in range(num_layers)
        ])

    def forward(self, x, pos_edges, neg_edges, pos_eigs, neg_eigs):
        # pos encoder
        pos_embs = []
        pos_embs_aug = []
        x_pos = x
        
        # neg encoder
        neg_embs = []
        neg_embs_aug = []
        x_neg = x

        # layer 1 
        x_pos = self.pos_layers[0](x_pos, pos_edges, pos_eigs)
        pos_embs.append(x_pos)
        x_pos_aug = self.pos_layers[0](x_pos+F.layer_norm(x_neg, normalized_shape=(self.hidden_dim,)), pos_edges, pos_eigs)
        pos_embs_aug.append(x_pos_aug)

        x_neg = self.neg_layers[0](x_neg, neg_edges, neg_eigs)
        neg_embs.append(x_neg)
        x_neg_aug = self.neg_layers[0](x_neg+F.layer_norm(x_pos, normalized_shape=(self.hidden_dim,)), neg_edges, neg_eigs)
        neg_embs_aug.append(x_neg_aug)

        # layer 2
        x_pos = self.pos_layers[1](x_pos, pos_edges, pos_eigs)
        pos_embs.append(x_pos)
        x_pos_aug = self.pos_layers[1](x_pos+F.layer_norm(x_neg, normalized_shape=(self.hidden_dim,)), pos_edges, pos_eigs)
        pos_embs_aug.append(x_pos_aug)

        x_neg = self.neg_layers[1](x_neg, neg_edges, neg_eigs)
        neg_embs.append(x_neg)
        x_neg_aug = self.neg_layers[1](x_neg+F.layer_norm(x_pos, normalized_shape=(self.hidden_dim,)), neg_edges, neg_eigs)
        neg_embs_aug.append(x_neg_aug)

        # layer 3
        x_pos = self.pos_layers[2](x_pos, pos_edges, pos_eigs)
        pos_embs.append(x_pos)
        x_pos_aug = self.pos_layers[2](x_pos+F.layer_norm(x_neg, normalized_shape=(self.hidden_dim,)), pos_edges, pos_eigs)
        pos_embs_aug.append(x_pos_aug)

        x_neg = self.neg_layers[2](x_neg, neg_edges, neg_eigs)
        neg_embs.append(x_neg)
        x_neg_aug = self.neg_layers[2](x_neg+F.layer_norm(x_pos, normalized_shape=(self.hidden_dim,)), neg_edges, neg_eigs)
        neg_embs_aug.append(x_neg_aug)

        # return x_pos, x_neg
        return pos_embs, neg_embs, pos_embs_aug, neg_embs_aug, x_pos, x_neg, x_pos_aug, x_neg_aug

class Model(nn.Module):
    def __init__(self, dataset):
        super(Model, self).__init__()
        self.dataset = dataset
        self.hidden_dim = args.hidden_dim
        self.n_layers = args.n_layers
        self.embedding_user = nn.Embedding(self.dataset.num_users, self.hidden_dim)
        self.embedding_item = nn.Embedding(self.dataset.num_items, self.hidden_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)
        self.my_parameters = [
            {'params': self.embedding_user.parameters()},
            {'params': self.embedding_item.parameters()},
        ]
        self.encoder = TwoChannelGraphTransformer(self.hidden_dim, self.n_layers).to(parse.device)
        self.my_parameters.append({'params': self.encoder.parameters()})

        # OT 超参
        self.lambda_ot = 0.01 # 0.01
        self.ot_eps = 0.1
        self.ot_niter = 30
        self.ot_sample_k = 512

        self._users, self._items = None, None
        self._users_pos, self._items_pos = None, None
        self._users_neg, self._items_neg = None, None
        self._users_pos_aug, self._items_pos_aug = None, None
        self._users_neg_aug, self._items_neg_aug = None, None
        self._all_pos, self._all_neg, self._all_pos_aug, self._all_neg_aug = None, None, None, None
        self.optimizer = torch.optim.Adam(self.my_parameters, lr=args.learning_rate)

    def computer(self):
        device = next(self.parameters()).device
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        x = all_emb
    
        # 正图 / 负图边列表
        pos_edges = self.dataset.train_pos_edge_index   # shape [2, num_pos_edges]
        neg_edges = self.dataset.train_neg_edge_index  # shape [2, num_neg_edges]
        # pos_edges, neg_edges = self.dataset.sample()
        pos_edges = pos_edges.to(device)
        neg_edges = neg_edges.to(device)

        # 通过 TwoChannelGraphTransformer
        pos_embs, neg_embs, pos_embs_aug, neg_embs_aug, x_pos, x_neg, x_pos_aug, x_neg_aug = self.encoder(x, pos_edges, neg_edges, 
                                                                                                          self.dataset.L_pos_eigs, self.dataset.L_neg_eigs)
        
        embs_pos = [all_emb]
        embs_neg = [all_emb]
        # layer aggregation
        for pos_x, neg_x in zip(pos_embs, neg_embs):
            # final_x = torch.cat([pos_x, neg_x], dim=-1)  # 或取均值 (pos_x + neg_x)/2
            # final_x = (pos_x + neg_x) / 2
            # embs.append(final_x)

            embs_pos.append(pos_x)
            embs_neg.append(neg_x)
        # stack + mean over layers
        # embs = torch.stack(embs, dim=1)
        # light_out = torch.mean(embs, dim=1)
        # self._users, self._items = torch.split(light_out, [self.dataset.num_users, self.dataset.num_items], dim=0)
        # pos, neg
        pos_out = torch.mean(torch.stack(embs_pos, dim=1),dim=1)
        self._all_pos = pos_out
        self._users_pos, self._items_pos = torch.split(pos_out, [self.dataset.num_users, self.dataset.num_items], dim=0)
        neg_out = torch.mean(torch.stack(embs_neg, dim=1),dim=1)
        self._all_neg = neg_out
        self._users_neg, self._items_neg = torch.split(neg_out, [self.dataset.num_users, self.dataset.num_items], dim=0)
        
        embs_pos_aug = [all_emb]
        embs_neg_aug = [all_emb]
        for pos_x_aug, neg_x_aug in zip(pos_embs_aug, neg_embs_aug):
            embs_pos_aug.append(pos_x_aug)
            embs_neg_aug.append(neg_x_aug)
        pos_out_aug = torch.mean(torch.stack(embs_pos_aug, dim=1),dim=1)
        self._all_pos_aug = pos_out_aug
        self._users_pos_aug, self._items_pos_aug = torch.split(pos_out_aug, [self.dataset.num_users, self.dataset.num_items], dim=0)
        neg_out_aug = torch.mean(torch.stack(embs_neg_aug, dim=1),dim=1)
        self._all_neg_aug = neg_out_aug
        self._users_neg_aug, self._items_neg_aug = torch.split(neg_out_aug, [self.dataset.num_users, self.dataset.num_items], dim=0)

        # 存储用于 OT
        self._pos_nodes = torch.mean(torch.stack(embs_pos, dim=1),dim=1)
        self._neg_nodes = torch.mean(torch.stack(embs_neg, dim=1),dim=1)

    # def compute_additional_loss(self):

    #     device = next(self.parameters()).device
    #     # 正图 / 负图边列表
    #     pos_edges = self.dataset.train_pos_edge_index   # shape [2, num_pos_edges]
    #     neg_edges = self.dataset.train_neg_edge_index  # shape [2, num_neg_edges]
    #     # pos_edges, neg_edges = self.dataset.sample()
    #     pos_edges = pos_edges.to(device)
    #     neg_edges = neg_edges.to(device)

    #     pos_spec = self._all_pos
    #     neg_spec = self._all_neg

    #     pos_spec_aug = self._all_pos_aug
    #     neg_spec_aug = self._all_neg_aug

    #     # loss_intra_neg = utils.intra_cross_channel_nce(neg_spec, neg_spec_aug, pos_spec)
    #     # loss_shared = utils.mmd_loss(shared_pos, shared_neg)

    #     loss_pos, loss_neg = utils.intra_channel_contrastive(pos_spec, pos_spec_aug, neg_spec, neg_spec_aug,
    #                                                    pos_edge_index=pos_edges, neg_edge_index=neg_edges,
    #                                                    n_users=None, n_items=None, temperature=0.2)
        
    #     # loss_shared_user = utils.mmd_loss(self._users_pos, self._users_neg)
    #     # loss_shared_item = utils.mmd_loss(self._items_pos, self._items_neg)

    #     loss_mmd = utils.inter_channel_alignment_loss(pos_spec, neg_spec, pos_edges, neg_edges, n_total_nodes=None)

    #     # alpha = 0.5   # pos/neg intra 权重（可调）
    #     # beta = 0.01    # inter-channel (MMD) 权重
    #     # additional_loss = alpha * (loss_intra_pos + loss_intra_neg) + beta * loss_mmd

    #     # additional_loss = loss_pos + loss_neg
    #     additional_loss = loss_mmd

    #     return 0.01*additional_loss

    def compute_got_loss(self):
        # got_loss = got_loss_inter_channel(self._pos_nodes, self._neg_nodes)
        got_loss = got_loss_inter_channel(self._users_pos, self._users_neg) + got_loss_inter_channel(self._items_pos, self._items_neg)
        return self.lambda_ot*got_loss
    
    def evaluate(self, test_pos_unique_users, test_pos_list, test_neg_list):
        self.eval()
        if self._users is None:
            self.computer()
        user_emb_pos, item_emb_pos = self._users_pos, self._items_pos
        user_emb_neg, item_emb_neg = self._users_neg, self._items_neg
        k = 0.1  # or args.k
        user_emb = (1 + k) * user_emb_pos - k * user_emb_neg
        item_emb = (1 + k) * item_emb_pos - k * item_emb_neg
        max_K = max(parse.topks)
        all_pre = torch.zeros(len(parse.topks))
        all_recall = torch.zeros(len(parse.topks))
        all_ndcg = torch.zeros(len(parse.topks))
        with torch.no_grad():
            users = test_pos_unique_users
            for i in range(0, users.shape[0], args.test_batch_size):
                batch_users = users[i:i+args.test_batch_size]
                user_e = user_emb[batch_users]
                rating = torch.mm(user_e, item_emb.t())
                for j, u in enumerate(batch_users):
                    rating[j, self.dataset.train_pos_list[u]] = -(1 << 10)
                    rating[j, self.dataset.train_neg_list[u]] = -(1 << 10)
                _, rating = torch.topk(rating, k=max_K)
                pre, recall, ndcg = utils.test(
                    rating,
                    test_pos_list[i:i+args.test_batch_size])
                all_pre += pre
                all_recall += recall
                all_ndcg += ndcg
            all_pre /= users.shape[0]
            all_recall /= users.shape[0]
            all_ndcg /= users.shape[0]
        return all_pre, all_recall, all_ndcg

    def valid_func(self):
        return self.evaluate(self.dataset.valid_pos_unique_users, self.dataset.valid_pos_list, self.dataset.valid_neg_list)

    def test_func(self):
        return self.evaluate(self.dataset.test_pos_unique_users, self.dataset.test_pos_list, self.dataset.valid_neg_list)

    def train_func(self):
        self.train()
        pos_u = self.dataset.train_pos_user
        pos_i = self.dataset.train_pos_item
        indices = torch.randperm(self.dataset.train_neg_user.shape[0])
        neg_u = self.dataset.train_neg_user[indices]
        neg_i = self.dataset.train_neg_item[indices]
        all_j = structured_negative_sampling(
                torch.concat([torch.stack([pos_u, pos_i]), torch.stack([neg_u, neg_i])], dim=1),
                num_nodes=self.dataset.num_items)[2]
        pos_j, neg_j = torch.split(all_j, [pos_u.shape[0], neg_u.shape[0]])
        # loss = self.loss_one_batch(pos_u, pos_i, pos_j, neg_u, neg_i, neg_j)
        loss = self.loss_one_batch_pos_neg(pos_u, pos_i, pos_j, neg_u, neg_i, neg_j)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss

    def loss_one_batch(self, pos_u, pos_i, pos_j, neg_u, neg_i, neg_j):
        self.computer()
        all_user, all_item = self._users, self._items
        pos_u_emb0, pos_u_emb = self.embedding_user(pos_u), all_user[pos_u]
        pos_i_emb0, pos_i_emb = self.embedding_item(pos_i), all_item[pos_i]
        pos_j_emb0, pos_j_emb = self.embedding_item(pos_j), all_item[pos_j]
        neg_u_emb0, neg_u_emb = self.embedding_user(neg_u), all_user[neg_u]
        neg_i_emb0, neg_i_emb = self.embedding_item(neg_i), all_item[neg_i]
        neg_j_emb0, neg_j_emb = self.embedding_item(neg_j), all_item[neg_j]
        pos_scores_ui = torch.sum(torch.mul(pos_u_emb, pos_i_emb), dim=-1)
        pos_scores_uj = torch.sum(torch.mul(pos_u_emb, pos_j_emb), dim=-1)
        neg_scores_ui = torch.sum(torch.mul(neg_u_emb, neg_i_emb), dim=-1)
        neg_scores_uj = torch.sum(torch.mul(neg_u_emb, neg_j_emb), dim=-1)
        if args.beta == 0:
            reg_loss = (1/2)*(pos_u_emb0.norm(2).pow(2) +
                              pos_i_emb0.norm(2).pow(2) +
                              pos_j_emb0.norm(2).pow(2))/float(pos_u.shape[0])
            scores = pos_scores_uj-pos_scores_ui
        else:
            reg_loss = (1/2)*(pos_u_emb0.norm(2).pow(2) +
                              pos_i_emb0.norm(2).pow(2) +
                              pos_j_emb0.norm(2).pow(2) +
                              neg_u_emb0.norm(2).pow(2) +
                              neg_i_emb0.norm(2).pow(2) +
                              neg_j_emb0.norm(2).pow(2))/float(pos_u.shape[0]+neg_u.shape[0])
            scores = torch.concat([pos_scores_uj-pos_scores_ui, args.beta*(neg_scores_uj-neg_scores_ui)], dim=0)
        loss = torch.mean(F.softplus(scores))

        # loss_got = self.compute_got_loss()  # Graph-level OT loss
        # a_loss = self.compute_additional_loss()
        return loss + args.lambda_reg*reg_loss # + loss_got
    
    def loss_one_batch_pos_neg(self, pos_u, pos_i, pos_j, neg_u, neg_i, neg_j):
        self.computer()
        # a_loss = self.compute_additional_loss()
        loss_got = self.compute_got_loss()  # Graph-level OT loss

        all_user_pos, all_item_pos = self._users_pos, self._items_pos
        all_user_neg, all_item_neg = self._users_neg, self._items_neg
        pos_u_emb0, pos_u_emb_pos, pos_u_emb_neg = self.embedding_user(pos_u), all_user_pos[pos_u], all_user_neg[pos_u]
        pos_i_emb0, pos_i_emb_pos, pos_i_emb_neg = self.embedding_item(pos_i), all_item_pos[pos_i], all_item_neg[pos_i]
        pos_j_emb0, pos_j_emb_pos, pos_j_emb_neg = self.embedding_item(pos_j), all_item_pos[pos_j], all_item_neg[pos_j]
        neg_u_emb0, neg_u_emb_pos, neg_u_emb_neg = self.embedding_user(neg_u), all_user_pos[neg_u], all_user_neg[neg_u]
        neg_i_emb0, neg_i_emb_pos, neg_i_emb_neg = self.embedding_item(neg_i), all_item_pos[neg_i], all_item_neg[neg_i]
        neg_j_emb0, neg_j_emb_pos, neg_j_emb_neg = self.embedding_item(neg_j), all_item_pos[neg_j], all_item_neg[neg_j]
        k = 0.1
        pos_scores_ui = (1+k)*torch.sum(torch.mul(pos_u_emb_pos, pos_i_emb_pos), dim=-1) - k*torch.sum(torch.mul(pos_u_emb_neg, pos_i_emb_neg), dim=-1)
        pos_scores_uj = (1+k)*torch.sum(torch.mul(pos_u_emb_pos, pos_j_emb_pos), dim=-1) - k*torch.sum(torch.mul(pos_u_emb_neg, pos_j_emb_neg), dim=-1)
        neg_scores_ui = (1+k)*torch.sum(torch.mul(neg_u_emb_pos, neg_i_emb_pos), dim=-1) - k*torch.sum(torch.mul(neg_u_emb_neg, neg_i_emb_neg), dim=-1)
        neg_scores_uj = (1+k)*torch.sum(torch.mul(neg_u_emb_pos, neg_j_emb_pos), dim=-1) - k*torch.sum(torch.mul(neg_u_emb_neg, neg_j_emb_neg), dim=-1)
        if args.beta == 0:
            reg_loss = (1/2)*(pos_u_emb0.norm(2).pow(2) +
                              pos_i_emb0.norm(2).pow(2) +
                              pos_j_emb0.norm(2).pow(2))/float(pos_u.shape[0])
            scores = pos_scores_uj-pos_scores_ui
        else:
            reg_loss = (1/2)*(pos_u_emb0.norm(2).pow(2) +
                              pos_i_emb0.norm(2).pow(2) +
                              pos_j_emb0.norm(2).pow(2) +
                              neg_u_emb0.norm(2).pow(2) +
                              neg_i_emb0.norm(2).pow(2) +
                              neg_j_emb0.norm(2).pow(2))/float(pos_u.shape[0]+neg_u.shape[0])
            scores = torch.concat([pos_scores_uj-pos_scores_ui, args.beta*(neg_scores_uj-neg_scores_ui)], dim=0)
        loss = torch.mean(F.softplus(scores))

        return loss + args.lambda_reg*reg_loss + loss_got