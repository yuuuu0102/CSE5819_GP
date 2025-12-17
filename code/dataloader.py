import torch
from torch.utils.data import Dataset
import pandas as pd
import parse
from parse import args
import scipy.sparse as sp
import torch.nn.functional as F


class MyDataset(Dataset):
    def __init__(self, train_file, valid_file, test_file, device):
        self.device = device
        # train dataset
        train_data = pd.read_table(train_file, header=None, sep=' ')
        train_pos_data = train_data[train_data[2] >= args.offset]
        train_neg_data = train_data[train_data[2] < args.offset]
        self.train_data = torch.from_numpy(train_data.values).to(self.device)
        self.train_pos_user = torch.from_numpy(train_pos_data[0].values).to(self.device)
        self.train_pos_item = torch.from_numpy(train_pos_data[1].values).to(self.device)
        self.train_pos_unique_users = torch.unique(self.train_pos_user)
        self.train_pos_unique_items = torch.unique(self.train_pos_item)
        self.train_neg_user = torch.from_numpy(train_neg_data[0].values).to(self.device)
        self.train_neg_item = torch.from_numpy(train_neg_data[1].values).to(self.device)
        self.train_neg_unique_users = torch.unique(self.train_neg_user)
        self.train_neg_unique_items = torch.unique(self.train_neg_item)
        # valid dataset
        valid_data = pd.read_table(valid_file, header=None, sep=' ')
        valid_pos_data = valid_data[valid_data[2] >= args.offset]
        valid_neg_data = valid_data[valid_data[2] < args.offset]
        self.valid_data = torch.from_numpy(valid_data.values).to(self.device)
        self.valid_pos_user = torch.from_numpy(valid_pos_data[0].values).to(self.device)
        self.valid_pos_item = torch.from_numpy(valid_pos_data[1].values).to(self.device)
        self.valid_pos_unique_users = torch.unique(self.valid_pos_user)
        self.valid_pos_unique_items = torch.unique(self.valid_pos_item)
        self.valid_neg_user = torch.from_numpy(valid_neg_data[0].values).to(self.device)
        self.valid_neg_item = torch.from_numpy(valid_neg_data[1].values).to(self.device)
        self.valid_neg_unique_users = torch.unique(self.valid_neg_user)
        self.valid_neg_unique_items = torch.unique(self.valid_neg_item)
        # test dataset
        test_data = pd.read_table(test_file, header=None, sep=' ')
        test_pos_data = test_data[test_data[2] >= args.offset]
        test_neg_data = test_data[test_data[2] < args.offset]
        self.test_data = torch.from_numpy(test_data.values).to(self.device)
        self.test_pos_user = torch.from_numpy(test_pos_data[0].values).to(self.device)
        self.test_pos_item = torch.from_numpy(test_pos_data[1].values).to(self.device)
        self.test_pos_unique_users = torch.unique(self.test_pos_user)
        self.test_pos_unique_items = torch.unique(self.test_pos_item)
        self.test_neg_user = torch.from_numpy(test_neg_data[0].values).to(self.device)
        self.test_neg_item = torch.from_numpy(test_neg_data[1].values).to(self.device)
        self.test_neg_unique_users = torch.unique(self.test_neg_user)
        self.test_neg_unique_items = torch.unique(self.test_neg_item)
        self.num_users = max([self.train_pos_unique_users.max(),
                              self.train_neg_unique_users.max(),
                              self.valid_pos_unique_users.max(),
                              self.valid_neg_unique_users.max(),
                              self.test_pos_unique_users.max(),
                              self.test_neg_unique_users.max()]).cpu()+1
        self.num_items = max([self.train_pos_unique_items.max(),
                              self.train_neg_unique_items.max(),
                              self.valid_pos_unique_items.max(),
                              self.valid_neg_unique_items.max(),
                              self.test_pos_unique_items.max(),
                              self.test_neg_unique_items.max()]).cpu()+1
        self.num_nodes = self.num_users+self.num_items
        print('users: %d, items: %d.' % (self.num_users, self.num_items))
        print('train: %d pos + %d neg.' % (self.train_pos_user.shape[0], self.train_neg_user.shape[0]))
        print('valid: %d pos + %d neg.' % (self.valid_pos_user.shape[0], self.valid_neg_user.shape[0]))
        print('test: %d pos + %d neg.' % (self.test_pos_user.shape[0], self.test_neg_user.shape[0]))

        # Construct Positive & Negative Graph
        # Item index offset
        item_offset = self.num_users

        # Positive training graph
        self.train_pos_edge_index = torch.stack([
            self.train_pos_user,
            self.train_pos_item + item_offset
        ], dim=0).long().to(self.device)

        # Negative training graph
        self.train_neg_edge_index = torch.stack([
            self.train_neg_user,
            self.train_neg_item + item_offset
        ], dim=0).long().to(self.device)

        # Same for valid/test if needed
        self.valid_pos_edge_index = torch.stack([
            self.valid_pos_user,
            self.valid_pos_item + item_offset
        ], dim=0).long().to(self.device)

        self.valid_neg_edge_index = torch.stack([
            self.valid_neg_user,
            self.valid_neg_item + item_offset
        ], dim=0).long().to(self.device)

        self.test_pos_edge_index = torch.stack([
            self.test_pos_user,
            self.test_pos_item + item_offset
        ], dim=0).long().to(self.device)

        self.test_neg_edge_index = torch.stack([
            self.test_neg_user,
            self.test_neg_item + item_offset
        ], dim=0).long().to(self.device)

         #
        self._train_neg_list = None
        self._train_pos_list = None
        self._valid_neg_list = None
        self._valid_pos_list = None
        self._test_neg_list = None
        self._test_pos_list = None

        self._A_pos = None
        self._A_neg = None
        self._degree_pos = None
        self._degree_neg = None
        self._tildeA = None
        self._tildeA_pos = None
        self._tildeA_neg = None
        self._indices = None
        self._paths = None
        self._values = None
        self._counts = None
        self._counts_sum = None
        self._L = None
        self._L_pos = None
        self._L_neg = None
        self._L_eigs = None
        self._L_pos_eigs = None
        self._L_neg_eigs = None
    
    @ property
    def train_pos_list(self):
        if self._train_pos_list is None:
            self._train_pos_list = [list(self.train_pos_item[self.train_pos_user == u].cpu().numpy()) for u in range(self.num_users)]
        return self._train_pos_list

    @ property
    def train_neg_list(self):
        if self._train_neg_list is None:
            self._train_neg_list = [list(self.train_neg_item[self.train_neg_user == u].cpu().numpy()) for u in range(self.num_users)]
        return self._train_neg_list

    @ property
    def valid_pos_list(self):
        if self._valid_pos_list is None:
            self._valid_pos_list = [list(self.valid_pos_item[self.valid_pos_user == u].cpu().numpy()) for u in self.valid_pos_unique_users]
        return self._valid_pos_list

    @ property
    def valid_neg_list(self):
        if self._valid_neg_list is None:
            self._valid_neg_list = [list(self.valid_neg_item[self.valid_neg_user == u].cpu().numpy()) for u in self.valid_pos_unique_users]
        return self._valid_neg_list

    @ property
    def test_pos_list(self):
        if self._test_pos_list is None:
            self._test_pos_list = [list(self.test_pos_item[self.test_pos_user == u].cpu().numpy()) for u in self.test_pos_unique_users]
        return self._test_pos_list

    @ property
    def test_neg_list(self):
        if self._test_neg_list is None:
            self._test_neg_list = [list(self.test_neg_item[self.test_neg_user == u].cpu().numpy()) for u in self.test_pos_unique_users]
        return self._test_neg_list
    
    @ property
    def A_pos(self):
        if self._A_pos is None:
            self._A_pos = torch.sparse_coo_tensor(
                torch.cat([
                    torch.stack([self.train_pos_user, self.train_pos_item+self.num_users]),
                    torch.stack([self.train_pos_item+self.num_users, self.train_pos_user])], dim=1),
                torch.ones(self.train_pos_user.shape[0]*2).to(parse.device),
                torch.Size([self.num_nodes, self.num_nodes]))
        return self._A_pos

    @ property
    def degree_pos(self):
        if self._degree_pos is None:
            self._degree_pos = self.A_pos.sum(dim=1).to_dense()
        return self._degree_pos

    @ property
    def tildeA_pos(self):
        if self._tildeA_pos is None:
            D = self.degree_pos.float()
            D[D == 0.] = 1.
            D1 = torch.sparse_coo_tensor(
                torch.arange(self.num_nodes, device=parse.device).unsqueeze(0).repeat(2, 1),
                D**(-1/2),
                torch.Size([self.num_nodes, self.num_nodes]))
            D2 = torch.sparse_coo_tensor(
                torch.arange(self.num_nodes, device=parse.device).unsqueeze(0).repeat(2, 1),
                D**(-1/2),
                torch.Size([self.num_nodes, self.num_nodes]))
            self._tildeA_pos = torch.sparse.mm(torch.sparse.mm(D1, self.A_pos), D2)
        return self._tildeA_pos

    @ property
    def L_pos(self):
        if self._L_pos is None:
            D = torch.sparse_coo_tensor(
                torch.arange(self.num_nodes, device=parse.device).unsqueeze(0).repeat(2, 1),
                torch.ones(self.num_nodes, device=parse.device),
                torch.Size([self.num_nodes, self.num_nodes]))
            self._L_pos = D-self.tildeA_pos
        return self._L_pos

    @ property
    def A_neg(self):
        if self._A_neg is None:
            self._A_neg = torch.sparse_coo_tensor(
                torch.cat([
                    torch.stack([self.train_neg_user, self.train_neg_item+self.num_users]),
                    torch.stack([self.train_neg_item+self.num_users, self.train_neg_user])], dim=1),
                torch.ones(self.train_neg_user.shape[0]*2).to(parse.device),
                torch.Size([self.num_nodes, self.num_nodes]))
        return self._A_neg

    @ property
    def degree_neg(self):
        if self._degree_neg is None:
            self._degree_neg = self.A_neg.sum(dim=1).to_dense()
        return self._degree_neg

    @ property
    def tildeA_neg(self):
        if self._tildeA_neg is None:
            D = self.degree_neg.float()
            D[D == 0.] = 1.
            D1 = torch.sparse_coo_tensor(
                torch.arange(self.num_nodes, device=parse.device).unsqueeze(0).repeat(2, 1),
                D**(-1/2),
                torch.Size([self.num_nodes, self.num_nodes]))
            D2 = torch.sparse_coo_tensor(
                torch.arange(self.num_nodes, device=parse.device).unsqueeze(0).repeat(2, 1),
                D**(-1/2),
                torch.Size([self.num_nodes, self.num_nodes]))
            self._tildeA_neg = torch.sparse.mm(torch.sparse.mm(D1, self.A_neg), D2)
        return self._tildeA_neg

    @ property
    def L_neg(self):
        if self._L_neg is None:
            D = torch.sparse_coo_tensor(
                torch.arange(self.num_nodes, device=parse.device).unsqueeze(0).repeat(2, 1),
                torch.ones(self.num_nodes, device=parse.device),
                torch.Size([self.num_nodes, self.num_nodes]))
            self._L_neg = D-self.tildeA_neg
        return self._L_neg

    @ property
    def L(self):
        if self._L is None:
            self._L = (self.L_pos+args.alpha*self.L_neg)/(1+args.alpha)
        return self._L

    @ property
    def L_eigs(self):
        if self._L_eigs is None:
            if args.eigs_dim == 0:
                self._L_eigs = torch.tensor([]).to(parse.device)
            else:
                _, self._L_eigs = sp.linalg.eigs(
                    sp.csr_matrix(
                        (self.L._values().cpu(), self.L._indices().cpu()),
                        (self.num_nodes, self.num_nodes)),
                    k=args.eigs_dim,
                    which='SR')
                self._L_eigs = torch.tensor(self._L_eigs.real).to(parse.device)
                self._L_eigs = F.layer_norm(self._L_eigs, normalized_shape=(args.eigs_dim,))
        return self._L_eigs
    
    # ===== Positive graph eigenvalues =====
    @property
    def L_pos_eigs(self):
        if self._L_pos_eigs is None:
            if args.eigs_dim == 0:
                self._L_pos_eigs = torch.tensor([]).to(parse.device)
            else:
                # use scipy sparse eigs
                _, eigvals = sp.linalg.eigs(
                    sp.csr_matrix(
                        (self.L_pos._values().cpu(), self.L_pos._indices().cpu()),
                        shape=(self.num_nodes, self.num_nodes)),
                    k=args.eigs_dim,
                    which='SR'
                )
                eigvals = torch.tensor(eigvals.real, dtype=torch.float32).to(parse.device)
                self._L_pos_eigs = F.layer_norm(eigvals, normalized_shape=(args.eigs_dim,))
        return self._L_pos_eigs


    # ===== Negative graph eigenvalues =====
    @property
    def L_neg_eigs(self):
        if self._L_neg_eigs is None:
            if args.eigs_dim == 0:
                self._L_neg_eigs = torch.tensor([]).to(parse.device)
            else:
                _, eigvals = sp.linalg.eigs(
                    sp.csr_matrix(
                    (self.L_neg._values().cpu(), self.L_neg._indices().cpu()),
                    shape=(self.num_nodes, self.num_nodes)),
                k=args.eigs_dim,
                which='SR'
            )
                eigvals = torch.tensor(eigvals.real, dtype=torch.float32).to(parse.device)
                self._L_neg_eigs = F.layer_norm(eigvals, normalized_shape=(args.eigs_dim,))
        return self._L_neg_eigs
    
    def sample(self):
        # add symmetric edges so attention can be applied both directions (optional)
        pos = self.train_pos_edge_index
        neg = self.train_neg_edge_index
        # make symmetric
        pos_sym = torch.cat([pos, torch.stack([pos[1], pos[0]], dim=0)], dim=1)
        neg_sym = torch.cat([neg, torch.stack([neg[1], neg[0]], dim=0)], dim=1)
        return pos_sym.to(self.device), neg_sym.to(self.device)

    
dataset = MyDataset(parse.train_file, parse.valid_file, parse.test_file, parse.device)