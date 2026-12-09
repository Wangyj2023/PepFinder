import math
import torch
import pickle

import re
import os
import time
import copy
import numpy as np
import pandas as pd
from torch import nn
from sklearn import metrics
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.utils.data import Dataset, DataLoader, random_split


with open('params/peptide_vocab.pkl', 'rb') as f:
    w2i = pickle.load(f)
class TransformerModel(nn.Module):
    def __init__(self,num_classes = 2):
        super(TransformerModel, self).__init__()
        n_vocab = len(w2i)
        embeding_dim = 128
        hidden_dim = 256
        pad_size = 64
        dropout = 0.1
        num_layers = 6
        num_classes = num_classes
        self.embedding = nn.Embedding(n_vocab, embeding_dim, padding_idx=w2i["_"])
        self.postion_embedding = Positional_Encoding(embeding_dim, pad_size, dropout, torch.device("cuda"))
        self.encoder = Encoder(embeding_dim, 8, hidden_dim, dropout)
        self.encoders = nn.ModuleList([copy.deepcopy(self.encoder) for _ in range(num_layers)])
        self.fc1 = nn.Linear(pad_size * embeding_dim, num_classes)
    def forward(self, x):
        out = self.embedding(x)
        out = self.postion_embedding(out)
        for encoder in self.encoders:
            out = encoder(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        return out
class Encoder(nn.Module):
    def __init__(self, dim_model, num_head, hidden, dropout):
        super(Encoder, self).__init__()
        self.attention = Multi_Head_Attention(dim_model, num_head, dropout)
        self.feed_forward = Position_wise_Feed_Forward(dim_model, hidden, dropout)
    def forward(self, x):
        out = self.attention(x)
        out = self.feed_forward(out)
        return out
class Positional_Encoding(nn.Module):
    def __init__(self, embed, pad_size, dropout, device):
        super(Positional_Encoding, self).__init__()
        self.device = device
        self.pe = torch.tensor([[pos / (10000.0 ** (i // 2 * 2.0 / embed)) for i in range(embed)] for pos in range(pad_size)])
        self.pe[:, 0::2] = np.sin(self.pe[:, 0::2])
        self.pe[:, 1::2] = np.cos(self.pe[:, 1::2])
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = x + nn.Parameter(self.pe, requires_grad=False).to(self.device)
        out = self.dropout(out)
        return out
class Scaled_Dot_Product_Attention(nn.Module):
    def __init__(self):
        super(Scaled_Dot_Product_Attention, self).__init__()
    def forward(self, Q, K, V, scale=None):
        attention = torch.matmul(Q, K.permute(0, 2, 1))
        if scale:
            attention = attention * scale
        attention = F.softmax(attention, dim=-1)
        context = torch.matmul(attention, V)
        return context
class Multi_Head_Attention(nn.Module):
    def __init__(self, dim_model, num_head, dropout=0.0):
        super(Multi_Head_Attention, self).__init__()
        self.num_head = num_head
        assert dim_model % num_head == 0
        self.dim_head = dim_model // self.num_head
        self.fc_Q = nn.Linear(dim_model, num_head * self.dim_head)
        self.fc_K = nn.Linear(dim_model, num_head * self.dim_head)
        self.fc_V = nn.Linear(dim_model, num_head * self.dim_head)
        self.attention = Scaled_Dot_Product_Attention()
        self.fc = nn.Linear(num_head * self.dim_head, dim_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim_model)
    def forward(self, x):
        batch_size = x.size(0)
        Q = self.fc_Q(x)
        K = self.fc_K(x)
        V = self.fc_V(x)
        Q = Q.view(batch_size * self.num_head, -1, self.dim_head)
        K = K.view(batch_size * self.num_head, -1, self.dim_head)
        V = V.view(batch_size * self.num_head, -1, self.dim_head)
        scale = K.size(-1) ** -0.5  
        context = self.attention(Q, K, V, scale)
        context = context.view(batch_size, -1, self.dim_head * self.num_head)
        out = self.fc(context)
        out = self.dropout(out)
        out = out + x  
        out = self.layer_norm(out)
        return out
class Position_wise_Feed_Forward(nn.Module):
    def __init__(self, dim_model, hidden, dropout=0.0):
        super(Position_wise_Feed_Forward, self).__init__()
        self.fc1 = nn.Linear(dim_model, hidden)
        self.fc2 = nn.Linear(hidden, dim_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim_model)
    def forward(self, x):
        out = self.fc1(x)
        out = F.relu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = out + x 
        out = self.layer_norm(out)
        return out
def peptide_tokenizer(peptide):
    #need to remove "X", "B", "Z", "U", "O"
    pattern =  "(G|A|L|M|F|W|K|Q|E|S|P|V|I|C|Y|H|R|N|D|T)"
    regezz = re.compile(pattern)
    tokens = [token for token in regezz.findall(peptide)]
    assert peptide == ''.join(tokens), ("{} could not be joined".format(peptide))
    return tokens
def encode_seq(sequence, max_len, char_dict):
    "Converts tokenized sequences to list of token ids"
    for i in range(max_len - len(sequence)):
        if i == 0:
            sequence.append('<end>')
        else:
            sequence.append('_')
    seq_vec = [char_dict[c] for c in sequence]
    return seq_vec
def vae_data_gen(data, max_len=63, char_dict=w2i):
    seq_list = data[:,0] 
    seq_list = [peptide_tokenizer(x) for x in seq_list]     
    encoded_data = torch.empty((len(seq_list), max_len+1))
    for j, seq in enumerate(seq_list):
        encoded_seq = encode_seq(seq, max_len, char_dict)
        encoded_seq = [0] + encoded_seq
        encoded_data[j,:] = torch.tensor(encoded_seq)
    return encoded_data
class MyDataset_class(Dataset):
    def __init__(self,pos_path,neg_path):
        super().__init__()
        self.pos_data = pd.read_csv(pos_path,header=None)
        self.neg_data = pd.read_csv(neg_path,header=None)
        self.pos_num = len(self.pos_data)
        self.neg_num = len(self.neg_data)
        self.pos_data = self.pos_data.values.tolist()
        self.neg_data = self.neg_data.values.tolist()
        self.max_length = 64
    def __len__(self):
        return  self.pos_num + self.neg_num
    def __getitem__(self, index):
        if self.pos_num > index:
            seq = self.pos_data[index]
            act = 0
        else:
            seq = self.neg_data[index-self.pos_num]
            act = 1
        seq_list = peptide_tokenizer(seq[0])
        encoded_seq = encode_seq(seq_list, self.max_length - 1, w2i)
        encoded_seq = [0] + encoded_seq
        return torch.tensor(encoded_seq),act
# class MyDataset_mic(Dataset):
#     def __init__(self,data_path):
#         self.data = pd.read_csv(data_path,header=None,sep="_")
#         self.num_data = len(self.data)
#         self.data = pd.read_csv(data_path,header=None,sep="_").iloc
#         self.max_length = 64
#     def __len__(self):
#         return self.num_data
#     def __getitem__(self, index):
#         seq = self.data[index,0]
#         act = (float(self.data[index,1])-6) * -1
#         seq_list = peptide_tokenizer(seq[0])
#         encoded_seq = encode_seq(seq_list, self.max_length - 1, w2i)
#         encoded_seq = [0] + encoded_seq
#         return torch.tensor(encoded_seq),act



if __name__ == "__main__":

    model = TransformerModel().cuda()
    a = torch.randint(1,10,[32,64]).cuda().float()
    lr = 0.000001
    num_epochs = 150

    os.makedirs(f"./Model_checkpoint/Transformer_class",exist_ok=True)
    all_data = MyDataset_class("train_pos","neg_train")
    train_num = int(len(all_data) * 0.85)
    val_num = int((len(all_data) - train_num))
    train_set, val_set = random_split(all_data,[train_num, val_num])
    test_set = MyDataset_class("test_pos","neg_test")
    train_loader = DataLoader(
        dataset=train_set,
        batch_size=512,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        dataset=val_set,
        batch_size=256,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=256,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )
    print(f"Train set     : {train_num}")
    print(f"Val set       : {val_num}")
    print(f"Test set      : {len(test_set)}")
    print(f"Learning_rate : {lr}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr = lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.99)
    best_acc_val = 0
    for epoch in range(num_epochs):
        model.train()
        losses = []
        start_time = time.time()
        for i, (data, labels) in enumerate(train_loader):
            output = model(data.cuda())
            loss = F.cross_entropy(output,labels.cuda())
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        train_loss = np.array(losses).mean()
        model.eval()
        losses = []
        predict_all = np.array([], dtype=int)
        labels_all = np.array([], dtype=int)
        for i, (data, labels) in enumerate(val_loader):
            output = model(data.cuda())
            loss = F.cross_entropy(output,labels.cuda())
            losses.append(loss.item())
            predic = torch.max(output.data, 1)[1].cpu().numpy()
            labels_all = np.append(labels_all, labels)
            predict_all = np.append(predict_all, predic)
        val_loss = np.array(losses).mean()
        val_acc = metrics.accuracy_score(labels_all,predict_all)
        val_report = metrics.classification_report(labels_all, predict_all, target_names=["AMP","NAMP"], digits=4)
        val_confusion = metrics.confusion_matrix(labels_all, predict_all)
        losses = []
        predict_all = np.array([], dtype=int)
        labels_all = np.array([], dtype=int)
        for i, (data, labels) in enumerate(test_loader):
            output = model(data.cuda())
            loss = F.cross_entropy(output,labels.cuda())
            losses.append(loss.item())
            predic = torch.max(output.data, 1)[1].cpu().numpy()
            labels_all = np.append(labels_all, labels)
            predict_all = np.append(predict_all, predic)
        test_loss = np.array(losses).mean()
        test_acc = metrics.accuracy_score(labels_all,predict_all)
        test_report = metrics.classification_report(labels_all, predict_all, target_names=["AMP","NAMP"], digits=4)
        test_confusion = metrics.confusion_matrix(labels_all, predict_all)
        if val_acc > best_acc_val:
            best_acc_val = val_acc
            torch.save(model.state_dict(),f"./Model_checkpoint/Transformer_class/best_model.pth")
            with open(f"./Model_checkpoint/Transformer_class/model_data","w") as wf:
                wf.write(f"Epoch : {epoch}\nTrain loss : {train_loss}\nVal loss : {val_loss}\nTest loss : {test_loss}\nVal acc : {val_acc}\nTest acc : {test_acc}\n")
                wf.write(f"************************  Val set  ************************\n")
                wf.write(f"{val_report}")
                wf.write("\n")
                wf.write(f"{val_confusion}")
                wf.write("\n")
                wf.write(f"************************  Test set  ************************\n")
                wf.write(f"{test_report}")
                wf.write("\n")
                wf.write(f"{test_confusion}")
                wf.write("\n")
        print(f"Epoch : {epoch}  Train loss : {train_loss}  Val loss : {val_loss}  Test loss : {test_loss}  Val acc : {val_acc}  Test acc : {test_acc}")

# if __name__ == "__main__":
#     import numpy as np
#     from scipy.stats import pearsonr
#     from sklearn.metrics import r2_score
#     from sklearn.metrics import mean_squared_error
#     from sklearn.metrics import mean_absolute_error

#     model = TransformerModel(num_classes=1).cuda()
#     lr = 0.000001
#     num_epochs = 150


#     os.makedirs(f"./Model_checkpoint/Transformer_mic",exist_ok=True)
#     all_data = MyDataset_mic("train_mic")
#     train_num = int(len(all_data) * 0.85)
#     val_num = int((len(all_data) - train_num))
#     train_set, val_set = random_split(all_data,[train_num, val_num])
#     test_set = MyDataset_mic("test_mic")
#     train_loader = DataLoader(
#         dataset=train_set,
#         batch_size=512,
#         shuffle=True,
#         drop_last=True,
#         num_workers=0,
#         pin_memory=True
#     )
#     val_loader = DataLoader(
#         dataset=val_set,
#         batch_size=256,
#         shuffle=True,
#         drop_last=True,
#         num_workers=0,
#         pin_memory=True
#     )
#     test_loader = DataLoader(
#         dataset=test_set,
#         batch_size=256,
#         shuffle=True,
#         drop_last=True,
#         num_workers=0,
#         pin_memory=True
#     )
#     print(f"Train set     : {train_num}")
#     print(f"Val set       : {val_num}")
#     print(f"Test set      : {len(test_set)}")
#     print(f"Learning_rate : {lr}")
#     criterion = nn.MSELoss()
#     optimizer = torch.optim.Adam(model.parameters(),lr = lr)
#     # optimizer = torch.optim.SGD(model.parameters(),lr = lr)
#     scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.99)
#     best_R_val = 0
#     for epoch in range(num_epochs):
#         model.train()
#         losses = []
#         start_time = time.time()
#         for i, (data, labels) in enumerate(train_loader):
#             output = model(data.cuda())
#             loss = F.mse_loss(output,labels.float().unsqueeze(-1).cuda())
#             loss.backward()
#             optimizer.step()
#             losses.append(loss.item())
#         scheduler.step()
#         train_loss = np.array(losses).mean()
#         model.eval()
#         losses = []
#         predict_all = np.array([], dtype=float)
#         labels_all = np.array([], dtype=float)
#         for i, (data, labels) in enumerate(val_loader):
#             output = model(data.cuda())
#             loss = F.mse_loss(output,labels.float().unsqueeze(-1).cuda())
#             losses.append(loss.item())
#             labels_all = np.append(labels_all, labels)
#             predict_all = np.append(predict_all, output.detach().cpu().squeeze(-1))
#         val_loss    = np.array(losses).mean()
#         val_R       = np.corrcoef(predict_all, labels_all)[0][1]
#         val_R2      = r2_score(predict_all, labels_all)
#         val_MSE     = mean_squared_error(predict_all, labels_all)
#         val_RMSE    = np.sqrt(mean_squared_error(predict_all, labels_all))
#         val_MAE     = mean_absolute_error(predict_all, labels_all)
#         losses = []
#         predict_all = np.array([], dtype=int)
#         labels_all = np.array([], dtype=int)
#         for i, (data, labels) in enumerate(test_loader):
#             output = model(data.cuda())
#             loss = F.mse_loss(output,labels.float().unsqueeze(-1).cuda())
#             losses.append(loss.item())
#             labels_all = np.append(labels_all, labels)
#             predict_all = np.append(predict_all, output.detach().cpu().squeeze(-1))
#         test_loss    = np.array(losses).mean()
#         test_R       = pearsonr(predict_all, labels_all)[0]
#         test_R2      = r2_score(predict_all, labels_all)
#         test_MSE     = mean_squared_error(predict_all, labels_all)
#         test_RMSE    = np.sqrt(mean_squared_error(predict_all, labels_all))
#         test_MAE     = mean_absolute_error(predict_all, labels_all)
#         if val_R > best_R_val:
#             best_R_val = val_R
#             torch.save(model.state_dict(),f"./Model_checkpoint/Transformer_mic/best_model.pth")
#             with open(f"./Model_checkpoint/Transformer_mic/model_data","w") as wf:
#                 wf.write(f"Epoch : {epoch}\nTrain loss : {train_loss}\nVal loss : {val_loss}\nTest loss : {test_loss}\nVal R : {val_R}\nTest R : {test_R}\n")
#                 wf.write(f"************************  Val set  ************************\n")
#                 wf.write(f"Val R    : {val_R}\n")
#                 wf.write(f"Val R2   : {val_R2}\n")
#                 wf.write(f"Val MSE  : {val_MSE}\n")
#                 wf.write(f"Val RMSE : {val_RMSE}\n")
#                 wf.write(f"Val MAE  : {val_MAE}\n")
#                 wf.write(f"************************  Test set  ************************\n")
#                 wf.write(f"Test R    : {test_R}\n")
#                 wf.write(f"Test R2   : {test_R2}\n")
#                 wf.write(f"Test MSE  : {test_MSE}\n")
#                 wf.write(f"Test RMSE : {test_RMSE}\n")
#                 wf.write(f"Test MAE  : {test_MAE}\n")
#         print(f"Epoch : {epoch}  Train loss : {train_loss}  Val loss : {val_loss}  Test loss : {test_loss}  Val R : {val_R}  Test R : {test_R}")

