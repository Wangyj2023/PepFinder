from torch import nn
import pickle
import torch.nn.functional as F

from model.Transformer import MyDataset_class
import torch
from torch.utils.data import DataLoader, random_split
import time
import os
from sklearn import metrics
import numpy as np

with open('params/peptide_vocab.pkl', 'rb') as f:
    w2i = pickle.load(f)
class CNNModel(nn.Module):
    def __init__(self,num_classes = 2):
        super(CNNModel, self).__init__()
        n_vocab = len(w2i)
        embeding_dim = 128
        conv_num = 256
        num_classes = num_classes
        self.embedding = nn.Embedding(n_vocab, embeding_dim, padding_idx=w2i["_"])
        self.conv_region = nn.Conv2d(1, conv_num, (3, embeding_dim), stride=1)
        self.conv = nn.Conv2d(conv_num, conv_num, (3, 1), stride=1)
        self.max_pool = nn.MaxPool2d(kernel_size=(3, 1), stride=2)
        self.padding1 = nn.ZeroPad2d((0, 0, 1, 1))  # top bottom
        self.padding2 = nn.ZeroPad2d((0, 0, 0, 1))  # bottom
        self.relu = nn.ReLU()
        self.fc = nn.Linear(conv_num, num_classes)

    def forward(self, x):
        # x = x[0]
        x = self.embedding(x)
        x = x.unsqueeze(1)              # [batch_size, 250, seq_len, 1]
        x = self.conv_region(x)         # [batch_size, 250, seq_len-3+1, 1]
        x = self.padding1(x)            # [batch_size, 250, seq_len, 1]
        x = self.relu(x)
        x = self.conv(x)                # [batch_size, 250, seq_len-3+1, 1]
        x = self.padding1(x)            # [batch_size, 250, seq_len, 1]
        x = self.relu(x)
        x = self.conv(x)                # [batch_size, 250, seq_len-3+1, 1]
        while x.size()[2] > 2:
            x = self._block(x)
        x = x.squeeze()                 # [batch_size, num_filters(250)]
        x = self.fc(x)
        return x
    def _block(self, x):
        x = self.padding2(x)
        px = self.max_pool(x)
        x = self.padding1(px)
        x = F.relu(x)
        x = self.conv(x)
        x = self.padding1(x)
        x = F.relu(x)
        x = self.conv(x)
        # Short Cut
        x = x + px
        return x


if __name__ == "__main__":

    model = CNNModel().cuda()
    a = torch.randint(1,10,[32,64]).cuda().float()
    lr = 0.00001
    num_epochs = 150

    os.makedirs(f"./Model_checkpoint/CNN_class",exist_ok=True)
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
            torch.save(model.state_dict(),f"./Model_checkpoint/CNN_class/best_model.pth")
            with open(f"./Model_checkpoint/CNN_class/model_data","w") as wf:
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


