import torch

from torch.utils.data import Dataset

class TextDataset(Dataset):
    def __init__(self,text,tokenizer,seq_len=128):
        self.tokens = tokenizer.encode(text)
        self.seq_len = seq_len

    def __len__(self):
        return max(0,len(self.tokens)-self.seq_len)

    def __getitem__(self,index):
        x=self.tokens[index:index+self.seq_len]
        y=self.tokens[index+1:index+self.seq_len+1]

        x=torch.tensor(x,dtype=torch.long)
        y=torch.tensor(y,dtype=torch.long)

        return x, y