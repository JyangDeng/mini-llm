from torch.utils.data import DataLoader

from tokenizer.bpe import BPETokenizer
from data.dataset import TextDataset

# 读取训练文本

with open("data/train.txt","r",encoding="utf-8") as f:
    text = f.read()

# 创建并训练Tokenizer

tokenizer = BPETokenizer()

tokenizer.train(
    text,
    vocab_size=300
)

# 创建Dataset

dataset = TextDataset(
    text=text,
    tokenizer=tokenizer,
    seq_len=16
)

# 创建DataLoader

dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

# 取出一个batch

x,y = next(iter(dataloader))

# 查看结果

print("x shape:", x.shape)
print("y shape:", y.shape)

print()

print("x:")
print(x)
print("y:")
print(y)