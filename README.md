# mini-llm

从零实现语言模型**输入管线**：字节级 BPE 分词器 → 下一词元预测数据集 → 批加载 → 词嵌入。

关注点是「数据进模型之前」这一段，而不是模型结构本身。

---

## 目录结构

```
.
├── tokenizer/
│   └── bpe.py              字节级 BPE：训练 / 编码 / 解码
├── data/
│   ├── dataset.py          TextDataset：滑动窗口切分 (x, y)
│   └── train.txt           训练语料
├── model/
│   └── embedding.py        TokenEmbedding：nn.Embedding 封装
├── training/
│   └── inspect_data.py     打印一个 batch 的形状，检查管线是否打通
├── tests/
│   ├── test_bpe.py         往返一致性
│   ├── test_dataset.py     x / y 是否错位对齐
│   └── test_embedding.py   嵌入层输出维度
└── scripts/
    └── check_device.py     检查 PyTorch 版本与 MPS 可用性
```

---

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m tests.test_bpe           # 或直接跑下面的 pytest
pytest -q
```

单看分词器行为（不依赖 torch）：

```bash
python tokenizer/bpe.py
```

检查设备：

```bash
python scripts/check_device.py
```

查看一个 batch 的真实形状：

```bash
python training/inspect_data.py
```

---

## 设计要点

### 1. 为什么用字节级而不是字符级

词表前 256 个 id 直接对应 UTF-8 的 0x00–0xFF：

```python
self.vocab = {i: bytes([i]) for i in range(256)}
ids = list(text.encode("utf-8"))
```

任何字符串都能无损表示，**不存在 OOV**。代价是长度换取覆盖率——一个常用汉字 UTF-8 占 3 字节，起始就是 3 个 token；emoji 和生僻字同样能处理，按字符切则会把多码点 emoji 切碎。

### 2. 确定性 tie-break

```python
best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
```

先比频次，再比 pair 本身。不加这一层，并列频次时取哪一对取决于 `dict` 的插入顺序，**同一语料训练两次可能得到不同的 merge 表**，训练就不可复现。

### 3. 滑动窗口

`TextDataset` 用 stride = 1 切分：`x = tokens[i:i+L]`，`y = tokens[i+1:i+L+1]`，`__len__ = len(tokens) - L`。

好处是一个 epoch 覆盖所有位置；坏处是相邻样本重叠 `L-1`，高度相关，等效于把 epoch 放大了 `L` 倍。语料更大时应改用更大 stride 或随机起点采样。

### 4. 解码失败要能被看见

`decode` 默认 `errors="strict"`。非法字节序列直接抛异常，而不是静默替换成 `�`——数据损坏必须暴露在测试阶段，而不是一路带进模型。

---

## 测试覆盖

| 用例 | 验证什么 |
|---|---|
| `test_round_trip` | `decode(encode(s)) == s`，含中英混排、`Transformer!`、`😊` |
| `test_dataset` | 断言 `x[1:] == y[:-1]`，即 y 确实是 x 右移一位 |
| `test_embedding` | `(2, 4)` 的 id 张量 → `(2, 4, 64)` 的嵌入输出 |

第二个断言比逐个比对数值更本质：它验证的是语言模型训练目标本身的定义。

---

## 已知限制

- 没有特殊 token（BOS / EOS / PAD / UNK）
- `merges` 没有持久化，每次使用都要重新训练
- `encode` 复杂度为 O(len(merges) × len(ids))，没有用 rank 优先队列或 trie
- 只做到嵌入层，注意力、位置编码、训练循环不在本模块范围内
