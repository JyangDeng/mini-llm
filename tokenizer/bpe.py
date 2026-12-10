"""Byte-level BPE 分词器（从零实现）。

三个设计要点：

1. 以 UTF-8 字节为基座：词表前 256 个 id 直接对应 0x00-0xFF，
   任何字符串都能无损表示，不存在 OOV；代价是中文一个汉字至少 3 个 token。
2. merges 列表的顺序就是 rank 顺序，encode 时按学习顺序重放合并。
3. 并列频次用 (count, pair) 排序做确定性 tie-break，
   保证同一语料训练两次得到同一张 merge 表——否则结果依赖 dict 插入顺序，不可复现。
"""


def get_pair_counts(ids):
    """统计相邻 id 对的出现次数。"""
    counts = {}

    for a, b in zip(ids, ids[1:]):
        pair = (a, b)
        counts[pair] = counts.get(pair, 0) + 1

    return counts


def merge_pair(ids, pair, new_id):
    """把序列中所有出现的 pair 替换成 new_id。"""
    new_ids = []

    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1

    return new_ids


class BPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}

    def train(self, text, vocab_size, verbose=False):
        """在 text 上学习 merge 规则，直到词表达到 vocab_size。

        vocab_size 必须 >= 256（字节基座本身的大小）。
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256

        for i in range(num_merges):
            pair_counts = get_pair_counts(ids)
            if not pair_counts:
                break

            # 先比频次，再比 pair 本身，保证并列时结果确定
            best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
            new_id = 256 + i

            ids = merge_pair(ids, pair=best_pair, new_id=new_id)
            self.merges.append((best_pair, new_id))
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            if verbose:
                print(f"merge{i + 1}: {best_pair} -> {new_id}, count: {pair_counts[best_pair]}")

    def encode(self, text):
        """按学习顺序重放 merge 规则。

        复杂度 O(len(merges) * len(ids))——教学规模够用，
        生产实现会用 rank 优先队列或 trie。
        """
        ids = list(text.encode("utf-8"))

        for pair, new_id in self.merges:
            ids = merge_pair(ids, pair=pair, new_id=new_id)

        return ids

    def decode(self, ids, errors="strict"):
        """把 id 序列还原成字符串。

        默认 errors="strict"：非法字节序列直接抛异常，而不是静默替换成 U+FFFD。
        数据损坏必须能被看见，否则训练管线里的脏数据会一路带到模型里。
        """
        token_bytes = b"".join(self.vocab[token_id] for token_id in ids)
        return token_bytes.decode("utf-8", errors=errors)


if __name__ == "__main__":
    tokenizer = BPETokenizer()

    training_text = """
    hello hello hello hello
    transformer transformer transformer
    machine learning machine learning
    你好你好你好
    """

    tokenizer.train(training_text, vocab_size=280, verbose=True)

    text = "hello transformer 你好"
    ids = tokenizer.encode(text)

    print("\nOriginal:", text)
    print("Token IDs:", ids)
    print("Decoded:", tokenizer.decode(ids))
