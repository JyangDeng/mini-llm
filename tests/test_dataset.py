from tokenizer.bpe import BPETokenizer
from data.dataset import TextDataset


def test_dataset():

    text = "hello hello hello hello"

    tokenizer = BPETokenizer()

    tokenizer.train(
        text,
        vocab_size=260
    )

    dataset = TextDataset(
        text=text,
        tokenizer=tokenizer,
        seq_len=4
    )

    x, y = dataset[0]

    assert len(x) == 4
    assert len(y) == 4

    # y 应该等于 x 向右移动一格后的结果
    assert x[1:].tolist() == y[:-1].tolist()