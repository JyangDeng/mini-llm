from tokenizer.bpe import BPETokenizer

def test_round_trip():
    tokenizer = BPETokenizer()

    corpus = """
    hello world
    你好世界
    transformer
    """

    tokenizer.train(
        corpus,
        vocab_size=280,
    )

    samples = [
        "hello",
        "你好",
        "hello 世界",
        "Transformer!",
        "😊"
    ]

    for text in samples:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        assert decoded == text