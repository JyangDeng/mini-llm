import torch

from model.embedding import TokenEmbedding


def test_token_embedding():

    vocab_size = 300
    embedding_dim = 64

    embedding = TokenEmbedding(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim
    )

    x = torch.tensor([
        [10, 20, 30, 40],
        [50, 60, 70, 80]
    ])

    output = embedding(x)

    print("x shape:", x.shape)
    print("output shape:", output.shape)

    assert output.shape == (2, 4, 64)