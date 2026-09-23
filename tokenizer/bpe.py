def get_pair_counts(ids):
    counts = {}

    for a,b in zip(ids,ids[1:]):
        pair = (a,b)
        counts[pair] = counts.get(pair,0)+1

    return counts

def merge_pair(ids,pair,new_id):
    new_ids = []

    i = 0

    while i < len(ids):
        if(
            i < len(ids) - 1
            and ids[i] == pair[0]
            and ids[i+1] == pair[1]
        ):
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

    def train(self, text, vocab_size):
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        ids = list(text.encode("utf-8"))

        num_merges = vocab_size - 256;

        for i in range(num_merges):
            pair_counts = get_pair_counts(ids)

            if not pair_counts:
                break

            best_pair = max(
                pair_counts,
                key=lambda pair:(pair_counts[pair],pair),
            )

            new_id = 256 + i

            ids = merge_pair(
                ids,
                pair=best_pair,
                new_id=new_id,
            )

            self.merges.append((best_pair,new_id))

            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            print(
                f"merge{i+1}:"
                f" {best_pair} -> {new_id},"
                f" count: {pair_counts[best_pair]},"
            )

    def encode(self,text):
        ids = list(text.encode("utf-8"))

        for pair, new_id in self.merges:
            ids = merge_pair(
                ids,
                pair=pair,
                new_id=new_id,
            )

        return ids

    def decode(self,ids):
        token_bytes = b"".join(
            self.vocab[token_id]
            for token_id in ids
        )

        return token_bytes.decode(
            "utf-8",
            errors="replace",
        )

if __name__ == "__main__":
    tokenizer = BPETokenizer()

    training_text = """
    hello hello hello hello
    transformer transformer transformer
    machine learning machine learning
    你好你好你好
    """

    tokenizer.train(
        training_text,
        vocab_size=280,
    )

    text = "hello transformer 你好"

    ids = tokenizer.encode(text)

    print()
    print("Original:")
    print(text)

    print()
    print("Token IDs:")
    print(ids)

    print()
    print("Decoded:")
    print(tokenizer.decode(ids))