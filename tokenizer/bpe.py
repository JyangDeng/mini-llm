def get_pair_counts(ids):
    counts = {}

    for a,b in zip(ids,ids[1:]):
        pair = (a,b)
        counts[pair] = counts.get(pair,0)+1

    return counts

class BPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}

if __name__ == "__main__":
    ids = [1,2,1,2,1,2]

    counts = get_pair_counts(ids)

    print(counts)