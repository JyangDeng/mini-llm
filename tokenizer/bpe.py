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

if __name__ == "__main__":
    ids = [1,2,1,2,1,2]

    counts = get_pair_counts(ids)

    print(counts)

    ids = [1, 2, 1, 2, 3]

    result = merge_pair(
        ids,
        pair=(1, 2),
        new_id=100,
    )

    print(result)