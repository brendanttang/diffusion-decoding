from diffusion_decoding import data

def test_vocab():
    assert data.VOCAB == ["high", "card", "one", "pair", "two", "three", "kind", "plain", "straight", "flush", "full", "house", "four", "royal", "alice", "bob", "carol", "dave", "has", "beats", "loses", ".", "[MASK]"]

def test_stoi():
    for i in range(data.VOCAB_SIZE):
        assert data.STOI[data.VOCAB[i]] == i
