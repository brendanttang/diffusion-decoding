from diffusion_decoding import data
import pytest
import torch

def test_vocab():
    assert data.VOCAB == ["high", "card", "one", "pair", "two", "three", "kind", "plain", "straight", "flush", "full", "house", "four", "royal", "alice", "bob", "carol", "dave", "has", "beats", "loses", ".", "[MASK]"]

def test_stoi():
    for i in range(data.VOCAB_SIZE):
        assert data.STOI[data.VOCAB[i]] == i

def test_encode():
    assert data.encode("alice has royal flush") == [14, 18, 13, 9]
    assert data.encode("one two three bob loses") == [2, 4, 5, 15, 20]
    with pytest.raises(KeyError):
        data.encode("mathematics")

def test_decode():
    assert data.decode([14, 18, 13, 9]) == "alice has royal flush"
    assert data.decode(torch.tensor([2, 4, 5, 15, 20])) == "one two three bob loses"

def test_hand_ids():
    assert data.HAND_IDS[9] == (13, 9)

def test_valid_hand():
    assert data.is_valid_hand(data.encode("plain straight"))
    assert not data.is_valid_hand(data.encode("straight plain"))

def test_sample_hands():
    h1 = data.sample_hands(100, torch.Generator().manual_seed(67))
    h2 = data.sample_hands(100, torch.Generator().manual_seed(67))
    assert torch.equal(h1, h2)

def test_invalid_rate():
    assert data.invalid_rate(data.sample_hands(100, torch.Generator().manual_seed(67))) == 0.0
    # assert data.invalid_rate() todo sample sentences

def test_independent_invalid_rate():
    assert data.independent_invalid_rate() == pytest.approx(0.76)

def test_valid_sentence():
    assert data.is_valid_sentence(data.encode("carol has four kind beats two pair ."))
    assert not data.is_valid_sentence(data.encode("bob has one pair beats full house ."))

def test_sample_sentences():
    sentences = data.sample_sentences(100_000, torch.Generator().manual_seed(67))
    assert all(data.is_valid_sentence(row) for row in sentences.tolist())

def test_round_trip():
    for s in ["one pair", "alice has royal flush .", "high [MASK] bob [MASK]"]:
        assert data.decode(data.encode(s)) == s

def test_decode_list_tensor_same():
    assert data.decode([4, 3]) == data.decode(torch.tensor([4, 3]))

def test_decode_does_not_mutate_input():
    ids = [4, 3]
    data.decode(ids)
    assert ids == [4, 3]

def test_all_hands_valid():
    for hand in data.HANDS:
        assert data.is_valid_hand(data.encode(" ".join(hand)))

def test_invalid_hands():
    for text in ["straight plain", "three pair", "card high", "alice bob", "pair", "one pair pair", "high [MASK]"]:
        assert not data.is_valid_hand(data.encode(text))

def test_valid_hand_tensor():
    assert data.is_valid_hand(torch.tensor(data.encode("royal flush")))

def test_sample_hands_shape_dtype_ids():
    h = data.sample_hands(1000, torch.Generator().manual_seed(0))
    assert h.shape == (1000, 2)
    assert h.dtype == torch.long
    assert h.min() >= 0
    assert h.max() <= 21

def test_sample_hands_all_valid():
    h = data.sample_hands(1000, torch.Generator().manual_seed(0))
    for row in h.tolist():
        assert data.is_valid_hand(row)

def test_sample_hands_different_seeds():
    h1 = data.sample_hands(100, torch.Generator().manual_seed(1))
    h2 = data.sample_hands(100, torch.Generator().manual_seed(2))
    assert not torch.equal(h1, h2)

def test_sample_hands_frequencies():
    h = data.sample_hands(100_000, torch.Generator().manual_seed(0))
    for pair in data.HAND_IDS:
        freq = ((h[:, 0] == pair[0]) & (h[:, 1] == pair[1])).float().mean().item()
        assert freq == pytest.approx(0.1, abs=0.005)

def test_invalid_rate_hand_batch():
    batch = torch.tensor([data.encode("one pair"), data.encode("pair one"), data.encode("high card"), data.encode("royal flush")])
    assert data.invalid_rate(batch) == 0.25

def test_invalid_rate_bad_width():
    with pytest.raises(ValueError):
        data.invalid_rate(torch.zeros(4, 3, dtype=torch.long))

def test_invalid_rate_independence():
    g = torch.Generator().manual_seed(0)
    h = data.sample_hands(100_000, g)
    perm = torch.randperm(h.shape[0], generator=g)
    shuffled = torch.stack([h[:, 0], h[perm, 1]], dim=1)
    assert data.invalid_rate(shuffled) == pytest.approx(0.76, abs=0.01)

def test_invalid_rate_sentences():
    s = data.sample_sentences(1000, torch.Generator().manual_seed(0))
    assert data.invalid_rate(s) == 0.0

def test_invalid_rate_sentence_batch():
    batch = torch.tensor([
        data.encode("carol has four kind beats two pair ."),
        data.encode("bob has one pair beats full house ."),
        data.encode("alice has high card loses royal flush ."),
        data.encode("dave has royal flush loses high card ."),
    ])
    assert data.invalid_rate(batch) == 0.5

def test_valid_sentence_loses():
    assert data.is_valid_sentence(data.encode("bob has one pair loses full house ."))

def test_valid_sentence_tensor():
    assert data.is_valid_sentence(torch.tensor(data.encode("carol has four kind beats two pair .")))

def test_invalid_sentences():
    for text in [
        "carol has four kind beats two pair",
        "has has four kind beats two pair .",
        "carol beats four kind beats two pair .",
        "carol has four kind beats two pair has",
        "carol has four bob beats two pair .",
        "carol has four kind beats two bob .",
        "carol has two pair beats two pair .",
        "carol has four kind loses two pair .",
        "carol has two pair beats four kind .",
    ]:
        assert not data.is_valid_sentence(data.encode(text))

def test_sample_sentences_shape_dtype():
    s = data.sample_sentences(1000, torch.Generator().manual_seed(0))
    assert s.shape == (1000, 8)
    assert s.dtype == torch.long

def test_sample_sentences_seeds():
    s1 = data.sample_sentences(100, torch.Generator().manual_seed(1))
    s2 = data.sample_sentences(100, torch.Generator().manual_seed(1))
    s3 = data.sample_sentences(100, torch.Generator().manual_seed(2))
    assert torch.equal(s1, s2)
    assert not torch.equal(s1, s3)

def test_sample_sentences_beats_fraction():
    s = data.sample_sentences(100_000, torch.Generator().manual_seed(0))
    frac = (s[:, 4] == data.STOI["beats"]).float().mean().item()
    assert frac == pytest.approx(0.5, abs=0.01)

def test_sample_sentences_hands_differ():
    s = data.sample_sentences(100_000, torch.Generator().manual_seed(0))
    for row in s.tolist():
        assert row[2:4] != row[5:7]
