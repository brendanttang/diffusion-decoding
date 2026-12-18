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
