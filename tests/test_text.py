from data.text import TextTokenizer, Vocabulary


def test_vocabulary_round_trip(tmp_path):
    tokenizer = TextTokenizer(mode="auto", lowercase=True)
    vocab = Vocabulary.build(
        ["Chicken with rice", "Chicken and vegetables"],
        tokenizer,
        min_frequency=1,
    )
    encoded = vocab.encode("Chicken with rice", max_length=8)
    assert encoded[0] == vocab.bos_id
    assert encoded[-1] == vocab.eos_id
    assert vocab.decode_text(encoded) == "chicken with rice"
    path = tmp_path / "vocab.json"
    vocab.save(path)
    restored = Vocabulary.load(path)
    assert restored.token_to_id == vocab.token_to_id


def test_chinese_auto_tokenization():
    tokenizer = TextTokenizer(mode="auto", lowercase=True)
    vocab = Vocabulary.build(["盘中有鸡肉"], tokenizer, min_frequency=1)
    encoded = vocab.encode("盘中有鸡肉")
    assert vocab.decode_text(encoded) == "盘中有鸡肉"
