"""Reading log lines and writing tokens."""

from src.generate_data import generate_dataset
from src.normalize import normalize_log, parse_log
from src.tokenizer import SEP, BPETokenizer


def test_three_syntaxes_are_read_the_same_way():
    for line in ("[BAT_CRIT] BAT_VOLT=9.30V ALT=120m | TS:14:45:22",
                 "BAT_CRIT; BAT_VOLT: 9.30 V, ALT: 120 m; ts: 14:45:22",
                 '{"event": "BAT_CRIT", "BAT_VOLT": 9.30, "ALT": 120, "ts": "14:45:22"}'):
        parsed = parse_log(line)
        assert parsed.codes == ["BAT_CRIT"]
        assert parsed.fields == {"BAT_VOLT": "9.30", "ALT": "120"}


def test_unreadable_lines_are_rejected():
    for line in ("", "hello world", "[BAT_CRIT] BAT_V#LT=9.36V", "[BAT_CRIT] BAT_VOLT=9.3V ALT=120",
                 '{"BAT_VOLT": 9.3'):
        assert parse_log(line) is None


def test_letters_units_and_spaces_are_repaired():
    assert normalize_log("[temp_high]  TEMP_CPU=83.0degC") == "[TEMP_HIGH] TEMP_CPU=83.0°C"
    assert normalize_log("KRÄ°TÄ°K") == "KRİTİK"


def test_tokenizer_keeps_the_text_and_single_digits():
    texts = [text for record in generate_dataset(1000, seed=1) for text in (record["log"], record["target"])]
    tokenizer = BPETokenizer.train(texts, vocab_size=600, min_frequency=10)
    for text in texts:
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert not [token for token in tokenizer.tokens if len(token) > 1 and any(char.isdecimal() for char in token)]
    assert SEP not in tokenizer.encode("<SEP>")  # typed by a user
