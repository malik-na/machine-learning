import argparse
import importlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

from .config import DATA_RAW_DIR, ENGLISH_WORDS_PATH, NON_ENGLISH_WORDS_PATH
from .live_corpus import fetch_live_word_augment


DEFAULT_NON_ENGLISH_LANGS = [
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "nl",
    "sv",
    "da",
    "no",
    "fi",
    "pl",
    "cs",
    "ro",
    "hu",
    "tr",
    "ru",
    "uk",
    "ar",
    "fa",
    "hi",
    "bn",
    "ja",
    "ko",
    "zh",
]


def _is_valid_word(word: str) -> bool:
    word = word.strip().lower()
    if len(word) < 2 or len(word) > 30:
        return False
    if not any(ch.isalpha() for ch in word):
        return False
    return all(ch.isalpha() or ch in {"'", "-"} for ch in word)


def _script_bucket(ch: str) -> str:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "UNKNOWN"
    for bucket in (
        "LATIN",
        "CYRILLIC",
        "ARABIC",
        "DEVANAGARI",
        "BENGALI",
        "HAN",
        "HIRAGANA",
        "KATAKANA",
        "HANGUL",
        "GREEK",
        "HEBREW",
    ):
        if bucket in name:
            return bucket
    return "OTHER"


def _is_mixed_script_word(word: str) -> bool:
    buckets = {_script_bucket(ch) for ch in word if ch.isalpha()}
    return len(buckets) > 1


def _dedupe_keep_order(words: list[str]) -> list[str]:
    seen = set()
    out = []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _load_top_words(lang: str, n: int) -> list[str]:
    wordfreq = importlib.import_module("wordfreq")
    words = wordfreq.top_n_list(lang, n, wordlist="best")
    cleaned = [w.strip().lower() for w in words if _is_valid_word(w)]
    return _dedupe_keep_order(cleaned)


def build_wordfreq_dataset(
    english_count: int,
    non_english_per_lang: int,
    non_english_langs: list[str],
    strict_english: bool = True,
    drop_overlap_both: bool = True,
    live_augment: bool = False,
    live_english_pages: int = 4,
    live_non_english_pages: int = 2,
    live_non_english_langs_per_run: int = 6,
    live_min_words_per_lang: int = 20,
    live_seed_data: dict | None = None,
    english_out: Path = ENGLISH_WORDS_PATH,
    non_english_out: Path = NON_ENGLISH_WORDS_PATH,
    metadata_out: Path | None = None,
) -> dict:
    english_words = _load_top_words("en", english_count)
    base_english_vocab = set(english_words)

    raw_non_english_by_lang: dict[str, list[str]] = {}
    for lang in non_english_langs:
        raw_non_english_by_lang[lang] = _load_top_words(lang, non_english_per_lang)

    live_meta = {
        "enabled": live_augment,
        "english_added": 0,
        "non_english_added": 0,
        "selected_non_english_langs": [],
        "fetch_successes": 0,
        "fetch_failures": 0,
        "english_filtered_out": 0,
        "non_english_filtered_out": 0,
        "langs_skipped_low_contribution": [],
    }

    if live_augment:
        if live_seed_data is not None:
            live_data = {
                "english_words": list(live_seed_data.get("english_words", [])),
                "non_english_words_by_lang": dict(live_seed_data.get("non_english_words_by_lang", {})),
                "selected_non_english_langs": list(live_seed_data.get("selected_non_english_langs", [])),
                "fetch_successes": int(live_seed_data.get("fetch_successes", 0)),
                "fetch_failures": int(live_seed_data.get("fetch_failures", 0)),
            }
        else:
            live_data = fetch_live_word_augment(
                non_english_langs=non_english_langs,
                english_pages=live_english_pages,
                non_english_pages=live_non_english_pages,
                non_english_langs_per_run=live_non_english_langs_per_run,
            )

        raw_live_english = [w.strip().lower() for w in live_data["english_words"]]
        filtered_live_english = [w for w in raw_live_english if _is_valid_word(w) and not _is_mixed_script_word(w)]
        english_filtered_out = max(len(raw_live_english) - len(filtered_live_english), 0)

        filtered_live_non_english_by_lang: dict[str, list[str]] = {}
        non_english_filtered_out = 0
        skipped_low_contribution: list[str] = []
        for lang, words in live_data["non_english_words_by_lang"].items():
            raw_words = [w.strip().lower() for w in words]
            filtered_words = [w for w in raw_words if _is_valid_word(w) and not _is_mixed_script_word(w)]
            non_english_filtered_out += max(len(raw_words) - len(filtered_words), 0)
            if len(filtered_words) < live_min_words_per_lang:
                skipped_low_contribution.append(lang)
                continue
            filtered_live_non_english_by_lang[lang] = filtered_words

        live_non_english_vocab = set()
        for words in filtered_live_non_english_by_lang.values():
            live_non_english_vocab.update(words)

        overlap = set(filtered_live_english).intersection(live_non_english_vocab)
        if overlap:
            filtered_live_english = [w for w in filtered_live_english if w not in overlap]
            for lang, words in list(filtered_live_non_english_by_lang.items()):
                filtered_live_non_english_by_lang[lang] = [w for w in words if w not in overlap]

        english_words.extend(filtered_live_english)

        added_non_english = 0
        for lang, words in filtered_live_non_english_by_lang.items():
            live_non_english_words = [w for w in words if w not in base_english_vocab]
            raw_non_english_by_lang.setdefault(lang, [])
            raw_non_english_by_lang[lang].extend(live_non_english_words)
            added_non_english += len(live_non_english_words)

        live_meta = {
            "enabled": True,
            "english_added": len(filtered_live_english),
            "non_english_added": added_non_english,
            "selected_non_english_langs": live_data["selected_non_english_langs"],
            "fetch_successes": live_data["fetch_successes"],
            "fetch_failures": live_data["fetch_failures"],
            "english_filtered_out": english_filtered_out,
            "non_english_filtered_out": non_english_filtered_out,
            "langs_skipped_low_contribution": skipped_low_contribution,
        }

    english_words = _dedupe_keep_order(english_words)
    for lang in list(raw_non_english_by_lang.keys()):
        raw_non_english_by_lang[lang] = _dedupe_keep_order(raw_non_english_by_lang[lang])

    if strict_english:
        non_english_vocab = set()
        for words in raw_non_english_by_lang.values():
            non_english_vocab.update(words)
        english_words = [w for w in english_words if w not in non_english_vocab]

    english_set = set(english_words)

    non_english_words: list[str] = []
    per_lang_counts: dict[str, int] = defaultdict(int)

    for lang in non_english_langs:
        lang_words = raw_non_english_by_lang[lang]
        lang_words = [w for w in lang_words if w not in english_set]
        per_lang_counts[lang] = len(lang_words)
        non_english_words.extend(lang_words)

    non_english_words = _dedupe_keep_order(non_english_words)

    overlap_removed = 0
    if drop_overlap_both:
        non_english_set = set(non_english_words)
        overlap = english_set.intersection(non_english_set)
        if overlap:
            overlap_removed = len(overlap)
            english_words = [w for w in english_words if w not in overlap]
            non_english_words = [w for w in non_english_words if w not in overlap]

    english_out.parent.mkdir(parents=True, exist_ok=True)
    english_out.write_text("\n".join(english_words) + "\n", encoding="utf-8")
    non_english_out.write_text("\n".join(non_english_words) + "\n", encoding="utf-8")

    metadata = {
        "source": "wordfreq top_n_list(wordlist='best') + wikimedia random summary",
        "english_count_requested": english_count,
        "english_count_written": len(english_words),
        "non_english_per_lang_requested": non_english_per_lang,
        "strict_english": strict_english,
        "drop_overlap_both": drop_overlap_both,
        "overlap_removed": overlap_removed,
        "non_english_languages": non_english_langs,
        "non_english_count_written": len(non_english_words),
        "non_english_per_lang_written": dict(per_lang_counts),
        "live_augment": live_meta,
        "english_output": str(english_out),
        "non_english_output": str(non_english_out),
    }

    if metadata_out is not None:
        metadata_out.parent.mkdir(parents=True, exist_ok=True)
        metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build free word dataset from wordfreq")
    parser.add_argument("--english-count", type=int, default=100000)
    parser.add_argument("--non-english-per-lang", type=int, default=6000)
    parser.add_argument("--langs", nargs="*", default=DEFAULT_NON_ENGLISH_LANGS)
    parser.add_argument(
        "--strict-english",
        action="store_true",
        default=True,
        help="Remove words from English list if they appear in any non-English list",
    )
    parser.add_argument(
        "--no-strict-english",
        action="store_false",
        dest="strict_english",
        help="Allow overlap words to remain in English list",
    )
    parser.add_argument("--drop-overlap-both", action="store_true", default=True)
    parser.add_argument("--keep-overlap-both", action="store_false", dest="drop_overlap_both")
    parser.add_argument("--live-augment", action="store_true")
    parser.add_argument("--live-english-pages", type=int, default=4)
    parser.add_argument("--live-non-english-pages", type=int, default=2)
    parser.add_argument("--live-non-english-langs-per-run", type=int, default=6)
    parser.add_argument("--live-min-words-per-lang", type=int, default=20)
    parser.add_argument("--english-out", type=Path, default=ENGLISH_WORDS_PATH)
    parser.add_argument("--non-english-out", type=Path, default=NON_ENGLISH_WORDS_PATH)
    parser.add_argument("--metadata-out", type=Path, default=DATA_RAW_DIR / "dataset_metadata.json")
    args = parser.parse_args()

    metadata = build_wordfreq_dataset(
        english_count=args.english_count,
        non_english_per_lang=args.non_english_per_lang,
        non_english_langs=args.langs,
        strict_english=args.strict_english,
        drop_overlap_both=args.drop_overlap_both,
        live_augment=args.live_augment,
        live_english_pages=args.live_english_pages,
        live_non_english_pages=args.live_non_english_pages,
        live_non_english_langs_per_run=args.live_non_english_langs_per_run,
        live_min_words_per_lang=args.live_min_words_per_lang,
        english_out=args.english_out,
        non_english_out=args.non_english_out,
        metadata_out=args.metadata_out,
    )

    print("Dataset created from wordfreq")
    print(f"English words: {metadata['english_count_written']}")
    print(f"Non-English words: {metadata['non_english_count_written']}")
    print(f"English file: {metadata['english_output']}")
    print(f"Non-English file: {metadata['non_english_output']}")


if __name__ == "__main__":
    main()
