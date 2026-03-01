import json
import random
import urllib.error
import urllib.request


def _is_valid_word(word: str) -> bool:
    word = word.strip().lower()
    if len(word) < 2 or len(word) > 30:
        return False
    if not any(ch.isalpha() for ch in word):
        return False
    return all(ch.isalpha() or ch in {"'", "-"} for ch in word)


def _extract_words(text: str, max_words: int) -> list[str]:
    words: list[str] = []
    seen = set()
    token = []

    for ch in text.lower():
        if ch.isalpha() or ch in {"'", "-"}:
            token.append(ch)
            continue

        if token:
            word = "".join(token)
            token = []
            if _is_valid_word(word) and word not in seen:
                seen.add(word)
                words.append(word)
                if len(words) >= max_words:
                    return words

    if token:
        word = "".join(token)
        if _is_valid_word(word) and word not in seen:
            words.append(word)

    return words[:max_words]


def _fetch_random_summary(lang: str, timeout: float) -> str:
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/random/summary"
    req = urllib.request.Request(url, headers={"User-Agent": "lang-detect-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("extract", "") or ""


def fetch_live_word_augment(
    non_english_langs: list[str],
    english_pages: int = 4,
    non_english_pages: int = 2,
    non_english_langs_per_run: int = 6,
    max_words_per_page: int = 120,
    timeout_seconds: float = 6.0,
) -> dict:
    rnd = random.Random()

    selected_count = min(non_english_langs_per_run, len(non_english_langs))
    selected_non_english_langs = rnd.sample(non_english_langs, selected_count)

    english_words: list[str] = []
    seen_en = set()
    non_english_by_lang: dict[str, list[str]] = {lang: [] for lang in selected_non_english_langs}
    seen_non_by_lang: dict[str, set[str]] = {lang: set() for lang in selected_non_english_langs}

    fetch_successes = 0
    fetch_failures = 0

    for _ in range(english_pages):
        try:
            text = _fetch_random_summary("en", timeout_seconds)
            words = _extract_words(text, max_words_per_page)
            for word in words:
                if word not in seen_en:
                    seen_en.add(word)
                    english_words.append(word)
            fetch_successes += 1
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            fetch_failures += 1

    for lang in selected_non_english_langs:
        for _ in range(non_english_pages):
            try:
                text = _fetch_random_summary(lang, timeout_seconds)
                words = _extract_words(text, max_words_per_page)
                for word in words:
                    if word not in seen_non_by_lang[lang]:
                        seen_non_by_lang[lang].add(word)
                        non_english_by_lang[lang].append(word)
                fetch_successes += 1
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                fetch_failures += 1

    return {
        "english_words": english_words,
        "non_english_words_by_lang": non_english_by_lang,
        "selected_non_english_langs": selected_non_english_langs,
        "fetch_successes": fetch_successes,
        "fetch_failures": fetch_failures,
    }
