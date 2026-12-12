"""Find price-shaped spans and keep their original character offsets."""

import re
from dataclasses import dataclass, replace


SPACE = r"[ \t\u00a0\u202f]"
NUMBER = re.compile(
    rf"(?<!\d)(?:\d{{1,6}}(?:(?:{SPACE}+|[.:]{SPACE}+|:)\d{{3}})+(?:[.,]\d+)?|"
    r"\d+(?:[.,’']\d+)*)(?!\d)"
)
MILLION = r"(?:миллион(?:ов|а)?|млн|милл?|мл|мр|м|лур|лям(?:ов|а)?|лимон(?:ов|а)?)"
SCALE = re.compile(
    rf"{SPACE}*\.?{SPACE}*(?P<unit>миллиард(?:ов|а)?|млрд|{MILLION}|"
    r"тысяч(?:ами|ах|ам|ей|и|у|а)?|тысч?|тыщ(?:и|а)?|тиш|"
    r"косар(?:ей|я|ь)|штук[аи]?|[kк]|т[ .]?р|ть|т)(?![a-zа-яё])\.?",
    re.IGNORECASE,
)
CURRENCY = re.compile(
    rf"{SPACE}*\.?{SPACE}*(?P<unit>[₽$€]|(?:рублей|рубля|рубль|рубл|руб|рэ|р|rub|rur|eur|usd|евро|"
    r"доллар(?:ов|а)?|дирхам(?:ов|а)?)(?![a-zа-яё]))\.?",
    re.IGNORECASE,
)
CURRENCY_BEFORE = re.compile(rf"(?<![\w.,])(?:[₽$€]|usd\b|eur\b){SPACE}*$", re.IGNORECASE)
COMPOUND = re.compile(
    rf"(?<!\w)(?:(?P<head>\d{{1,3}})(?:{SPACE}|\.)*{MILLION}|миллион|лям)(?![a-zа-яё])"
    rf"{SPACE}*(?:\.{SPACE}*){{0,2}}(?P<tail>\d{{2,3}})(?!\d)",
    re.IGNORECASE,
)
REVERSED_SCALE = re.compile(
    rf"(?<!\w)(?:тысяч|тыс|тыщ){SPACE}+(?P<number>\d+(?:[.,]\d+)?)(?!\d)",
    re.IGNORECASE,
)
QUALIFIER = re.compile(
    rf"{SPACE}*(?:/{SPACE}*(?:мес|месяц|сутки|день|час)|"
    rf"{SPACE}+в{SPACE}+месяц|{SPACE}*\+{SPACE}*ку)(?![a-zа-яё])",
    re.IGNORECASE,
)

WORD_FORMS = {
    1: "один одна одно одну",
    2: "два две двух пару пара",
    3: "три трех трёх",
    4: "четыре четырех четырёх",
    5: "пять пяти",
    6: "шесть шести",
    7: "семь семи",
    8: "восемь восьми",
    9: "девять девяти",
    10: "десять десятку десятка",
    11: "одиннадцать",
    12: "двенадцать",
    13: "тринадцать",
    14: "четырнадцать",
    15: "пятнадцать",
    16: "шестнадцать",
    17: "семнадцать",
    18: "восемнадцать",
    19: "девятнадцать",
    20: "двадцать",
    30: "тридцать",
    40: "сорок",
    50: "пятьдесят полтинник",
    60: "шестьдесят",
    70: "семьдесят",
    80: "восемьдесят",
    90: "девяносто",
    100: "сто сотню сотку сотка",
    200: "двести двухсот",
    250: "двестиписят",
    300: "триста трехсот трёхсот",
    400: "четыреста",
    500: "пятьсот",
    600: "шестьсот",
    700: "семьсот",
    800: "восемьсот",
    900: "девятьсот",
    1_000: "тысяча тысячи тысячу тысяч косарь косаря косарей",
    1_000_000: "миллион миллиона миллионов мильон лям ляма лямов лимон",
    1_000_000_000: "миллиард миллиарда миллиардов",
}
WORD_VALUES = {word: value for value, words in WORD_FORMS.items() for word in words.split()}
PRICE_WORD = r"(?:" + "|".join(sorted(WORD_VALUES, key=lambda word: (-len(word), word))) + r")"
WORD_NUMBER = re.compile(rf"(?<!\w){PRICE_WORD}(?:{SPACE}+{PRICE_WORD}){{0,6}}(?!\w)", re.IGNORECASE)
WORD = re.compile(r"[а-яё]+", re.IGNORECASE)
HALF = re.compile(
    r"\b(?:пол[ \t]?цены|полтора(?:[ \t]+миллиона)?|пол[ \t]?(?:ляма|миллиона|тысячи))\b",
    re.IGNORECASE,
)
RANGE = re.compile(r"^[ \t]*(?:[-−–—]|до|\.\.)[ \t]*$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    base_end: int
    full_end: int
    value: float
    scale: str = ""
    currency: bool = False
    words: bool = False
    range_low: bool = False
    range_high: bool = False


def digits_value(raw):
    compact = re.sub(SPACE, "", raw).replace(":", ".").replace("’", ".").replace("'", ".")
    parts = re.split("[.,]", compact)
    if len(parts) == 1 or all(len(part) == 3 for part in parts[1:]):
        return float("".join(parts))
    if len(parts) == 2:
        return float(".".join(parts))
    return 0.0


def words_value(words):
    total = current = 0
    for word in words:
        value = WORD_VALUES[word.lower()]
        if value >= 1_000:
            total += (current or 1) * value
            current = 0
        else:
            current += value
    return total + current


def scale_value(unit):
    unit = unit.lower()
    if unit.startswith(("млрд", "миллиард")):
        return 1_000_000_000
    if re.fullmatch(MILLION, unit):
        return 1_000_000
    return 1_000


def with_suffix(text, start, end, value, words=False, prefixes=(), leading=0):
    scale_match = SCALE.match(text, end)
    currency_match = CURRENCY.match(text, scale_match.end() if scale_match else end)
    scale = scale_match["unit"].lower() if scale_match else ""
    if scale and re.fullmatch(MILLION, scale) and re.fullmatch(r"\d{1,2}[.,]\d{3}", text[start:end]):
        value /= 1_000
    value *= scale_value(scale) if scale else 1
    if leading:
        value = leading + value * (1 if scale else 1_000)
    full_end = (currency_match or scale_match).end() if currency_match or scale_match else end
    parts = {end: ("", False), **{prefix: ("", False) for prefix in prefixes}}

    if scale_match:
        parts[scale_match.end()] = (scale, False)
        parts[scale_match.end("unit")] = (scale, False)
    if currency_match:
        parts[currency_match.end()] = (scale, True)
        parts[currency_match.end("unit")] = (scale, True)
    if not scale_match and not currency_match and text[end:end + 1] == ".":
        parts[end + 1] = ("", False)
    for stop, (unit, currency) in list(parts.items()):
        qualifier = QUALIFIER.match(text, stop)
        if qualifier:
            parts[qualifier.end()] = (unit, currency)
    # A plain-number label can still represent the amount implied by the suffix.
    return [
        Span(start, stop, end, full_end, value, unit, currency, words)
        for stop, (unit, currency) in sorted(parts.items())
    ]


def find_spans(text):
    groups = []
    for match in NUMBER.finditer(text):
        groups.append(with_suffix(text, match.start(), match.end(), digits_value(match[0])))
    for match in COMPOUND.finditer(text):
        groups.append(with_suffix(
            text, match.start(), match.end(), int(match["tail"]),
            leading=int(match["head"] or 1) * 1_000_000,
        ))
    for match in REVERSED_SCALE.finditer(text):
        groups.append(with_suffix(
            text, match.start(), match.end(), digits_value(match["number"]) * 1_000, words=True,
        ))

    for match in WORD_NUMBER.finditer(text):
        words = list(WORD.finditer(match[0]))
        for i in range(len(words)):
            start = match.start() + words[i].start()
            prefixes = [match.start() + word.end() for word in words[i:-1]]
            groups.append(with_suffix(
                text, start, match.end(), words_value([word[0] for word in words[i:]]),
                words=True, prefixes=prefixes,
            ))
    for match in HALF.finditer(text):
        phrase = match[0].lower()
        if phrase.startswith("полтора"):
            value = 1_500_000 if "миллиона" in phrase else 1.5
        elif "ляма" in phrase or "миллиона" in phrase:
            value = 500_000
        else:
            value = 500 if "тысячи" in phrase else 0
        groups.append(with_suffix(text, match.start(), match.end(), value, words=True))

    groups.sort(key=lambda group: (group[0].start, -group[0].full_end))
    by_position = {}
    for i, group in enumerate(groups):
        first = group[0]
        previous = groups[i - 1][0] if i else None
        following = groups[i + 1][0] if i + 1 < len(groups) else None
        between = text[first.full_end:following.start] if following else ""
        range_low = bool(following and first.full_end <= following.start and RANGE.fullmatch(between))
        range_high = bool(previous and previous.full_end <= first.start
                          and RANGE.fullmatch(text[previous.full_end:first.start]))
        for span in group:
            by_position.setdefault((span.start, span.end), replace(
                span, range_low=range_low, range_high=range_high,
            ))
        if range_low:
            for right_span in groups[i + 1]:
                combined = replace(
                    right_span, start=first.start, range_low=False, range_high=True,
                )
                by_position.setdefault((combined.start, combined.end), combined)
        if following and re.fullmatch(r"\s*\+\s*", between):
            left_value = first.value
            if 0 < left_value < 30 and following.value >= 100_000:
                left_value *= 1_000_000
            for right_span in groups[i + 1]:
                combined = replace(
                    right_span, start=first.start, value=left_value + right_span.value,
                )
                by_position.setdefault((combined.start, combined.end), combined)
        currency_before = CURRENCY_BEFORE.search(text, max(0, first.start - 10), first.start)
        if currency_before is not None:
            for span in group:
                if not span.currency:
                    start = currency_before.start()
                    by_position.setdefault((start, span.end), replace(
                        span, start=start, currency=True, range_low=range_low, range_high=range_high,
                    ))
    return list(by_position.values())
