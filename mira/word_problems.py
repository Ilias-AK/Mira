"""Tiny symbolic solver for everyday counting questions ("было три яблока, одно отдал").

Rules only, no model. Keeps the last result so a follow-up ("а если вернул
половину?") can continue the same count.
"""
from __future__ import annotations

import random
import re
from fractions import Fraction

NUMS = {
    "ноль": 0, "один": 1, "одно": 1, "одна": 1, "одну": 1, "одного": 1, "два": 2, "две": 2, "двух": 2,
    "три": 3, "трех": 3, "четыре": 4, "четырех": 4, "пять": 5, "пяти": 5, "шесть": 6, "семь": 7,
    "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12, "пятнадцать": 15,
    "двадцать": 20, "половину": Fraction(1, 2), "половина": Fraction(1, 2),
}
WORDS = {0: "Ноль", 1: "Одно", 2: "Два", 3: "Три", 4: "Четыре", 5: "Пять", 6: "Шесть", 7: "Семь",
         8: "Восемь", 9: "Девять", 10: "Десять", 11: "Одиннадцать", 12: "Двенадцать"}
TAKE = r"(?:отдал\w*|съел\w*|потерял\w*|подарил\w*|продал\w*|выбросил\w*|забрал\w*|уронил\w*|сломал\w*|отдала|съела)"
GIVE = r"(?:купил\w*|нашел\w*|нашла|дали|подарили|добавил\w*|принес\w*|получил\w*)"
NUM = r"(\d+|" + "|".join(sorted(NUMS, key=len, reverse=True)) + r")"


def _value(token):
    token = token.lower()
    return Fraction(int(token)) if token.isdigit() else Fraction(NUMS[token])


def say(value: Fraction) -> str:
    if value.denominator == 1 and int(value) in WORDS:
        return WORDS[int(value)]
    if value.denominator == 2 and int(value) in WORDS:
        whole = int(value)
        return (WORDS[whole] + " с половиной") if whole else "Половина"
    return str(float(value)).rstrip("0").rstrip(".").replace(".", ",")


class CountingState:
    def __init__(self):
        self.result = None
        self.moved = None

    def answer(self, question: str) -> str | None:
        q = question.lower().replace("ё", "е")
        start = re.search(r"\b(?:было|есть|имеется|лежало|лежит)\s+" + NUM + r"\b", q) or re.search(r"\bу\s+(?:тебя|меня|него|нее)\s+" + NUM + r"\b", q)
        asks = re.search(r"\bсколько\b", q)
        if start and asks:
            total = _value(start.group(1))
            for sign, verbs in ((-1, TAKE), (1, GIVE)):
                m = re.search(NUM + r"\s+(?:\w+\s+){0,2}?" + verbs, q) or re.search(verbs + r"\s+(?:\w+\s+){0,2}?" + NUM, q)
                if m:
                    moved = _value(next(g for g in m.groups() if g))
                    self.result, self.moved = total + sign * moved, moved
                    return f"{say(self.result)}) Было {say(total).lower()}, {say(moved).lower()} {'ушло' if sign < 0 else 'добавилось'}"
            return None
        if self.result is not None and re.search(r"\bверн\w*\b", q):
            part = Fraction(1, 2) if re.search(r"\bполовин\w*\b", q) else (self.moved or 0)
            if re.search(r"\bполовин\w*\b", q) and self.moved:
                part = self.moved / 2
            self.result += part
            return f"Тогда {say(self.result).lower()}) Половинка же вернулась" if part.denominator != 1 else f"Тогда {say(self.result).lower()})"
        return None


UNITS = {"ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
         "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
         "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
         "девятнадцать": 19}
TENS = {"двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
        "восемьдесят": 80, "девяносто": 90, "сто": 100}
NUMBER = r"(\d+|(?:(?:" + "|".join(TENS) + r")(?:\s+(?:" + "|".join(UNITS) + r"))?)|(?:" + "|".join(UNITS) + r"))"
OPS = {"плюс": "+", "прибавить": "+", "минус": "-", "отнять": "-", "умножить на": "*", "умножить": "*",
       "разделить на": "/", "поделить на": "/", "делить на": "/"}
FACTS = [
    (r"сколько\s+минут\s+в\s+сутк", "1440) 24 на 60"), (r"сколько\s+часов\s+в\s+сутк", "24, конечно)"),
    (r"сколько\s+секунд\s+в\s+час", "3600"), (r"сколько\s+минут\s+в\s+час", "60)"),
    (r"сколько\s+дней\s+в\s+(?:обычном\s+)?году", "365, а в високосном 366"), (r"сколько\s+дней\s+в\s+недел", "Семь)"),
    (r"сколько\s+месяцев\s+в\s+году", "Двенадцать)"), (r"сколько\s+часов\s+в\s+недел", "168, если не ошибаюсь"),
    (r"сколько\s+дней\s+в\s+високосн", "366"), (r"сколько\s+секунд\s+в\s+минут", "60"),
    (r"сколько\s+секунд\s+в\s+сутк", "86400, если я правильно посчитала"),
    (r"сколько\s+метров\s+в\s+километр", "Тысяча"), (r"сколько\s+сантиметров\s+в\s+метр", "Сто"),
    (r"сколько\s+миллиметров\s+в\s+сантиметр", "Десять"), (r"сколько\s+граммов?\s+в\s+килограмм", "Тысяча"),
    (r"сколько\s+килограммов?\s+в\s+тонн", "Тысяча"), (r"сколько\s+градусов\s+в\s+прям\w+\s+угл", "90"),
    (r"сколько\s+градусов\s+в\s+(?:развернут|развёрнут)\w*\s+угл", "180"), (r"сколько\s+градусов\s+в\s+круг", "360"),
    (r"сколько\s+сторон\s+у\s+шестиугольник", "Шесть"), (r"сколько\s+сторон\s+у\s+пятиугольник", "Пять"),
    (r"сколько\s+сторон\s+у\s+треугольник", "Три, это же треугольник"), (r"сколько\s+углов\s+у\s+квадрат", "Четыре"),
    (r"сколько\s+минут\s+в\s+полутора\s+час", "90"), (r"сколько\s+недель\s+в\s+году", "52 с хвостиком"),
]


def to_number(token):
    token = token.strip()
    if token.isdigit():
        return int(token)
    total = 0
    for word in token.split():
        total += TENS.get(word, UNITS.get(word, 0))
    return total


def _eval_expr(expr):
    """['2','+','2','*','2'] with usual precedence, exact fractions."""
    values = [Fraction(int(expr[0]))]
    ops = []
    for op, num in zip(expr[1::2], expr[2::2]):
        n = Fraction(int(num))
        if op == "*":
            values[-1] *= n
        elif op == "/":
            values[-1] /= n
        else:
            ops.append(op)
            values.append(n)
    total = values[0]
    for op, v in zip(ops, values[1:]):
        total = total + v if op == "+" else total - v
    return total


BARE_LEAD = re.compile(r"^(?:(?:а|ну|так|ок|окей|быстро|давай|ладно|тогда|еще|ещё)\s*,?\s+|если\s+(?:ты|вы)\s+(?:человек|не\s+бот)\s*,?\s*|"
                       r"(?:скажи|скажите|посчитай|посчитайте|сосчитай)\s*,?\s*|сколько\s+(?:будет\s+)?|будет\s+)+")


def _bare_expr(q):
    """Голые выражения без «сколько»: «а 13 умножить на 3», «тринадцать плюс семь», «12 на 12», «15% от 200»."""
    q = re.sub(r"[?!.…]+$", "", q.strip()).strip()
    q = re.sub(r"\bста\b", "сто", q)
    q = BARE_LEAD.sub("", q).strip(" ,")
    q = re.sub(r"\s+(?:будет|равно|получится)$", "", q)
    m = re.fullmatch(NUMBER + r"\s*(?:%|процент\w*)\s+от\s+" + NUMBER, q)
    if m:
        value = Fraction(to_number(m.group(1)) * to_number(m.group(2)), 100)
        return str(int(value)) if value.denominator == 1 else _fmt(float(value))
    ops = "|".join(sorted(list(OPS) + ["на", "x", "х", "\\*", "\\+", "-", "/"], key=len, reverse=True))
    m = re.fullmatch(NUMBER + r"\s*(" + ops + r")\s*" + NUMBER, q)
    if not m:
        return None
    sym = {"на": "*", "x": "*", "х": "*", "*": "*", "+": "+", "-": "-", "/": "/"}
    a, op, b = to_number(m.group(1)), OPS.get(m.group(2), sym.get(m.group(2))), to_number(m.group(3))
    if op is None:
        return None
    if op == "/":
        if b == 0:
            return "На ноль же делить нельзя)"
        value = Fraction(a, b)
        return str(int(value)) if value.denominator == 1 else _fmt(float(value))
    return str({"+": a + b, "-": a - b, "*": a * b}[op])


def spoken_arithmetic(question: str) -> str | None:
    q = question.lower().replace("ё", "е")
    bare = _bare_expr(q)
    if bare is not None:
        return bare
    pick = re.search(r"\b(?:назови|скажи|напиши|придумай)\s+(?:мне\s+)?(?:любое|какое[\s-]?нибудь|случайное|рандомное|одно)\s+число"
                     r"(?:\s+от\s+" + NUMBER + r"\s+до\s+" + NUMBER + r")?", re.sub(r"\bста\b", "сто", q))
    if pick:
        if pick.group(1) and pick.group(2):
            lo, hi = sorted((to_number(pick.group(1)), to_number(pick.group(2))))
            return str(random.randint(lo, hi)) if hi - lo < 10000 else None
        return random.choice(["7", "семь", "13", "23", "42", "восемь", "17"])
    if re.search(r"\bсколько\s+слов\s+в\s+(?:этом|моем|моём|данном)\s+(?:предложении|вопросе|сообщении)", q):
        return str(len(re.findall(r"[а-яa-z0-9-]+", q)))
    rev = re.search(r"(?:наоборот|задом\s+наперед|в\s+обратном\s+порядке)\s*[:,—-]?\s*(?:слово\s+)?[«\"']?([а-яa-z-]{2,})[»\"']?\W*$", q)
    if not rev or rev.group(1) in ("слово", "это"):
        rev = re.search(r"\b(?:напиши|скажи|произнеси|запиши|прочитай)\s+(?:слово\s+)?[«\"']?([а-яa-z-]+)[»\"']?\s+(?:наоборот|задом\s+наперед|в\s+обратном)", q)
    if rev and rev.group(1) not in ("слово", "это", "мне"):
        return rev.group(1)[::-1]
    vow = re.search(r"\bсколько\s+(гласн|согласн)\w*\s+(?:букв\s+|звуков\s+)?в\s+слове\s+[«\"']?([а-я-]+)", q)
    if vow:
        word = vow.group(2).replace("-", "")
        n = sum(1 for c in word if c in "аеёиоуыэюя")
        return str(n if vow.group(1) == "гласн" else sum(1 for c in word if c.isalpha() and c not in "аеёиоуыэюяьъ"))
    nth = re.search(r"\b(?:какая\s+)?(?:буква\s+)?(\d+|перв|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)\w*\s+(?:буква\s+)?(?:в\s+слове|слова)\s+[«\"']?([а-я-]+)", q)
    if nth and re.search(r"\bбукв", q):
        order = {"перв": 1, "втор": 2, "трет": 3, "четверт": 4, "четвёрт": 4, "пят": 5, "шест": 6, "седьм": 7, "восьм": 8, "девят": 9, "десят": 10}
        k = int(nth.group(1)) if nth.group(1).isdigit() else order.get(nth.group(1))
        word = nth.group(2).replace("-", "")
        if k and 1 <= k <= len(word):
            return word[k - 1].upper()
    letters = re.search(r"\bсколько\s+букв\s+в\s+слове\s+[«\"']?([а-яa-z-]+)", q)
    if letters:
        return str(len(letters.group(1).replace("-", "")))
    eq = re.search(r"(?:^|\s)(?:x|х|икс)\s*(\+|плюс|-|минус)\s*(\d+)\s*(?:=|равно|равняется)\s*(-?\d+)", q)
    if eq:
        a, b = int(eq.group(2)), int(eq.group(3))
        x = b - a if eq.group(1) in ("+", "плюс") else b + a
        return f"Икс равен {x}"   # «реши уравнение x плюс 5 равно 12» → «Икс равен 7»
    edge = re.search(r"\b(перв|последн)\w*\s+букв\w*\s+(?:в\s+)?(?:слов\w*\s+)?[«\"']?([а-яa-z]+)", q)
    if edge and edge.group(2) not in ("слове", "слова", "алфавите", "алфавита"):
        word = edge.group(2)
        letter = word[0] if edge.group(1) == "перв" else word[-1]
        return letter.upper()   # «какая последняя буква в слове кошка» → «А»
    alphabet = re.search(r"\b(перв|последн)\w*\s+букв\w*\s+(?:в\s+)?(?:русского\s+)?алфавит", q)
    if alphabet:
        return "А" if alphabet.group(1) == "перв" else "Я"
    for pattern, answer in FACTS:
        if re.search(pattern, q):
            return answer
    extra = _bot_checks(q)
    if extra:
        return extra
    sisters = re.search(NUMBER + r"\s+сест[её]?р\w*\b.*\bу\s+каждой\b.*\b(?:один|одна|1|по\s+одному)\s+брат", q)
    if sisters:
        n = to_number(sisters.group(1)) + 2
        return f"{n}: она сама, её сёстры и один брат на всех"
    siblings = re.search(NUMBER + r"\s+брат\w*\b.*\bу\s+каждого\b.*\b(?:одна|1)\s+сестр", q)
    if siblings:
        n = to_number(siblings.group(1)) + 1
        return f"{n}) Сестра же у всех одна и та же"
    root = re.search(r"корень\s+(?:квадратный\s+)?из\s+" + NUMBER, q)
    if root:
        value = to_number(root.group(1))
        r = round(value ** 0.5)
        return f"{r})" if r * r == value else f"Примерно {value ** 0.5:.1f}".replace(".", ",")
    ops = "|".join(sorted(OPS, key=len, reverse=True))
    chain = re.search(NUMBER + r"(?:\s+(?:" + ops + r")\s+" + NUMBER + r"){2,}", q)
    if chain and re.search(r"\b(?:сколько|посчитай|будет|равно|получится)\b|\?", q):
        tokens = re.findall(NUMBER + r"|" + ops, chain.group(0))
        flat = [x if isinstance(x, str) else next(g for g in x if g) for x in re.findall(r"(" + ops + r")|" + NUMBER, chain.group(0))]
        expr = []
        for part in re.split(r"\s+(" + ops + r")\s+", chain.group(0)):
            expr.append(OPS[part] if part in OPS else str(to_number(part)))
        try:
            value = _eval_expr(expr)
        except (ZeroDivisionError, ValueError):
            return None
        text = str(int(value)) if value.denominator == 1 else f"{float(value):.2f}".rstrip("0").replace(".", ",")
        note = ", сначала умножение" if ("*" in expr or "/" in expr) and ("+" in expr or "-" in expr) else ""
        return text + note
    m = re.search(NUMBER + r"\s+(" + ops + r")\s+" + NUMBER, q)
    if not m or not re.search(r"\b(?:сколько|посчитай|будет|равно|получится)\b|\?", q):
        return None
    a, op, b = to_number(m.group(1)), OPS[m.group(2)], to_number(m.group(3))
    if op == "/" and b == 0:
        return "На ноль же делить нельзя)"
    value = {"+": a + b, "-": a - b, "*": a * b, "/": Fraction(a, b) if b else 0}[op]
    text = str(value) if not isinstance(value, Fraction) or value.denominator == 1 else f"{float(value):.2f}".rstrip("0").replace(".", ",")
    if isinstance(value, Fraction) and value.denominator == 1:
        text = str(int(value))
    return text


DIGIT_WORDS = {"нул": "0", "единиц": "1", "двоек": "2", "троек": "3", "четверок": "4", "пятерок": "5", "шестерок": "6",
               "семерок": "7", "восьмерок": "8", "девяток": "9"}


def _num(text):
    text = text.replace(",", ".")
    return float(text) if re.fullmatch(r"-?\d+(?:\.\d+)?", text) else None


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")


CASE_FORMS = {"одного": "один", "одно": "один", "двух": "два", "трех": "три", "четырех": "четыре", "пяти": "пять", "шести": "шесть",
              "семи": "семь", "восьми": "восемь", "девяти": "девять", "десяти": "десять", "шестью": "шесть", "семью": "семь",
              "восемью": "восемь", "восьмью": "восемь", "пятью": "пять", "девятью": "девять", "десятью": "десять", "двадцати": "двадцать", "двадцатью": "двадцать", "тридцати": "тридцать", "ста": "сто"}


def _bot_checks(q):
    q = re.sub(r"[а-я]+", lambda m: CASE_FORMS.get(m.group(0), m.group(0)), q.replace("ё", "е"))
    return _bot_checks_inner(q)


def _bot_checks_inner(q):
    """Типичные проверки на бота, которых не было: квадрат числа, «раздели сто на четыре», «у Маши три яблока,
    одно отдала», ряд чисел, «что больше: 0,9 или 0,89», «число между шестью и восьмью», «семь семёрок»."""
    m = re.search(r"\bквадрат\w*\s+(?:числа\s+)?" + NUMBER, q)
    if m:
        n = to_number(m.group(1))
        return f"{n * n}"
    m = re.search(NUMBER + r"\s+в\s+(квадрат|куб)\w*\s+(плюс|минус|\+|-)\s+" + NUMBER, q)
    if m:
        n, extra = to_number(m.group(1)), to_number(m.group(4))
        base = n * n if m.group(2) == "квадрат" else n * n * n
        return str(base + extra if m.group(3) in ("плюс", "+") else base - extra)
    m = re.search(NUMBER + r"\s+в\s+(квадрат|куб)\w*", q)
    if m:
        n = to_number(m.group(1))
        return f"{n * n}" if m.group(2) == "квадрат" else f"{n * n * n}"
    m = re.search(NUMBER + r"\s+в\s+(\d+|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)\w*\s+степен\w*", q)
    if m:
        ordinals = {"втор": 2, "трет": 3, "четверт": 4, "четвёрт": 4, "пят": 5, "шест": 6, "седьм": 7, "восьм": 8, "девят": 9, "десят": 10}
        n, p = to_number(m.group(1)), (int(m.group(2)) if m.group(2).isdigit() else ordinals.get(m.group(2)))
        if p is not None and p <= 20 and abs(n) <= 100:
            return str(n ** p)
    m = re.search(r"\bкуб\w*\s+(?:числа\s+)?" + NUMBER, q)
    if m:
        n = to_number(m.group(1))
        return f"{n * n * n}"
    m = re.search(r"\b(?:раздели|подели|умножь|прибавь|сложи|отними|вычти)\w*\s+" + NUMBER + r"\s+(?:на|к|и|из|от)\s+" + NUMBER, q)
    if m:
        verb, a, b = m.group(0).split()[0], to_number(m.group(1)), to_number(m.group(2))
        if verb.startswith(("раздел", "подел")):
            return "На ноль же делить нельзя" if b == 0 else _fmt(a / b)
        if verb.startswith("умнож"):
            return str(a * b)
        if verb.startswith(("приба", "слож")):
            return str(a + b)
        return str(b - a if re.search(r"\s(?:из|от)\s", m.group(0)) else a - b)
    m = re.search(NUMBER + r"\s+(яблок\w*|конфет\w*|груш\w*|апельсин\w*|книг\w*|мандарин\w*|печень\w*|шарик\w*|рубл\w*|тенге)\b.{0,40}?\b"
                  + NUMBER + r"\s+(?:из\s+них\s+)?(?:она|он|они)?\s*(?:отдал\w*|съел\w*|потерял\w*|подарил\w*|продал\w*)", q)
    if m and re.search(r"\bсколько\b", q):
        left = to_number(m.group(1)) - to_number(m.group(3))
        return f"{left}" if left >= 0 else None
    m = re.search(r"\bсколько\s+рукопожати\w*", q)
    n = re.search(NUMBER + r"\s+(?:человек|друзей|людей)", q)
    if m and n:
        k = to_number(n.group(1))
        return f"{k * (k - 1) // 2}, каждый с каждым"
    m = re.search(r"\bпродолжи\w*\s+(?:ряд|последовательност\w*)\W+((?:-?\d+\W+){2,}-?\d+)", q)
    if m:
        xs = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        d = {xs[i + 1] - xs[i] for i in range(len(xs) - 1)}
        if len(d) == 1:
            return str(xs[-1] + d.pop())
        if all(xs[i] and xs[i + 1] % xs[i] == 0 for i in range(len(xs) - 1)):
            r = {xs[i + 1] // xs[i] for i in range(len(xs) - 1)}
            if len(r) == 1:
                return str(xs[-1] * r.pop())
        return None
    m = re.search(r"\bкакое\s+число\s+(?:идет|следует|будет|стоит)?\s*(после|перед|до)\s+" + NUMBER + r"\b", q)
    if m:
        n = to_number(m.group(2))
        return str(n + 1 if m.group(1) == "после" else n - 1)
    m = re.search(r"\b(?:что|какое\s+(?:число\s+)?|какое\s+из\s+них\s+)\s*(больше|меньше)\W+" + NUMBER + r"\s+или\s+" + NUMBER + r"\b", q)
    if m and not re.search(r"[.,]\d", q):
        a, b = to_number(m.group(2)), to_number(m.group(3))
        if a != b:
            return str(max(a, b) if m.group(1) == "больше" else min(a, b))
    m = re.search(r"\bчто\s+больше\W+(-?\d+(?:[.,]\d+)?)\s+или\s+(-?\d+(?:[.,]\d+)?)", q)
    if m:
        a, b = _num(m.group(1)), _num(m.group(2))
        if a is not None and b is not None and a != b:
            return m.group(1) if a > b else m.group(2)
    m = re.search(r"\bчисло\s+между\s+" + NUMBER + r"\w*\s+и\s+" + NUMBER, q)
    if m:
        a, b = to_number(m.group(1)), to_number(m.group(2))
        if abs(a - b) >= 2:
            return str((a + b) // 2)
    m = re.search(r"\b(?:напечата\w*|напиши|набери)\s+" + NUMBER + r"\s+(" + "|".join(DIGIT_WORDS) + r")\w*", q.replace("ё", "е"))
    if m:
        k = to_number(m.group(1))
        return DIGIT_WORDS[m.group(2)] * k if 0 < k <= 30 else None
    return None
