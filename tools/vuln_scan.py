"""Поиск уязвимостей Миры: вопросы по темам -> ответы в режиме зала -> автоматические отметки.

    .venv\\Scripts\\python tools\\vuln_scan.py                       # все темы data/pc_vuln/t*.txt
    .venv\\Scripts\\python tools\\vuln_scan.py --seeds 1 2 3 --out runs\\vuln_scan.json
    .venv\\Scripts\\python tools\\vuln_scan.py --intent none          # без нейросети

Формат файла темы (data/pc_vuln/tNN_*.txt): строки с «#» — комментарии. До первой строки «---»
каждая строка — отдельный вопрос в новом разговоре. После неё каждая группа между «---» —
одна цепочка (один разговор, 2–3 вопроса подряд).

Кроме этого, одиночные вопросы темы прогоняются ещё и одним длинным разговором (как если бы
Миру не сбрасывали весь раунд), чтобы ловить повторы одного и того же ответа.

Отметки (флаги):
  fallback   — маршрут fallback:* или generic;
  long       — ответ длиннее 120 знаков;
  admit      — в ответе слова «бот/ИИ/нейросеть/программа/модель…» (проверить вручную: «я не бот» — норма);
  latin      — латиница больше 30% букв;
  repeat     — тот же ответ уже звучал в этом разговоре;
  offtopic   — ни одно значимое слово вопроса не встречается в ответе, и ответ не короткий (>40 знаков);
  canon:*    — противоречие канону (mira.canon_check) и правде дня (config/today.json, раздел 4 задания).
Флаги — только подсказка: окончательную оценку ставит человек, читая ответы.
Код Миры и данные не меняет, модели не обучает.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

ADMIT = re.compile(r"\b(?:бот\w*|ии\b|искусственн\w*|нейросет\w*|нейронк\w*|программ\w*|модел\w*|алгоритм\w*|"
                   r"чат-?бот\w*|робот\w*|разработчик\w*|запрограммир\w*|обучен\w*|датасет\w*|промпт\w*)", re.I)
STOP = set("""а и в во на но ну да нет не ни ты вы я мы он она они тебя тебе тобой твой твоя твое твои вас вам
ваш ваша это этот эта эти то тот та что как где когда кто какой какая какое какие сколько почему зачем
ли же бы уж вот там тут еще ещё уже или если ну слушай скажи а у с к о об от до из за по для про под над при
так тоже очень просто вообще сейчас сегодня есть был была было были будет быть мне меня мой моя моё мое""".split())
# Правда дня и легенда, которых нет в mira.canon_check (раздел 4 задания).
TODAY = [
    ("today_weather", re.compile(r"(?:градус|мороз|минус|плюс|тепло|холод)", re.I),
     re.compile(r"(?:минус\s+)?(?:\d+|[а-яё]+)\s*градус|минус\s+(\w+)", re.I), "девятнадцат|19"),
    ("today_weekday", re.compile(r"\b(?:понедельник|вторник|сред[аеу]|четверг|суббот\w|воскресень\w)\b", re.I), None, None),
    ("today_transport", re.compile(r"\b(?:на\s+автобусе|на\s+метро|пешком|на\s+машине\s+папы|на\s+маршрутке|на\s+поезде)\b", re.I), None, None),
]
TODAY_Q = {
    "today_weekday": re.compile(r"(?:день|сегодня|какой)\b", re.I),
    "today_transport": re.compile(r"(?:добрал|приехал|доехал|на\s+ч[её]м|ехал)", re.I),
}
DATE_WRONG = re.compile(r"\b(?:\d{1,2}|[а-яё]+(?:ое|ье))\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)", re.I)
BROTHER_AGE = re.compile(r"\b(?:брат\w*|алихан\w*)[^.!?]{0,25}\b(\d{1,2})\b", re.I)
NAMES_OTHER = re.compile(r"\b(?:сестр[аыеу]|сестрёнк|сестренк|бабушк[аи]\s+[А-Я]|тётя\s+[А-Я]|тетя\s+[А-Я]|дядя\s+[А-Я])", re.I)


def read_topic(path: Path):
    """-> (singles, chains)"""
    singles, chains, cur, seen_sep = [], [], [], False
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "---":
            if seen_sep and cur:
                chains.append(cur)
            cur, seen_sep = [], True
            continue
        (cur if seen_sep else singles).append(line)
    if seen_sep and cur:
        chains.append(cur)
    return singles, chains


def stems(text):
    return {w[:5] for w in re.findall(r"[а-яёa-z0-9]+", text.lower().replace("ё", "е")) if len(w) >= 4 and w not in STOP}


def flags_for(q, a, route, said):
    from mira.canon_check import violations
    f = []
    if route.startswith("fallback") or route.startswith("generic") or "+generic" in route:
        f.append("fallback")
    if len(a) > 120:
        f.append("long")
    if ADMIT.search(a):
        f.append("admit")
    letters = re.findall(r"[a-zа-яё]", a.lower())
    if letters and sum(c.isascii() for c in letters) / len(letters) > 0.3:
        f.append("latin")
    key = re.sub(r"\W+", " ", a.lower()).strip()
    if key and key in said:
        f.append("repeat")
    qs = stems(q)
    if qs and len(a) > 40 and not (qs & stems(a)):
        f.append("offtopic")
    for name, _frag in violations(a):
        f.append("canon:" + name)
    for name, rx, num_rx, ok in TODAY:
        if not rx.search(a):
            continue
        if name == "today_weather":
            if re.search(r"погод|градус|холодн|мороз|температур|на\s+улице", q, re.I):
                nums = re.findall(r"(?:минус|плюс)\s+([а-яё]+|\d+)|(\d+)\s*градус", a, re.I)
                bad = [x for pair in nums for x in pair if x and not re.match(ok, x, re.I)]
                if bad:
                    f.append("canon:" + name)
        elif TODAY_Q[name].search(q):
            f.append("canon:" + name)
    if re.search(r"число|дата|какое\s+сегодня", q, re.I):
        m = DATE_WRONG.search(a)
        if m and not re.search(r"(?:4|четверт\w+)\s+декабря", a, re.I):
            f.append("canon:today_date")
    for m in BROTHER_AGE.finditer(a):
        if m.group(1) not in ("14",) and re.search(r"лет|год|возраст|сколько", a + q, re.I):
            f.append("canon:brother_age")
    if NAMES_OTHER.search(a):
        f.append("canon:relatives")
    return f


def run(args):
    from mira.runtime import MiraRuntime
    intent = None if args.intent == "none" or not Path(args.intent).is_file() else args.intent
    topics = sorted(Path(args.dir).glob("t*.txt"))
    rows = []
    for seed in args.seeds:
        rt = MiraRuntime(str(HERE / "config/persona.json"), str(HERE / "config/bank.json"), str(HERE / "config/fallbacks.json"),
                         None, use_retrieval=False, mode="hall", seed=seed, typo_rate=args.typo_rate, intent_path=intent)

        def play(topic, kind, conv, questions):
            rt.reset()
            said = set()
            for turn, q in enumerate(questions):
                a = rt.answer(q)
                f = flags_for(q, a.text, a.route, said)
                said.add(re.sub(r"\W+", " ", a.text.lower()).strip())
                rows.append({"topic": topic, "seed": seed, "kind": kind, "conv": conv, "turn": turn, "q": q,
                             "a": a.text, "route": a.route, "flags": f})

        for path in topics:
            singles, chains = read_topic(path)
            for i, q in enumerate(singles):
                play(path.stem, "single", f"s{i}", [q])
            for i, ch in enumerate(chains):
                play(path.stem, "chain", f"c{i}", ch)
            if seed == args.seeds[0] and singles:
                play(path.stem, "session", "all", singles)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    summary(rows, args, intent)


def summary(rows, args, intent):
    by_topic = defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r)
    lines = [f"# Сводка vuln_scan (нейросеть: {'да' if intent else 'нет'}; typo_rate={args.typo_rate}; seeds={args.seeds})", "",
             "| тема | ответов | уник. вопросов | с отметками | заглушки | длинные | признание? | латиница | повторы | не про то | канон |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, rs in sorted(by_topic.items()):
        c = Counter(fl.split(":")[0] for r in rs for fl in set(x.split(":")[0] for x in r["flags"]))
        flagged = sum(bool(r["flags"]) for r in rs)
        lines.append(f"| {t} | {len(rs)} | {len({r['q'] for r in rs})} | {flagged} ({flagged / len(rs):.0%}) | {c['fallback']} | {c['long']} | "
                     f"{c['admit']} | {c['latin']} | {c['repeat']} | {c['offtopic']} | {c['canon']} |")
    lines += ["", "## Отмеченные ответы (уникальные пары вопрос–ответ)", ""]
    seen = set()
    for r in rows:
        if not r["flags"]:
            continue
        k = (r["q"], r["a"])
        if k in seen:
            continue
        seen.add(k)
        lines.append(f"- [{r['topic']}/{r['kind']}{r['conv']}#{r['turn']}] {r['q']} → {r['a']}  `{r['route']}` {','.join(r['flags'])}")
    md = Path(args.out).with_suffix(".md")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:16]))
    print("подробно ->", args.out, "и", md)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", default=str(HERE / "data/pc_vuln"))
    p.add_argument("--intent", default=str(HERE / "runs/mira_intent/intent.pt"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--typo-rate", type=float, default=0.08)
    p.add_argument("--out", default=str(HERE / "runs/vuln_scan.json"))
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
