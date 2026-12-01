"""Чистка финальной волны генерации (1.12.2026) перед импортом.

Агенты прислали наборы, где у каждой темы две настоящие формулировки вопроса и четыре шаблонные
(«А если коротко: …», «Вы бы как ответили: …», «… ответь пожалуста?»), а часть ответов — одна и та же
заготовка на десятки тем. Скрипт:
  1) снимает шаблонные приставки и хвосты с вопросов и убирает повторы;
  2) выбрасывает ответы-заготовки (встречаются в 10+ темах файла) и «Если подробнее, …»;
  3) в мемах убирает словарные пояснения из основного ответа, если есть ответ «изнутри мема»
     (пояснение остаётся только на уточнение «А почему?»);
  4) сливает темы-дубли (общий конкретный ответ) в одну тему с общим списком вопросов.
Результат — файлы data/team_raw/hall_qa_gen_3X_*.txt в обычном формате, дальше — python -m mira.gen_import.

python -m mira.clean_final_wave <исходный.txt> <выход.txt> [--memes]
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mira.team_qa import parse  # noqa: E402

TEMPLATE = re.compile(r"^(?:а если коротко|вы бы как ответили|ты сама можешь сказать|ты сам как ответишь|"
                      r"ответь прямо|ты следила за этим|что помнишь по теме|что сама думаешь|ты точно знаешь|проверим свежие знания|"
                      r"объясни коротко|без энциклопедии|а лично тебе интересно|ответь по этой ситуации)\s*:\s*", re.I)
TAIL = re.compile(r"\s+ответь\s+пожалу?ст[аы]\s*\?*\s*$", re.I)
GLOSS = re.compile(r"\b(?:мем\w*|шутк\w*|реакци\w*|ставят|используют|означает|персонаж\w*|ролик\w*|песн\w*|трек\w*|"
                   r"фраз\w*|выражени\w*|ироничн\w*|абсурдн\w*|значит|представлени\w*|признак\w*|описывают|называют)\b", re.I)


def clean_question(q):
    q = q.strip()
    for _ in range(3):
        q = TEMPLATE.sub("", q).strip()
    q = TAIL.sub("", q).strip()
    if q and q[0].islower():
        q = q[0].upper() + q[1:]
    if q and not q.endswith(("?", "!", ".")):
        q += "?"
    return q


def dedupe(items):
    seen, out = set(), []
    for x in items:
        k = re.sub(r"\W+", " ", x.lower()).strip()
        if x and k not in seen:
            seen.add(k)
            out.append(x)
    return out


def clean(path, memes=False):
    blocks = parse(path)
    counts = Counter(a for b in blocks for a in set(b["answers"] + [x for f in b.get("follows", []) for x in f["answers"]]))
    stock = {a for a, n in counts.items() if n >= 10}
    bad = lambda a: a in stock or a.lower().startswith("если подробнее")
    out = []
    for b in blocks:
        answers = [a for a in b["answers"] if not bad(a)]
        if memes:
            inside = [a for a in answers if not GLOSS.search(a)]
            if inside:
                answers = inside
        follows = []
        for f in b.get("follows", []):
            fa = [a for a in f["answers"] if not bad(a)]
            if fa:
                follows.append({"questions": dedupe(f["questions"]), "answers": dedupe(fa)})
        questions = dedupe([clean_question(q) for q in b["questions"]])
        if questions and answers:
            out.append({"questions": questions, "answers": dedupe(answers), "follows": follows})
    # слить темы с общим конкретным ответом (варианты одного вопроса, разбитые агентом на 4–5 блоков)
    parent = list(range(len(out)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for i, b in enumerate(out):
        for key in b["answers"] + ["?" + re.sub(r"\W+", " ", q.lower()).strip() for q in b["questions"]]:
            if key in owner:
                parent[root(i)] = root(owner[key])
            else:
                owner[key] = i
    groups = {}
    for i in range(len(out)):
        groups.setdefault(root(i), []).append(out[i])
    merged = []
    for g in groups.values():
        follows = {}
        for b in g:
            for f in b["follows"]:
                key = f["questions"][0]
                cur = follows.setdefault(key, {"questions": [], "answers": []})
                cur["questions"] = dedupe(cur["questions"] + f["questions"])
                cur["answers"] = dedupe(cur["answers"] + f["answers"])
        merged.append({"questions": dedupe([q for b in g for q in b["questions"]]),
                       "answers": dedupe([a for b in g for a in b["answers"]])[:5],
                       "follows": list(follows.values())[:2]})
    if memes:
        merged = memes_extra(merged)
    return merged, len(blocks), stock


LIKE = re.compile(r"^(?:тебе нравится|как ты относишься к мему)\b", re.I)
OPINIONS = ["Норм, иногда сама так говорю", "Смешно, но уже поднадоел", "Улыбает, честно",
            "Ну такое, но брат от него в восторге", "Нравится, пока его не повторяют каждые пять минут"]


def memes_extra(blocks):
    """«Тебе нравится X?» у всех мемов — одна тема с живыми мнениями; к остальным темам — формулировки
    без кавычек и короткие («Что такое X», «X — это что?», «Знаешь X?», просто «X»), как спросит зал."""
    likes, rest = [], []
    for b in blocks:
        (likes if all(LIKE.search(q) for q in b["questions"]) else rest).append(b)
    for b in rest:
        names = dedupe([m for q in b["questions"] for m in re.findall(r"«([^»]{1,40})»", q)])
        extra = []
        for n in names[:1]:
            extra += [f"Что такое {n}?", f"Что за мем {n}?", f"{n} — это что?", f"Знаешь {n}?", f"А {n} это что значит?", f"{n}"]
        b["questions"] = dedupe(b["questions"] + [q.replace("«", "").replace("»", "") for q in b["questions"]] + extra)
    if likes:
        rest.append({"questions": dedupe([q for b in likes for q in b["questions"]]), "answers": OPINIONS, "follows": []})
    return rest


def write(blocks, out_path, title):
    lines = [f"# {title} — очищено mira.clean_final_wave из выдачи агентов 1.12.2026", ""]
    for b in blocks:
        lines.append("###")
        lines += [f"Вопрос: {q}" for q in b["questions"]]
        lines += [f"Мира: {a}" for a in b["answers"]]
        for f in b["follows"]:
            lines += [f"Дальше: {q}" for q in f["questions"]]
            lines += [f"Мира: {a}" for a in f["answers"]]
        lines.append("")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--memes", action="store_true")
    a = p.parse_args(argv)
    merged, n, stock = clean(a.src, a.memes)
    write(merged, a.out, Path(a.src).stem)
    print(f"{Path(a.src).name}: блоков {n} -> тем {len(merged)}, вопросов {sum(len(b['questions']) for b in merged)}, "
          f"ответов {sum(len(b['answers']) for b in merged)}, заготовок убрано {len(stock)}")


if __name__ == "__main__":
    main()
