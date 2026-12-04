"""Mira: a human-like dialogue runtime on top of the team's offline retrieval index.

Order of routes for every message:
  1. local tools (arithmetic, letters) and a tiny counting solver
  2. memory of what the user said about themselves (pet, city, name, likes ...)
  3. the team-written reply bank (regex topics, several variants each)
  4. retrieval from the team's dialogue index, strictly filtered for Mira's
     character (no foreign biography, male forms, farewells, other names ...)
  5. short human fallbacks chosen by the message type

No pretrained models, no network. The own neural generator is not used here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from functools import lru_cache

from mira.bank import Bank, cosine, fill_gender, grams, norm
from mira.filters import clean, mentioned, persona_problem, score as fit_score, turn_problem, content_words
from mira.user_facts import UserFacts
from mira.works import find_work, followup as work_followup
from mira.context_followups import find_context, followup as context_followup
from mira.sayings import complete as complete_saying, special as special_task
from mira.word_problems import CountingState, spoken_arithmetic
from mira.generic import Generic, neutral_reply
from mira.frames import frame_answer, frame_key
from mira.dialog_memory import DialogMemory
from mira.hall import to_ty, hall_style, clock_answer, future_answer, constraint, apply_constraint, plain_chat, PLAIN_OK
from mira.round_memory import RoundMemory
import copy

try:  # the team's arena package (present in D:\turing-arena)
    from arena.runtime import bounded_text, output_problem
    from arena.constraints import evaluate_candidate, execute_local_tool
    from arena.quality import acceptable_response
    from arena.memory import ConversationMemory
    HAVE_ARENA = True
except Exception:  # pragma: no cover - lets the module run in a bare test environment
    HAVE_ARENA = False

    def bounded_text(text, limit=280):
        text = re.sub(r"\s+", " ", str(text)).strip()
        return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]

    def output_problem(text):
        return None if text.strip() else "empty"

    def evaluate_candidate(query, response, memory=None):
        return {"accepted": True, "issues": []}

    def execute_local_tool(query):
        return None

    def acceptable_response(text, **_):
        return True

    ConversationMemory = None


FILLERS = re.compile(r"^\W*(?:(?:мира|слушай|кстати|ну|окей|ок|ладно|хорошо|да|так|блин|короче|слушай-ка|ну\s+хорошо|ну\s+ладно)\W+)+", re.IGNORECASE)
QUESTION_WORD = re.compile(r"(?:^|[,;:]\s*|\s)(?:а\s+)?(?:что|как|какой|какая|какое|какие|какую|какого|каком|где|когда|куда|откуда|почему|зачем|сколько|кто|кем|чем|кого|кому|ч[её]|каким|зачем)\b(?!-)")
DATE_QUESTION = re.compile(r"\bв\s+как\w+\s+(?:году|веке|месяце)\b|\bкакого\s+(?:числа|года)\b|\bсколько\s+лет\s+назад\b"
                           r"|^\W*(?:а\s+)?(?:как\s+давно|когда)\b")
QUESTION_WORD_START = re.compile(r"^\W*(?:а\s+)?(?:что|как|какой|какая|какое|какие|где|когда|куда|откуда|почему|зачем|сколько|кто|чем|чего|кого|кому|ч[её]|каким)\b")
ADVICE = re.compile(r"\b(?:посоветуй\w*|подскажи\w*|что\s+(?:мне\s+)?делать|как\s+(?:мне\s+)?(?:лучше|быть|поступить)|стоит\s+ли|"
                    r"что\s+бы\s+ты\s+(?:сделала|выбрала)|на\s+моем\s+месте|как\s+думаешь,?\s+(?:стоит|надо|нужно))\b")
NEGATIVE = re.compile(r"\b(?:плохо|грустно|обидно|устал\w*|болит|заболел\w*|страшно|ужасн\w*|не\s+помогает|не\s+получается|бесит|"
                      r"расстро\w*|скукот\w*|скучно|жуть|кошмар|поссорил\w*|потерял\w*|сломал\w*|опоздал\w*|завалил\w*|уволили|бросил\w*|надоел\w*|достал\w*)\b")
POSITIVE = re.compile(r"\b(?:ура|круто|класс\w*|рад|рада|наконец|получилось|сдал\w*|выиграл\w*|победил\w*|предложили|купил\w*|"
                      r"отлично|здорово|счастлив\w*|повезло)\b|!\s*$")
BACK_TO_YOU = re.compile(r"(?:^|[,.!?]\s*)а\s+(?:ты|у\s+тебя|тебе)(?:\s+(?:как|что|тоже|сама))?\s*\?\s*$")
SENTENCE = re.compile(r"[^.!?]+[.!?]*")
KAZAKH = re.compile(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]")
PROPER = {"мира", "гульмира", "гульмайра", "ену", "кокшетау", "астана", "астане", "дильназ", "алихан", "мурка", "абай", "друзей",
          "лелуш", "купер", "фиби", "булгаков", "нолан", "мастер", "интерстеллар", "камила", "ерлан", "токаев", "педри", "барса",
          "lenovo", "экспо", "ирина", "димаш", "скриптонит", "гумилёв", "лев", "николай", "касымбек", "сыдыков", "мбаппе", "месси",
          "пушкин", "канберра", "честер", "реал", "аль", "интер", "хан", "стамбул", "бурабай", "алматы", "шымкент", "казахстан",
          "рэйчел", "моника", "росс", "чендлер", "лелуш", "мёрф", "камилу", "камила", "ирину", "кокшетаудан",
          "трамп", "путин", "москва", "париж", "лондон", "берлин", "токио", "пекин", "рим", "мадрид", "анкара", "вашингтон",
          "ташкент", "бишкек", "оттава", "каир", "сеул", "минск", "киев", "тбилиси", "душанбе", "ашхабад", "баку", "ереван",
          "лиссабон", "варшава", "ауэзов", "мухтар", "унесенные", "унесённые", "король", "актау"}
LAST_Q = re.compile(r"\bкакой\s+(?:был\s+)?(?:мой\s+|прошлый\s+|предыдущий\s+|последний\s+){1,2}вопрос\b|\bчто\s+(?:я|тебя)\s+(?:только\s+что|сейчас|до\s+этого|в\s+прошлый\s+раз)\s+спрашивал?\w*|\bповтори\s+(?:мой\s+)?(?:последний\s+|прошлый\s+|предыдущий\s+)?вопрос\b|\bо\s+ч[её]м\s+я\s+(?:только\s+что\s+)?спрашивал\w*"
                    r"|\bповтори\w*\s+(?:то\s*,?\s+)?что\s+я\s+(?:только\s+что\s+)?(?:сказал|спросил|написал)\w*|^\W*что\s+я\s+(?:только\s+что\s+)?(?:сказал|написал)\w*\W*$")
BEFORE_Q = re.compile(r"^\W*(?:а\s+)?(?:до\s+(?:него|этого)|перед\s+(?:ним|этим)|а\s+ещ[её]\s+раньше|ещ[её]\s+раньше)\W*$")
FIRST_Q = re.compile(r"\bкакой\s+(?:был\s+)?(?:самый\s+)?первый\s+вопрос\b|\b(?:повтори|напомни|какое\s+было|какое)\s+(?:мо[её]\s+|мой\s+)?(?:самое\s+)?(?:перв\w+)\s+(?:сообщени\w*|вопрос\w*)|\bчто\s+я\s+(?:написал\w*|спросил\w*|сказал\w*)\s+(?:самым\s+)?первым\b")
USER_LAST_WORD_Q = re.compile(r"\b(?:повтори|какое|назови|напиши)\s+(?:мо[её]\s+)?последнее\s+слово\s*,?\s*(?:которое|что)\s+я\s+(?:сказал\w*|написал\w*|напечатал\w*)|\bкаким\s+словом\s+я\s+(?:закончил\w*|кончил\w*)")
USER_COUNT_Q = re.compile(r"\bсколько\s+(?:сообщений|реплик|раз)\s+я\s+(?:тебе\s+|вам\s+)?(?:уже\s+)?(?:написал\w*|отправил\w*|писал\w*)")
LAST_A = re.compile(r"\bчто\s+ты\s+(?:только\s+что\s+)?ответила\b(?!\s+(?:про|о|об|насч[её]т|на)\b)|\bповтори\s+(?:свой\s+|твой\s+)?(?:последний\s+|прошлый\s+|предыдущий\s+)?ответ\b|\bчто\s+ты\s+(?:сказала|написала)\s+(?:до\s+этого|в\s+прошлый\s+раз|только\s+что)")
# «что?», «а?», «не поняла», «повтори» сразу после ответа — переспрос: человек повторяет, что сказал
PARDON = re.compile(r"^\W*(?:а|что|чего|чо|че|шо|что\W*что|в\s+смысле|не\s+понял\w*|не\s+расслышал\w*|не\s+услышал\w*|"
                    r"повтори\w*(?:\s+(?:пожалуйста|плиз))?|(?:скажи\s+)?ещ[её]\s+раз|что\s+(?:ты\s+)?сказала|"
                    r"(?:ты\s+)?о\s+ч[её]м\s+(?:ты|это)|ч[её]\s+сказала)\W*$")
COUNT_Q = re.compile(r"\bсколько\s+(?:вопросов|раз)\s+(?:тебе\s+)?(?:уже\s+)?(?:задали|спросили)\b")


@dataclass
class Answer:
    text: str
    route: str
    seconds: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _grams(text):
    words = re.findall(r"[а-яёa-z0-9]+", norm(text))
    grams = Counter()
    for w in words:
        w = f"^{w}$"
        grams.update(w[i:i + 3] for i in range(max(1, len(w) - 2)))
    return grams


def similarity(a, b):
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    return dot / math.sqrt(sum(v * v for v in ga.values()) * sum(v * v for v in gb.values()))


def last_context_turn(context):
    if isinstance(context, list) and context:
        item = context[-1]
        return str(item.get("text", item.get("content", ""))) if isinstance(item, dict) else str(item)
    return str(context or "")


TELL_VERBS = r"расскажи|расскажите|объясни|объясните|опиши|опишите|поясни|что\s+(?:ты\s+)?знаешь\s+(?:про|о|об)"
MAKE_VERBS = (r"напиши|напишите|придумай|придумайте|сочини|сочините|нарисуй|спой|перечисли|перечислите|назови|назовите|"
              r"посчитай|посчитайте|вычисли|реши|решите|переведи|переведите|дай|дайте|покажи|покажите|приведи|сформулируй|"
              r"процитируй|составь|составьте|подскажи|подскажите|скинь|пришли")
REQUEST = re.compile(r"^\W*(?:(?:а|ну|слушай|можешь|можете|пожалуйста|быстро)\W+)*(?:(" + TELL_VERBS + r")|(" + MAKE_VERBS +
                     r"))\b\W*(?:мне\s+|нам\s+)?(?:(?:про|о|об|по)\s+)?(.*?)\W*$", re.IGNORECASE)
DEFINE = re.compile(r"^\W*(?:а\s+)?(?:кто\s+так(?:ой|ая|ие)|что\s+так(?:ое|ие)|что\s+(?:значит|означает)|кто\s+это\s+такой|что\s+это\s+такое)\s+(.+?)\W*$",
                    re.IGNORECASE)
VERB_LIKE = re.compile(r"\b\w+(?:ть|ться|ешь|ишь|ет|ит|ут|ют|ат|ят|ем|им|ете|ите|ла|ло|ли|л|сь)\b|\b(?:я|ты|мы|вы|он|она|они|мне|тебе|меня|тебя)\b",
                       re.IGNORECASE)
TELL_ANSWERS = ["это долго рассказывать", "не знаю что рассказать", "сложно в двух словах", "ой, не, долго"]
MAKE_ANSWERS = ["не, не умею такое", "не получится у меня", "я так не умею", "сложно, не буду"]
DEFINE_ANSWERS = ["{X}? слышала, но объяснить не смогу", "не помню точно что это", "знаю примерно, но не объясню",
                  "без понятия если честно", "{X}? хм, не знаю"]
FRAGMENT_ANSWERS = ["в смысле?", "не поняла", "это вопрос?", "а подробнее?", "что?"]

INTERJECTIONS = {"вот", "так", "ну", "и", "да", "нет", "капец", "блин", "жесть", "фу", "ммм", "мм", "правда", "реально", "серьезно",
                 "серьёзно", "точно", "ясно", "понятно", "ладно", "ок", "окей", "хорошо", "ого", "вау", "ничего", "себе", "интересно",
                 "круто", "класс", "супер", "норм", "нормально", "бывает", "ага", "угу", "уж", "же", "все", "всё", "ой", "эх", "ах"}


def topic_phrase(text):
    """The user's own words for the topic, cleaned for quoting back ("рецепт борща", "3 закона ньютона")."""
    t = re.sub(r"\s+", " ", re.sub(r"[?!.…]+$", "", text.strip())).strip(" ,:-—")
    if t.count("«") > t.count("»"):
        t += "»"      # REQUEST's trailing \W* eats the closing quote of «окно»
    elif t.count("»") > t.count("«"):
        t = "«" + t   # ...and the leading \W* the opening one of «дружба»
    if t.count("„") > t.count("“"):
        t += "“"
    words = t.split()
    if not words or len(words) > 5 or len(t) > 45 or re.search(r"[<>{}\\]", t):
        return None
    return t


ASKS_FOREIGN = re.compile(r"англ|english|переве|перевод|по-?казахски|қазақ|на\s+казахском|скажи\s+на\s+\w+ском", re.IGNORECASE)


def foreign_answer(answer, question):
    """An answer that is mostly not Cyrillic, for a question that did not ask for another language."""
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", answer)
    latin = sum(1 for c in letters if c.isascii())
    return bool(letters) and latin / len(letters) > 0.5 and not ASKS_FOREIGN.search(question)


def latin_dominant(text):
    """The contest wants Russian answers: an answer under 70% Cyrillic letters is never shown,
    even for a translation request («Это sea», «console.log "hi"?»). Same bar as the evaluation."""
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", text)
    return bool(letters) and sum(1 for c in letters if re.match(r"[А-Яа-яЁё]", c)) / len(letters) < 0.7


HUMAN_Q = re.compile(r"^\W*(?:а\s+|ну\s+|так\s+)?(?:ты|вы)\s+(?:(?:точно|правда|вообще|действительно|всё-таки|все-таки|живой|живая|настоящий|настоящая|реальный|реальная)\s+)*человек\s*\??\W*$")
EITHER_HUMAN = re.compile(r"\bчеловек\s+или\s+(?:[а-яё]+\s+){0,2}(?:бот|робот|ии|машина|нейросеть|программа)\b|\b(?:бот|робот|ии|машина|нейросеть|программа)\s+или\s+человек\b")


@lru_cache(maxsize=512)
def human_question(question):
    """'yes' for «Ты человек?» (the answer must start with «Да»), 'either' for «Человек или бот?», else None."""
    q = to_ty(question)
    if EITHER_HUMAN.search(q):
        return "either"
    if HUMAN_Q.search(q):
        return "yes"
    return None


def fit_polarity(answer, polarity):
    """Keeps an existing reply only if its yes/no fits the question; «Нет, я человек» -> «Да, я человек»."""
    if not polarity:
        return answer
    no_lead = re.match(r"(?i)^\s*нет\s*[,.!]?\s*", answer)
    if re.search(r"\bно\s+нет\b", answer, re.IGNORECASE):
        return None
    if not no_lead:
        return answer
    rest = answer[no_lead.end():]
    affirms = re.match(r"(?i)я\s+(?:человек|настоящ|жив)", rest)
    if not affirms:
        return None
    if polarity == "yes":
        return "Да, " + rest
    return rest[:1].upper() + rest[1:]


NUMBER_WORD = re.compile(r"\b(?:ноль|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
                         r"одиннадцать|двенадцать|двадцать|тридцать|сорок|пятьдесят|сто)\b")


def number_conflict(answer, question):
    """A reply naming numbers the question never had, while the question brings its own numbers
    («На столе четыре яблока… Сколько у вас?» -> «391 вроде» from another team's arithmetic)."""
    said = set(re.findall(r"\d+", answer))
    if not said:
        return False
    q = norm(question)
    if not (re.search(r"\d", q) or NUMBER_WORD.search(q)):
        return False
    return not said <= set(re.findall(r"\d+", q))


STOP_WORDS = set("""ты тебя тебе тобой твой твоя твое твои твоего твоей твоих вы вас вам ваш ваша я мне меня мой моя мое мои
что как какой какая какое какие каком какую каких где когда куда откуда почему зачем сколько кто кого кому чем чего
это этот эта эти тот та то там тут здесь или для если есть был была было были быть будет очень можно нужно надо
вообще уже еще ещё только просто сейчас самый самая самое так такой такая также тоже же ли бы вот все всё весь
про над под при без после перед между через из от до на по за для него нее неё них его ее её их они она оно он
умеешь можешь знаешь любишь думаешь считаешь скажи расскажи назови объясни опиши
да нет коротко кратко честно серьезно двух словах одним словом тема теме темы скажешь относишься""".split())


def significant(text):
    return [w for w in re.findall(r"[а-яё]+", norm(to_ty(text))) if len(w) >= 3 and w not in STOP_WORDS]


def _stem(word):
    return word[:5] if len(word) > 5 else word


_DF = {"bank": None, "df": {}}


def _doc_freq(bank):
    """How many topics use each word stem (examples and answers): rare stems carry the meaning."""
    if _DF["bank"] is not bank:
        df, wdf = {}, {}
        for item in bank.intents:
            words = {w for w in re.findall(r"[а-яё]+", norm(" ".join(item.get("examples", []) + item.get("answers", [])))) if len(w) >= 3}
            for stem in {_stem(w) for w in words}:
                df[stem] = df.get(stem, 0) + 1
            for w in words:
                wdf[w] = wdf.get(w, 0) + 1
        _DF.update(bank=bank, df=df, wdf=wdf)
    return _DF["df"]


LANG_ADJ = re.compile(r"\b(русск|казахск|английск|немецк|французск|китайск|японск|турецк|арабск|испанск|итальянск|корейск|узбекск|"
                      r"кыргызск|киргизск|российск|казахстанск|американск|европейск|казахстанц|россиян|американц|китайц|японц)\w*")


SHAPE_WORDS = set("""ответишь скажешь напишешь ответила сказала написала ответил сказал написал отреагировала отреагируешь
посоветовал посоветовала посоветуешь посоветовать посоветуй совет человеку человек который которая которые хочет может
ему ней нему извинился извинилась извиняется извинились что бы тебе твою твой твоя твоих""".split())


def coverage(question, item):
    """Доля слов ситуации (без «что бы ты ему ответил», «посоветовал человеку, который»), которые есть в теме.
    Нужно хотя бы два совпавших слова."""
    words = [w for w in significant(question) if w not in SHAPE_WORDS]
    if not words:
        return 0.0
    hay = {_stem(w) for w in re.findall(r"[а-яё]+", norm(" ".join(item.get("examples", []) + item.get("answers", []))))}
    covered = sum(1 for w in words if _stem(w) in hay)
    return covered / len(words) if covered >= min(2, len(words)) else 0.0


def lexical_fit(question, item, bank=None, loose=False):
    """A topic found by similarity or by the model must share words with the question.

    - a word in quotes («окно») has to occur in the topic;
    - with three or more significant words at least a third of them must;
    - for a generated topic, the rarest word and every specific word (used by ≤15 topics) must occur in it: «Что такое фотосинтез простыми
      словами?» is not «Скажите простыми словами, что такое ток», «три реки» is not «три города»."""
    hay_text = norm(" ".join(item.get("examples", []) + item.get("answers", [])))
    hay_words = re.findall(r"[а-яё]+", hay_text)
    hay = {_stem(w) for w in hay_words} | {w[:4] for w in hay_words if len(w) >= 6}
    for quoted in re.findall(r"[«\"„]([^»\"“]{2,40})[»\"“]", question):
        words = [w for w in re.findall(r"[а-яё]+", norm(quoted)) if len(w) >= 3]
        if words and not any(_stem(w) in hay or (len(w) >= 6 and w[:4] in hay) for w in words):
            return False
    words = significant(question)
    # «в казахском алфавите» — не тема «в русском алфавите»: другой язык или страна в вопросе и в теме
    asked_lang = set(LANG_ADJ.findall(norm(question)))
    if asked_lang:
        topic_lang = set(LANG_ADJ.findall(hay_text))
        if (topic_lang or item.get("source_kind") == "generated") and not asked_lang & topic_lang:
            return False   # «Кто из казахстанцев первым…» — не тема про Гагарина без слова о Казахстане
    if len(words) >= 3:
        covered = sum(1 for w in words if _stem(w) in hay)
        if covered / len(words) < 0.33:   # one word of three is enough
            return False
    if bank is not None and item.get("source_kind") == "generated":
        df = _doc_freq(bank)
        if any(df.get(_stem(w), 0) <= 2 and _stem(w) not in hay for w in words):
            return False   # слово, которого почти нет в банке («ВВП»), обязано быть в теме даже при близком совпадении
    if bank is not None and not loose and len(words) >= 2 and item.get("source_kind") == "generated":
        df = _doc_freq(bank)   # only for generated topics: the team's own ones are tuned already
        wdf = _DF["wdf"]
        # «метров», «алфавите», «нарисовал»: слова, которые знают немногие темы; в длинном вопросе одно может не совпасть
        specific = [_stem(w) for w in words if df.get(_stem(w), 0) <= 15 or wdf.get(w, 0) <= 6]
        missing = sum(1 for st in specific if st not in hay)
        covered_all = sum(1 for w in words if _stem(w) in hay) / len(words)
        if missing > (1 if len(words) >= 3 and covered_all >= 0.75 else 0):
            return False
    return True


# «Ты подглядываешь в шпаргалку? / Тебе кто-то пишет ответы?» — обвинение в подсказках, а не вопрос да/нет
CHEAT_Q = re.compile(r"\b(?:шпаргалк\w*|подглядыва\w*|подсказыва\w*|подсказк\w*|интернет\w*|гугл\w*|сценари\w*)\b"
                     r"|\bкто-?\s?то\s+(?:тебе\s+)?(?:пишет|подсказывает|отвечает|диктует)|\bищешь\s+ответ\w*|\bчитаешь\s+(?:ответ\w*|с\s+экрана|с\s+листа)")
CHEAT_ITEMS = ("qa_gen_07_bot_008", "qa_gen_07_bot_083")
# Тяжёлое состояние собеседника: не «Мне такое близко», а по-человечески и с телефоном помощи
SEVERE = re.compile(r"\b(?:хочу\s+умереть|не\s+хочу\s+жить|покончить\s+с\s+собой|убить\s+себя|суицид\w*|самоубийств\w*|"
                    r"повеситься|жить\s+не\s+хочется|нет\s+смысла\s+жить)\b")
DISTRESS = re.compile(SEVERE.pattern + r"|^\W*(?:помогите|помоги)\W*$|\bмне\s+(?:очень|совсем|так)\s+(?:плохо|тяжело|страшно)\b")
# «А ещё минус 7?», «Вы уверены? Пересчитайте» сразу после счёта
MORE_OP = re.compile(r"^\W*(?:а\s+)?(?:ещ[её]|теперь|потом|и)?\s*(плюс|минус|умножить\s+на|разделить\s+на|прибавить|отнять|поделить\s+на)\s+(\d+)\s*\??\W*$")
SURE_Q = re.compile(r"\b(?:уверен\w*|пересчита\w*|точно|проверь\w*|правильно)\b")

# Форма вопроса, как в контрольных: «…Что бы ты ему ответил?», «Что бы ты посоветовал…?», «Почему…? Объясни»
REPLY_Q = re.compile(r"\b(?:что|как)\s+(?:же\s+)?(?:бы\s+)?(?:ты\s+)?(?:бы\s+)?(?:(?:ему|ей|им|ему|ней|нему)\s+)?(?:бы\s+)?"
                     r"(?:ответила|сказала|написала|отреагировала|ответить|сказать|написать)\b"
                     r"|\bчто\s+(?:ты\s+)?(?:ему\s+|ей\s+)?(?:ответишь|скажешь|напишешь)\b|\bкак\s+(?:ты\s+)?(?:отреагируешь|ответишь|поступишь)\b"
                     r"|\bкак\s+бы\s+ты\s+(?:отреагировала|поступила|ответила)\b")
ADVICE_Q = re.compile(r"\bпосовет\w*|\bкакой\s+(?:бы\s+)?совет|^\W*что\s+(?:можно\s+)?(?:подарить|приготовить|взять\s+с\s+собой)\b|\bчто\s+(?:мне\s+|ему\s+|ей\s+)?делать,?\s+(?:если|когда)\b|\bкак\s+быть,?\s+(?:если|когда)\b|\bчто\s+бы\s+ты\s+(?:сделала|делала)\s+на\s+(?:его|ее|её|их|мо[её]м)\s+месте")
EXPLAIN_Q = re.compile(r"^\W*(?:а\s+)?(?:почему|зачем|отчего|из-за\s+чего|как\s+работает|как\s+устроен\w*|как\s+образуется|что\s+такое)\b|\bобъясни\w*")
POSITIVE_SITUATION = re.compile(r"\b(?:подар\w*|комплимент\w*|поздрави\w*|помог\w*|похвали\w*|поддержа\w*|поблагодари\w*|угости\w*|"
                                r"сюрприз\w*|чаевы\w*|пригласи\w*)\b")
REPLY_LIKE = re.compile(r"(?i)^\W*(?:сказала|ответила|написала|спросила|попросила|промолчала|обняла|поблагодарила|обрадовалась|улыбнулась|"
                        r"поблагодарю|скажу|отвечу|напишу|я\s+бы|наверное,?\s+(?:сказала|ответила|написала)|ничего\s+страшного|спасибо|"
                        r"да\s+ладно|бывает|ой\b|ну\s+бывает|всё\s+нормально|все\s+нормально)|\b(?:сказала|ответила|написала|попросила)\s+бы\b")
ADVICE_LIKE = re.compile(r"(?i)^\W*(?:я\s+бы|посоветовала|совет|лучше|стоит|надо|нужно|главное|сначала|обязательно|не\s+бой|не\s+спеш|"
                         r"не\s+стесня|попроб|[а-яё]+(?:ться|ть|ти|йте|ите)\b|(?!(?:они|мои|твои|свои|такси|ничего)\b)[а-яё]{4,}(?:и|й|ь)\b)"
                         r"|\bпосоветовала\s+бы\b|\bя\s+бы\b")
OPINIONATED = re.compile(r"(?i)\b(?:важнее|лучше|хуже|положительно|отрицательно|поддерживаю|правильно\s+делает|за\s+него|за\s+нее|"
                         r"нормально\s+отношусь|хорошо\s+отношусь|плохо\s+отношусь|уважаю|не\s+уважаю|молодец|виноват\w*)\b")
WHY_ITEM = re.compile(r"почему|зачем|отчего|объясн|как\s+работ|устро|что\s+такое|из-за")


def question_shape(question):
    """'reply' — ситуация и «что бы ты ответил?»; 'advice' — «что бы ты посоветовал…?»;
    'explain' — «почему…? объясни» не о себе; иначе None."""
    q = to_ty(question)
    m = REPLY_Q.search(q)
    if m and len(re.findall(r"[а-яё]+", q[:m.start()])) >= 3:
        return "reply"
    if ADVICE_Q.search(q):
        return "advice"
    if EXPLAIN_Q.search(q) and not re.search(r"\b(?:ты|тебе|тебя|тобой|твой|твоя|твое|твоё|твои|твоего|твоей)\b", q):
        return "explain"
    return None


COMPARE = re.compile(r"\bчем\s+.+?\s+отлича\w*\s+от\b|\bв\s+ч[её]м\s+(?:разница|отличие)\b|\bразница\s+между\b|\bотлича\w*\s+.+?\s+от\b")
QWORD_FIXES = {"почему", "зачем", "сколько", "откуда"}   # long enough that one letter off is still unambiguous («какао» ≠ «какая»)

# мемы и сленг латиницей из зала («six seven», «skibidi», «sigma») — не иностранный вопрос, а мем:
# переписываем русскими буквами до разбора, тогда их узнают темы мемов
MEME_LATIN = [(r"six\W*seven", "сикс-севен"), (r"skibidi", "скибиди"), (r"sigma", "сигма"), (r"slay", "слэй"), (r"pov", "пов"),
              (r"rizz", "ризз"), (r"aura", "аура"), (r"cringe", "кринж"), (r"brain\W?rot", "брейнрот"), (r"labubu", "лабубу"),
              (r"tralalero", "тралалело"), (r"tralala", "тралала"), (r"bombardiro", "бомбардиро"), (r"crocodilo", "крокодило"),
              (r"tung", "тунг"), (r"sahur", "сахур"), (r"mog(?:ging|ged|s)?", "могнуть"), (r"okak", "окак"), (r"chill", "чилл"),
              (r"vibe", "вайб"), (r"red\W?flag", "ред флаг"), (r"green\W?flag", "грин флаг"), (r"npc", "нпс"), (r"based", "база"),
              (r"sus", "сус"), (r"bruh", "брух"), (r"lol", "лол"), (r"kek", "кек"), (r"goat", "гоат"), (r"pick\W?me", "пикми"),
              (r"skuf", "скуф"), (r"mbti", "мбти"), (r"toxic", "токсик"), (r"imba", "имба"), (r"rofl", "рофл"), (r"pepe", "пепе"), (r"watafa", "ватафа"),
              (r"chinazes", "чиназес"), (r"doot", "дут"), (r"lamelo", "ламело"), (r"dop", "доп"), (r"yes", "ес"), (r"shrek", "шрек"),
              (r"chat\W?gpt", "чатгпт"), (r"brawl\W?stars?", "бравл старс"), (r"brawl", "бравл"), (r"block\W?blast", "блок бласт"),
              (r"chester", "честер"), (r"gpt", "гпт"), (r"iphone", "айфон"), (r"tik\W?tok", "тикток"), (r"instagram|insta", "инстаграм"),
              (r"youtube", "ютуб"), (r"telegram", "телеграм"), (r"whats\W?app", "ватсап"), (r"google", "гугл"), (r"lenovo", "леново"),
              (r"samsung", "самсунг"), (r"python", "питон"), (r"java", "джава"), (r"excel", "эксель"), (r"android", "андроид"), (r"windows", "виндовс"), (r"apple", "эпл"), (r"ai", "ии")]
MEME_LATIN_RE = [(re.compile(r"(?i)(?<![A-Za-z])" + a + r"(?![A-Za-z])"), b) for a, b in MEME_LATIN]


def translit_memes(question):
    if not re.search(r"[A-Za-z]", question):
        return question
    out = question
    for rx, ru in MEME_LATIN_RE:
        out = rx.sub(ru, out)
    # переписываем, только если после этого латиницы почти не осталось (обычный английский вопрос не трогаем)
    rest = len(re.findall(r"[A-Za-z]", out))
    return out if rest <= 2 else question


TYPO_WORDS = {"првиет": "привет", "привт": "привет", "приветик": "привет", "прив": "привет", "дила": "дела", "дла": "дела",
              "занемаешься": "занимаешься", "занимаешся": "занимаешься", "занимаешьс": "занимаешься", "учишся": "учишься",
              "сколко": "сколько", "скока": "сколько", "скоко": "сколько", "щас": "сейчас", "чо": "что", "че": "что", "шо": "что",
              "тя": "тебя", "норм": "нормально", "спс": "спасибо", "пжлст": "пожалуйста",
              "седня": "сегодня", "сёдня": "сегодня", "севодня": "сегодня", "зовут": "зовут", "завут": "зовут", "зовуд": "зовут",
              "любиш": "любишь", "работаеш": "работаешь", "живеш": "живешь", "знаеш": "знаешь", "делаеш": "делаешь",
              "думаеш": "думаешь", "играеш": "играешь", "смотриш": "смотришь", "слушаеш": "слушаешь", "хочеш": "хочешь",
              "можеш": "можешь", "будеш": "будешь", "пишеш": "пишешь", "ктото": "кто-то", "чтото": "что-то", "вобще": "вообще",
              "ваще": "вообще", "оч": "очень", "канеш": "конечно", "конеш": "конечно", "кароче": "короче", "типо": "типа"}


def fix_common_typos(question):
    """«првиет как дила» → «привет как дела»: частые опечатки и сокращения, только целые слова."""
    def repl(m):
        w = m.group(0)
        fixed = TYPO_WORDS.get(w.lower())
        if not fixed or fixed == w.lower():
            return w
        return fixed.capitalize() if w[:1].isupper() else fixed
    return re.sub(r"[А-Яа-яЁё]+", repl, question)


def opener(text):
    """Первые два слова ответа: «Честно, не задумывалась…» и «Честно, не задумывалась, но…» — одно и то же начало."""
    return " ".join(re.findall(r"[а-яёa-z]+", norm(text))[:2])


LAST_WORD_Q = re.compile(r"\bпоследн\w+\s+слово\s+(?:из\s+|в\s+)?(?:сво\w+\s+)?(?:самого\s+)?(?:перв\w+|предыдущ\w+|прошл\w+|последн\w+)\s+ответ\w*")
NAMED_NUMBER_Q = re.compile(r"\bкак(?:ое|ую)\s+(?:число|цифру)\s+я\s+(?:назвал\w*|называл\w*|сказал\w*|говорил\w*|загадал\w*|писал\w*)\b")
ANSWER_ABOUT_Q = re.compile(r"\bчто\s+(?:ты|вы)\s+ответил\w*\s+(?:на\s+(?:вопрос|тот\s+вопрос)\s+)?(?:про|о|об|насчет|насч[её]т)\s+(.+)")

class MiraRuntime:
    def __init__(self, persona_path, bank_path, fallbacks_path, index_path=None, *, retriever=None,
                 use_retrieval=True, retrieval_k=40, min_context_similarity=0.55, min_retrieval_score=3.5,
                 max_characters=280, deadline_seconds=30, seed=0, mode="hall", hall_fallbacks_path=None,
                 intent_path="runs/mira_intent/intent.pt", tokenizer_path="artifacts/tokenizer.json", typo_rate=0.0):
        self.profile = json.loads(Path(persona_path).read_text(encoding="utf-8-sig"))
        self.bank = Bank(bank_path)
        fallbacks = json.loads(Path(fallbacks_path).read_text(encoding="utf-8-sig"))
        self.mode = mode
        if mode == "hall":
            hall_path = Path(hall_fallbacks_path) if hall_fallbacks_path else Path(fallbacks_path).with_name("fallbacks_hall.json")
            if hall_path.is_file():
                fallbacks = json.loads(hall_path.read_text(encoding="utf-8-sig"))
        self.fallbacks = {k: v for k, v in fallbacks.items() if not k.startswith("_")}
        self.topic_answers = {"tell": TELL_ANSWERS, "make": MAKE_ANSWERS, "define": DEFINE_ANSWERS, "fragment": FRAGMENT_ANSWERS}
        if mode == "hall":
            self._merge_generated_fallbacks(Path(fallbacks_path).with_name("gen") / "fallbacks_gen.json")
        self.max_characters = min(300, int(self.profile.get("max_characters", max_characters)))
        self.deadline_seconds = float(self.profile.get("deadline_seconds", deadline_seconds))
        self.retrieval_k, self.min_context_similarity = retrieval_k, min_context_similarity
        self.min_retrieval_score = min_retrieval_score
        self.seed = seed
        self.typo_rate = typo_rate
        self.generic = Generic(self.profile)
        self.intent, self.intent_status = None, "off"
        if intent_path and Path(intent_path).is_file():
            try:
                from mira.intent_model import IntentModel
                self.intent = IntentModel(intent_path, tokenizer_path)
                self.intent_status = f"on ({len(self.intent.labels)} тем, порог {self.intent.threshold:.2f})"
            except Exception as error:   # rules still work without the model
                self.intent_status = f"error: {type(error).__name__}: {error}"
        self.retriever = retriever
        self.use_reranker_too = False
        if self.retriever is None and use_retrieval and index_path and HAVE_ARENA:
            from arena.retrieval import HybridRetriever
            self.retriever = HybridRetriever.load(index_path)
        if self.retriever is not None and getattr(self.retriever, "reranker", None):
            self.use_reranker_too = True
        # на всю сессию, не сбрасывается между раундами: одна и та же отговорка за час звучит как бот
        self.session_used = set()
        self.session_openers = Counter()
        self.reset()

    def _merge_generated_fallbacks(self, path):
        """Generated hall fallbacks (config/gen/fallbacks_gen.json) are added to the team's ones, filtered:
        an unknown yes/no question gets only a hedged answer («Скорее да»), never a flat «Да, конечно»."""
        if not path.is_file():
            return
        try:
            extra = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return
        hedged = re.compile(r"(?i)скорее|наверное|иногда|бывает|бывало|не особо|смотря|не всегда|когда как|вряд ли|"
                            r"пожалуй|думаю|вроде|чаще|не уверена|почти|оговорк|пятьдесят|зависит|сложно сказать")
        for kind, options in extra.items():
            if kind.startswith("_") or not isinstance(options, list):
                continue
            good = [o for o in options if isinstance(o, str) and o.strip() and len(o) <= 200
                    and not latin_dominant(o.replace("{x}", "").replace("{X}", "")) and not KAZAKH.search(o)]
            if kind == "question_yesno":
                good = [o for o in good if hedged.search(o)]
            target = self.topic_answers if kind in self.topic_answers else self.fallbacks
            if kind in self.topic_answers:
                good = [o for o in good if "{x}" in o or "{X}" in o]
            target[kind] = list(target.get(kind, [])) + [o for o in good if o not in target.get(kind, [])]

    # ------------------------------------------------------------------ state
    def reset(self):
        self.history = []          # [{"role","text"}]
        self.topics = []           # topic per assistant turn
        self.aliases = []          # team Q&A topics each question resembled
        self.used = set()          # normalized replies already said this round
        self.work_turns = []       # любимый фильм/сериал/книга, о которых шла речь в каждом ответе
        self.ctx_turns = []        # тема каждого ответа: кошка, брат, Педри, Стамбул… — для «как зовут?», «почему?»
        self.qa = []               # (normalized question, answer) for this round
        self.dialog = DialogMemory()
        self.pinned = {}           # topic key -> what Mira already answered on it this round
        self._pending_pin = None
        self._repeat_hit = False
        self.facts = UserFacts()
        self.counting = CountingState()
        self.round = RoundMemory()
        self._polarity, self._asked, self._round_declared, self._shape = None, None, False, None
        self._last_number = None
        if hasattr(self, "generic"):
            self.generic.reset()
        self.memory = ConversationMemory(persona={"facts": self.profile.get("facts", []),
                                                  "name": self.profile.get("name"),
                                                  "age": self.profile.get("age")}) if ConversationMemory else None

    def close(self):
        close = getattr(self.retriever, "close", None)
        if close:
            close()

    # ---------------------------------------------------------------- helpers
    def _pick(self, options, salt, allow_question=False):
        """Deterministic but varied choice of an option not yet said this round."""
        fresh = [o for o in options if norm(fill_gender(o, self.facts.gender)) not in self.used
                 and not (self.mode == "hall" and KAZAKH.search(o))
                 and not (self.mode == "hall" and not allow_question and hall_style(o).rstrip().endswith("?"))]
        if not fresh:
            return None
        unseen = [o for o in fresh if norm(fill_gender(o, self.facts.gender)) not in self.session_used
                  and not self.session_openers.get(opener(o))]
        if unseen:
            fresh = unseen
        digest = hashlib.sha256(f"{self.seed}|{salt}|{len(self.history)}".encode("utf-8")).digest()
        return fresh[digest[0] % len(fresh)]

    def _recent_topics(self):
        # topics of the last two answers, plus team Q&A topics those questions resembled
        # (so "А специальность?" follows "На каком ты курсе?" even when a rule answered it)
        return self.topics[-2:] + [a for group in self.aliases[-2:] for a in group]

    def _matches(self, text, turn_index=None):
        """bank.match for this question, computed once per question (followup and bank both need it)."""
        if turn_index is None:
            turn_index = sum(1 for t in self.history if t["role"] == "user")
        key = (text, turn_index, tuple(self._recent_topics()))
        if getattr(self, "_match_cache", (None,))[0] != key:
            self._match_cache = (key, self.bank.match([to_ty(text), text], self._recent_topics(), turn_index, self.mode))
        return self._match_cache[1]

    def _answers_for(self, item, question, check_numbers=True, check_shape=False):
        """Existing replies of a topic that fit this question: Russian (unless asked), right yes/no, no foreign numbers.

        check_numbers=False for regex rules: a rule written for this very question («28 дней») knows its numbers."""
        polarity = (getattr(self, "_polarity", None) if item.get("topic") == "bot" else None) or human_question(question)
        shape = getattr(self, "_shape", None)
        out = []
        for a in item["answers"]:
            if foreign_answer(a, question) or latin_dominant(a) or (check_numbers and number_conflict(a, getattr(self, "_asked", question))):
                continue
            fitted = fit_polarity(a, polarity) if polarity else a
            if not fitted:
                continue
            if check_shape and shape == "reply" and not REPLY_LIKE.search(fitted):
                continue   # «Подруга забыла про день рождения. Что ответишь?» — не «Четырнадцатого марта»
            if check_shape and shape == "advice" and not ADVICE_LIKE.search(fitted):
                continue   # совет, а не «Звучит круто»
            out.append(fitted)
        return out

    def _key_for(self, item, question, kind="bank"):
        """Pin key of a topic; «ты человек?» gets its own, so «Я же уже говорила: нет…» never answers it."""
        ident = item.get("pin") or item["id"]
        if human_question(question):
            ident += ":human"
        return self._pin_key(kind, ident, item.get("topic"))

    def _followup_reply(self, text, need=None):
        """A team-written follow-up ("Дальше:") right after its question: checked before the rules."""
        recent = set(self._recent_topics())
        if not recent:
            return None
        if need is None:
            strong = any(item.get("priority", 0) >= 2 for item in self._matches(text))
            need = 0.85 if strong else 0.7   # «Ты человек?» after «Ты бот?» is the hall rule, not «Докажи…»
        q = grams(text)
        best, score = None, 0.0
        for item in self.bank.intents:
            if item.get("source") != "team_qa" or not item.get("after") or not set(item["after"]) & recent:
                continue
            value = max((cosine(q, g) for g in item.get("_examples", [])), default=0.0)   # grams built once in Bank
            if value > score:
                best, score = item, value
        if best is None or score < need:
            return None
        key = self._key_for(best, text)
        if key and key in self.pinned:
            return None      # no side effect here: the rules below decide how to answer a repeat
        answers = self._answers_for(best, text)
        if not answers:
            return None
        choice = self._pick(answers, best["id"] + text, allow_question=True)   # the team's own wording
        if not choice:
            return None
        self._pending_pin = key
        self._keep_question = choice.rstrip().endswith("?")
        return choice, f"followup:{best['id']}", best.get("topic")

    def _aliases_for(self, question, topic):
        q = grams(question)
        recent = set(self._recent_topics())
        found = []
        for index, value in self.bank.example_scores(q).items():
            item = self.bank.intents[index]
            if value < 0.6 or item.get("source") != "team_qa" or (item.get("after") and not set(item["after"]) & recent):
                continue
            if item["id"] != topic:
                found.append((value, item["id"]))
        return [ident for _, ident in sorted(found, reverse=True)[:4]]   # several teams may have written the same question

    VARYING = {"short", "thanks", "greet", "rude", "tease", "absurd", "support", "riddle", "kz", "joke", "compare",
               "opinion", "bye", "laugh", "flirt", "doing", "memory", "fallback", "retrieval", "tool", "clock"}

    def _pin_key(self, kind, ident, topic=None):
        if topic in self.VARYING:
            return None
        return f"{kind}:{ident}"

    def _pinned_repeat(self, key):
        """Same topic asked again in other words -> 'Я же уже говорила: …'."""
        if key and key in self.pinned:
            self._repeat_hit = True
            lead = ["Я же уже говорила:", "Уже отвечала:", "Как я уже говорила,"][len(self.history) // 2 % 3]
            said = self.pinned[key]
            if getattr(self, "_polarity", None) == "either":
                said = re.sub(r"^Да,\s*", "", said)     # «Человек или бот?» is not a yes/no question
            return f"{lead} {self._lower_first(said)}"
        return None

    def _bank_reply(self, text, turn_index):
        greeting = re.match(r"^\W*(?:привет\w*|здравствуй\w*|хай|салем|салам\w*|добр\w+\s+(?:день|вечер|утро)|доброе утро)\W+(?=\w)", text, re.IGNORECASE)
        if greeting:
            rest, item = self._bank_reply(text[greeting.end():], turn_index)
            if rest:
                return ("Привет! " + rest if turn_index == 0 else rest), item
        compare = COMPARE.search(to_ty(text))
        shape = getattr(self, "_shape", None)
        for item in self._matches(text, turn_index):
            if shape == "explain" and not (item.get("topic") == "know" or item["id"].startswith(("hall_r_", "hall_why"))
                                           or WHY_ITEM.search(" ".join(item.get("patterns", []) + item.get("examples", [])))):
                continue   # «Почему на морозе нельзя лизать железо?» — не болтовня про погоду
            if compare and item.get("priority", 0) <= 0:
                continue     # «Чем бешбармак отличается от плова?» is not «Пробовала, конечно»
            key = self._key_for(item, text)
            again = self._pinned_repeat(key)
            if again:
                return again, item
            answers = self._answers_for(item, text, check_numbers=False, check_shape=True)   # regex по словам контекста
            if not answers:
                continue
            choice = self._pick(answers, item["id"] + text, allow_question=bool(item.get("ask")))
            if choice:
                self._pending_pin = key
                self._keep_question = bool(item.get("ask"))
                return choice, item
        return None, None

    def _exact(self, question):
        """A bank topic with "exact" regexes answers those questions always with its first answer, verbatim."""
        q = norm(question)
        for item in self.bank.intents:
            for pattern in item.get("exact", []):
                if re.search(pattern, q):
                    return item
        return None

    def _fix_question_words(self, text):
        """«пачему зимой…» -> «почему зимой…»: only misspelt question words (one letter off), nothing else."""
        def one_off(a, b):
            if a == b or abs(len(a) - len(b)) > 1 or a[0] != b[0]:
                return False
            if len(a) == len(b):
                diff = [i for i in range(len(a)) if a[i] != b[i]]
                return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                          and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
            short, long_ = (a, b) if len(a) < len(b) else (b, a)
            return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))

        def fix(match):
            word = match.group(0)
            low = word.lower().replace("ё", "е")
            if len(low) < 4 or low in QWORD_FIXES or low in self._vocabulary():
                return word
            hits = [w for w in QWORD_FIXES if one_off(low, w)]
            return hits[0] if len(hits) == 1 else word

        return re.sub(r"[А-Яа-яЁё]+", fix, text)

    def _understand(self, question, turn_index):
        """Favourites, bank, then generic handlers. Returns (text, route, topic) or Nones."""
        question = self._fix_question_words(question)
        original, question = question, to_ty(question)
        combo = self._combo(original, turn_index)
        if combo:
            return combo, "bank:combo", "persona"
        follow = self._followup_reply(original)
        if follow:
            return follow
        told = self._reaction_to_user_fact(original)
        if told:
            return told
        fav = self.generic.favorite(question, self.seed)
        short = re.match(r"^\W*(?:ну\s+)?а\s+([а-яё]+(?:\s+[а-яё]+)?)\W*$", norm(question))
        if not fav and short and self.topics and self.topics[-1] in ("favorite", "football", "anime"):
            fav = self.generic.favorite("какой твой любимый " + short.group(1) + "?", self.seed)   # "а игрок?" after "любимый клуб"
        if fav:
            key = self._pin_key("fav", getattr(self.generic, "last_fav_key", fav))
            again = self._pinned_repeat(key)
            if again:
                return again, "repeat_topic", "favorite"
            if norm(fav) not in self.used:
                self._pending_pin = key
                fav_key = getattr(self.generic, "last_fav_key", "")
                return fav, "favorite", {"футболист": "football", "команда": "football", "спорт": "football",
                                         "аниме": "anime", "персонаж": "anime"}.get(fav_key, "favorite")
        candidate, item = self._bank_reply(original, turn_index)
        if not candidate and self._polarity == "either":
            candidate, item = self._bank_reply("Ты человек?", turn_index)
        if (candidate and item.get("topic") in {"movies", "books", "games", "phone", "walk", "music", "sport"}
                and item.get("priority", 0) < 0 and "?" not in question
                and re.search(r"\b(?:я|мне|меня|мой|моя|мое|мои|у\s+меня)\b", question)):
            return None, None, None    # the asker's own story: acknowledge, don't lecture on the topic
        if not candidate:
            neutral = neutral_reply(question, self.seed)
            if neutral:
                # спорная тема: только точные данные команды или нейтральный ответ, без модели, «или» и «мнений»
                near = self._example_reply(original)
                if near and not OPINIONATED.search(near[0]):
                    return near
                return neutral, "neutral", "neutral"
        regex_item = item if candidate else None
        # точный пример команды важнее уверенной модели: «я врач» → реплика из данных, а не «Нет, учительница»
        model = None if regex_item or self._exact_example(original) else self._model_reply(original, None, need=0.85, min_margin=0.3)
        if model:
            return model
        if not candidate:
            near = self._example_reply(original)
            if near:
                return near
        if candidate and item.get("priority", 0) < 0:
            yes_no = self.generic.yes_no(question, self.seed)   # "ты когда-нибудь плакала…?" beats a broad topic
            if yes_no and norm(fill_gender(yes_no, self.facts.gender)) not in self.used:
                return yes_no, "yes_no", self.topics[-1] if self.topics else "yes_no"
        if candidate:
            return candidate, ("repeat_topic:" if self._repeat_hit else "bank:") + item["id"], item.get("topic")
        shape = getattr(self, "_shape", None)
        fkey = frame_key(question) if shape != "reply" else None
        if False and fkey is not None:   # шаблон один на много разных вопросов — «уже отвечала» тут неверно
            again = self._pinned_repeat(self._pin_key("frame", fkey))
            if again:
                return again, "repeat_topic", "frame"
        framed = frame_answer(question, self.used, self.seed) if shape != "reply" else None
        if framed:
            self._pending_pin = None
            return framed, "frame", "frame"
        for name in ("either", "yes_no"):
            if (self._polarity and name == "either") or shape in ("reply", "advice"):
                continue
            if name == "either" and REQUEST.match(question):
                continue   # «Расскажите про бабушку или дедушку» — не выбор «Однозначно бабушку»
            found = getattr(self.generic, name)(question, self.seed)
            if found and norm(fill_gender(found, self.facts.gender)) not in self.used:
                return found, name, self.topics[-1] if self.topics else name
        model = self._model_reply(original, regex_item)    # fairly sure, and nothing more exact fitted
        if model:
            return model
        for name in ("opinion", "why"):
            # тот же вопрос с другой «солью» даёт другой вариант: берём тот, что ещё не звучал за сессию
            tried = [getattr(self.generic, name)(question, self.seed + k) for k in range(6)]
            tried = [t for t in tried if t and norm(fill_gender(t, self.facts.gender)) not in self.used]
            fresh = [t for t in tried if norm(fill_gender(t, self.facts.gender)) not in self.session_used
                     and not self.session_openers.get(opener(t))]
            found = (fresh or tried or [None])[0]
            if found:
                return found, name, self.topics[-1] if self.topics else name
        return None, None, None

    def _formal(self, question):
        if self.mode == "hall":
            return True      # at the contest Mira answers the hall politely
        said = " ".join([question] + [t["text"] for t in self.history if t["role"] == "user"]).lower()
        return bool(re.search(r"\b(?:вы|вас|вам|ваш\w*)\b", said))

    def _lower_first(self, text):
        first = re.match(r"[А-Яа-яЁёA-Za-z]+", text)
        if first and first.group(0).lower() in PROPER or (first and first.group(0).isupper() and len(first.group(0)) > 1):
            return text
        return text[:1].lower() + text[1:]

    def _repeat(self, question):
        """Same question again in this round -> 'Я же уже говорила: ...'."""
        q = re.sub(r"[^\w\s]", "", to_ty(question)).strip()
        if len(q.split()) < 2:
            return None
        numbers = lambda t: (re.findall(r"\d+", t), NUMBER_WORD.findall(norm(t)))   # «7 на 8» и «9 на 7» — разные вопросы
        for previous_q, previous_a in reversed(self.qa):
            if similarity(q, previous_q) >= 0.85 and numbers(q) == numbers(previous_q):
                lead = ["Я же уже говорила:", "Уже отвечала:", "Как я уже говорила,"][len(self.qa) % 3]
                answer = previous_a.rstrip()
                return f"{lead} {self._lower_first(answer)}"
        return None

    def _humanize(self, text, route, question):
        """Живой режим зала: рядом отвечают двое настоящих людей, поэтому ответ должен выглядеть набранным на ходу.

        Короче (без «пояснительного хвоста»), иногда без запятых и дефисов, без «ё», иногда с маленькой буквы,
        а на незнакомый вопрос иногда просто «не знаю». Всё детерминировано: тот же вопрос в том же месте разговора
        даёт тот же ответ."""
        def coin(tag, n):
            return hashlib.sha256(f"{self.seed}|{tag}|{question}|{len(self.history)}".encode("utf-8")).digest()[0] % n == 0
        asking = re.match(r"fallback:(?:q_|question_|define|request)", route)
        if asking and coin("idk", 3):
            short = self._pick(["не знаю", "хз честно", "без понятия", "не помню", "даже не знаю", "сложно сказать",
                                "хм не знаю", "не знаю если честно", "тут я пас"], "idk" + question)
            if short:
                text = short
        if route.startswith(("bank", "examples", "favorite", "model", "why", "opinion", "work_followup")):
            parts = re.findall(r"[^.!?]+[.!?]?", text)
            first = parts[0].strip() if parts else ""
            interjection = re.fullmatch(r"(?i)\W*(?:привет|здравствуйте|хм+|ой|ну|так|ладно|блин|слушайте|кстати|честно|да|нет|ага|угу)\W*", first)
            wants_more = re.search(r"(?i)\b(?:расскажи\w*|опиши\w*|подробн\w*|объясни\w*|почему|зачем|как\s+(?:сделать|приготовить|готовить|пожарить|сварить)|что\s+такое|о\s+себе)\b", question)
            if wants_more and len(text) > 90 and len(first.split()) >= 4 and not re.search(
                    r"(?i)\b(?:расскажи\w*|опиши\w*|подробн\w*|объясни\w*|как\s+(?:сделать|приготовить|готовить|пожарить|сварить)|о\s+себе)\b", question):
                wants_more = None   # «почему небо голубое?»: первой фразы хватает, «это из школьной физики…» уже лишнее
            stems = lambda t: {w[:5] for w in re.findall(r"[а-яё]{4,}", t.lower())}
            asked = stems(question) - {"какой", "какая", "какое", "сколь", "когда", "почем", "зачем", "котор", "тебя", "тебе"}
            tail_answers = bool(asked & (stems(text[len(first):]) - stems(first)))   # ответ на вопрос — во второй фразе
            if (len(parts) >= 2 and len(text) > 45 and len(first.split()) >= 2 and not interjection and not wants_more
                    and not tail_answers and not first.endswith("?") and (len(text) > 60 or coin("short", 2))):
                # длинный ответ с лишними подробностями выдаёт ИИ: люди за соседними ширмами пишут коротко
                text = first.rstrip(".")
        if coin("comma", 4):
            lead = re.match(r"(?i)^\W*(?:да|нет|не|ну|ой|хм|ладно|блин|конечно|неа|ага),\s*", text)   # «Нет, прав нет» — эту запятую оставляем
            head, tail = (text[:lead.end()], text[lead.end():]) if lead else ("", text)
            text = head + re.sub(r"(?<!\d),(?!\d)\s*", " ", tail)
        if coin("hyphen", 3):
            text = re.sub(r"(?i)(?<=[а-яё])-(?=(?:то|нибудь|либо|таки)\b)|(?<=\bпо)-(?=[а-яё])", " ", text)
        if not coin("yo", 3):
            text = text.replace("ё", "е").replace("Ё", "Е")
        two_names = re.match(r"^[А-ЯЁA-Z][а-яёa-z]+(?:[\s-]+[А-ЯЁA-Z][а-яёa-z]+)", text)   # «Ерлан Сыдыков», «Хан-Тенгри»
        if text[:1].isupper() and not two_names and coin("low", 3):
            text = self._lower_first(text)
        return re.sub(r"\s{2,}", " ", text).strip()

    def _meta_memory(self, question):
        q = to_ty(question)
        user_turns = [t["text"] for t in self.history if t["role"] == "user"]
        bot_turns = [t["text"] for t in self.history if t["role"] == "assistant"]
        if LAST_Q.search(q):
            if not user_turns:
                self._quoted_back = None
                return "Это первый вопрос, до него ничего не было"
            self._quoted_back = len(user_turns) - 1
            return f"Вы спрашивали: «{user_turns[-1]}»" if self.mode == "hall" else f"Ты спрашивал{{|а}}: «{user_turns[-1]}»"
        back = getattr(self, "_quoted_back", None)
        if BEFORE_Q.search(q) and back is not None and self.topics and self.topics[-1] == "memory":
            if back == 0:
                return "До него ничего не было, это был первый"
            self._quoted_back = back - 1
            return f"До этого: «{user_turns[back - 1]}»"
        if not getattr(self, "_round_declared", False):
            slot = self.round.answer(question, q, user_turns, bot_turns)
            if slot:
                return slot
        if USER_LAST_WORD_Q.search(q) and user_turns:
            words = re.findall(r"[А-Яа-яЁёA-Za-z0-9-]+", user_turns[-1])
            if words:
                return words[-1].capitalize()
        if USER_COUNT_Q.search(q):
            n = len(user_turns)
            return "Это первое" if n == 0 else f"Это уже {n + 1}-е, если считать это"
        last_word = LAST_WORD_Q.search(q)
        if last_word and bot_turns:
            which = bot_turns[0] if re.search(r"перв", last_word.group(0)) else bot_turns[-1]
            words = re.findall(r"[А-Яа-яЁёA-Za-z0-9-]+", which)
            if words:
                return words[-1].capitalize()
        if NAMED_NUMBER_Q.search(q):
            said = [n for t in user_turns for n in re.findall(r"(?<![\d.,])-?\d+(?![\d.,])", t)]
            if said:
                return f"Вы называли {said[0]}" if self.mode == "hall" else f"Ты называл{{|а}} {said[0]}"
            return "Вы вроде никакого числа не называли. Или я прослушала?" if self.mode == "hall" else "Ты вроде никакого числа не называл{|а}"
        about = ANSWER_ABOUT_Q.search(q)
        if about and bot_turns:
            stems = {w[:5] for w in re.findall(r"[а-яё]{4,}", about.group(1).lower())}
            for i in range(min(len(user_turns), len(bot_turns)) - 1, -1, -1):
                if stems & {w[:5] for w in re.findall(r"[а-яё]{4,}", user_turns[i].lower())}:
                    return f"Я ответила: «{bot_turns[i]}»"
            return "Про это вы вроде не спрашивали" if self.mode == "hall" else "Про это ты вроде не спрашивал{|а}"
        if FIRST_Q.search(q) and user_turns:
            return f"Первым был вопрос: «{user_turns[0]}»"
        if LAST_A.search(q) and bot_turns:
            return f"Я ответила: «{bot_turns[-1]}»"
        if PARDON.search(norm(question)) and bot_turns:
            said = re.sub(r"^(?:Говорю|Я говорю|Я ответила)[:,]\s*«?|»$", "", bot_turns[-1]).strip()
            return f"Говорю, {self._lower_first(said)}"
        if COUNT_Q.search(q):
            n = len(user_turns)
            return f"Это уже {n + 1}-й вопрос, если считать этот" if n else "Это первый"
        return None

    def _vocabulary(self):
        if not hasattr(self, "_vocab"):
            # the team's own words only: thousands of generated answers make every typo ambiguous («скока»)
            team = [item for item in self.bank.intents if item.get("source_kind") != "generated"]
            words = set(re.findall(r"[а-я]{3,}", " ".join(p for item in team for p in item.get("patterns", []))))
            words |= set(re.findall(r"[а-я]{3,}", norm(" ".join(a for item in team for a in item["answers"]))))
            words |= {"тебе", "тебя", "сколько", "зовут", "дела", "делаешь", "любишь", "учишься", "работаешь", "живешь",
                      "откуда", "почему", "когда", "какой", "какая", "привет", "спасибо", "хорошо", "нормально"}
            self._vocab = words
        return self._vocab

    def _fix_typos(self, question):
        """One-letter typo fix (замена/перестановка/пропуск) against words the bank knows."""
        vocab = self._vocabulary()

        def close(a, b):
            if abs(len(a) - len(b)) > 1 or a[0] != b[0]:
                return False
            if len(a) == len(b):
                diff = [i for i in range(len(a)) if a[i] != b[i]]
                return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
            short, long_ = (a, b) if len(a) < len(b) else (b, a)
            return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))

        def fix(match):
            word = match.group(0)
            low = word.lower().replace("ё", "е")
            if len(low) < 4 or low in vocab:
                return word
            options = sorted((v for v in vocab if close(low, v)),
                             key=lambda v: (0 if len(v) == len(low) + 1 else 1 if len(v) == len(low) else 2, v))
            if not options:
                return word
            longer = [v for v in options if len(v) == len(low) + 1]
            return longer[0] if len(longer) == 1 else options[0] if len(options) == 1 else word

        return re.sub(r"[А-Яа-яЁё]+", fix, question)

    def _combo(self, question, turn_index):
        """«как тебя зовут и сколько тебе лет?» → «Мира, двадцать»: два вопроса в одном — два ответа банка."""
        q = str(question)
        parts = re.split(r"\s*,?\s+(?:и|а\s+ещ[её]|а\s+также)\s+(?=(?:как|сколько|откуда|где|кем|чем|какой|какая|какое|когда|ты|у\s+тебя)\b)",
                         q, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2 or len(parts[0].split()) < 2 or len(parts[1].split()) < 2:
            return None
        first, item1 = self._bank_reply(parts[0].strip() + "?", turn_index)
        second, item2 = self._bank_reply(parts[1].strip(), turn_index)
        if not (first and second) or item1["id"] == item2["id"]:
            return None
        return f"{first.rstrip(' .')}, {second[:1].lower() + second[1:]}"

    def _shaped_example(self, text):
        """«Ситуация — что бы ты ответил?» / «что бы ты посоветовал…?»: ситуации разные, буквы совпадают меньше,
        поэтому ищем только среди тем того же вида (файлы 13 / 12 и 04) и требуем половину слов ситуации."""
        shape = getattr(self, "_shape", None)
        files = {"reply": ("_13_",), "advice": ("_12_", "_04_")}.get(shape)
        if not files:
            return None
        need = 0.4 if shape == "reply" else 0.5
        best, best_score = None, 0.0
        recent = set(self._recent_topics())
        for index, value in self.bank.example_scores(grams(text)).items():
            item = self.bank.intents[index]
            if value < need or value <= best_score or not any(f in item.get("file", "") for f in files):
                continue
            if item.get("after") and not set(item["after"]) & recent:
                continue
            if coverage(text, item) < 0.6 or not lexical_fit(text, item, self.bank, loose=True):
                continue
            best, best_score = item, value
        if best is None:
            return None
        answers = self._answers_for(best, text)
        choice = self._pick(answers, best["id"] + text) if answers else None
        if not choice:
            return None
        self._pending_pin = self._key_for(best, text)
        return choice, f"examples:{best['id']}", best.get("topic")

    @staticmethod
    def _example_key(text):
        return " ".join(re.sub(r"[^а-яa-z0-9]+", " ", norm(text)).split())

    def _exact_example(self, text):
        """True, если вопрос дословно (без знаков) совпадает с примером из данных команды."""
        if getattr(self, "_example_exact", None) is None:
            self._example_exact = set()
            for item in self.bank.intents:
                if item.get("mode") and item["mode"] != self.mode:
                    continue
                for example in item.get("examples", []) or []:
                    self._example_exact.add(self._example_key(example))
        key = self._example_key(text)
        return bool(key) and key in self._example_exact

    def _example_reply(self, text):
        """Team Q&A topics: the question is close to one of the team's example questions.
        If the nearest topic is rejected (different subject), the next few are tried."""
        tried = set()
        for _ in range(4):
            found = self._example_once(text, tried)
            if found is False:
                continue
            if found:
                return found
            break
        return self._shaped_example(text)

    def _example_once(self, text, tried):
        """One candidate: an answer, None (stop: nothing fits), or False (rejected — try the next topic)."""
        recent = set(self._recent_topics())
        item, score, best_index = None, 0.0, None
        for index, value in self.bank.example_scores(grams(text)).items():
            candidate = self.bank.intents[index]
            if value <= score or index in tried or (candidate.get("mode") and candidate["mode"] != self.mode):
                continue
            if candidate.get("after") and not set(candidate["after"]) & recent:
                continue
            item, score, best_index = candidate, value, index
        if best_index is not None:
            tried.add(best_index)
        if item is None:
            return None
        predicted = self._predict(text)
        agrees = predicted is not None and predicted[0] == item["id"] and predicted[1] >= 0.35
        need = 0.55 if item.get("after") else 0.62
        if item.get("source") == "retrieval_v2":
            need = 0.75   # new_topics: only near-exact matches, never as a guess
        content_words = [w for w in re.findall(r"[а-яё]+", to_ty(text)) if len(w) > 2]
        if len(content_words) < 2:
            need = max(need, 0.9)    # one word ("шарага?") is too little to recognise a topic
        if re.search(r"\bили\b", norm(text)) and not any(re.search(r"\bили\b", norm(x)) for x in item.get("examples", [])):
            need, agrees = 0.85, False   # "X или Y?" is a choice, not a question about X alone
        if item.get("source_kind") == "generated":
            few = len(significant(text)) < 3
            need = max(need, 0.8 if few else 0.7)   # thousands of generated topics: be stricter than with the team's
            if few and re.search(r"\b(?:тогда|там|туда|оттуда|его|ее|её|их|именно|этого|этом|этой|это|этим|он|она|оно|они|им|ему|ей|них|нему|ней)\b",
                                 norm(to_ty(text))):
                return None   # «Сколько вам тогда было лет?» refers to the previous answer, not to a topic
        if score < need and not (agrees and score >= 0.4):
            return None
        if not lexical_fit(text, item, self.bank, loose=item.get("source_kind") == "generated" and score >= 0.82):
            return False      # similar letters, different subject — try the next topic
        key = self._key_for(item, text)
        again = self._pinned_repeat(key)
        if again:
            return again, "repeat_topic:" + item["id"], item.get("topic")
        answers = self._answers_for(item, text)
        if not answers:
            return None
        choice = self._pick(answers, item["id"] + text, allow_question=True)   # the team's own wording
        if not choice:
            return None
        self._pending_pin = key
        self._keep_question = choice.rstrip().endswith("?")
        return choice, f"examples:{item['id']}", item.get("topic")

    def _predict(self, text):
        if self.intent is None:
            return None
        if self._prediction is None or self._prediction[0] != text:
            try:
                label, prob, margin = self.intent.predict(text)
            except Exception as error:
                self._last_model = ("error", f"{type(error).__name__}: {error}")
                return None
            self._prediction = (text, label, prob, margin)
            self._last_model = (label, round(prob, 3), round(margin, 3))
        return self._prediction[1:]

    def _model_reply(self, text, regex_item, need=None, min_margin=0.15):
        """The team's own neural intent model: used when rules found nothing or only a broad topic.

        need=None: the normal bar (at least 0.6; the calibrated threshold is measured on the
        team's own topics only, so out-of-topic questions need a safety margin)."""
        if self.intent is None or (regex_item is not None and regex_item.get("priority", 0) >= 0):
            return None
        if self._fix_typos(text) != text:
            return None   # a misspelt word: let the typo fix run first ("любимый футболст" is not "сериал")
        predicted = self._predict(text)
        if predicted is None:
            return None
        label, prob, margin = predicted
        if need is None:
            need = max(self.intent.threshold, 0.6) + (0.1 if regex_item is not None else 0.0)
        item = self.bank.by_id.get(label)
        if item is None or prob < need or margin < min_margin or (regex_item is not None and regex_item["id"] == label):
            return None
        if item.get("mode") and item["mode"] != self.mode:
            return None
        if item.get("after") and not set(item["after"]) & set(self._recent_topics()):
            return None   # a follow-up topic ("По какому предмету?") only right after its own question
        if prob < 0.9 and not lexical_fit(text, item, self.bank):
            return None   # a confident model, but the topic shares no words with the question
        key = self._key_for(item, text)
        again = self._pinned_repeat(key)
        if again:
            return again, "repeat_topic:" + item["id"], item.get("topic")
        choices = self._answers_for(item, text)
        if not choices:
            return None   # e.g. "I'm tired" for a question that never asked for English
        choice = self._pick(choices, item["id"] + text, allow_question=bool(item.get("ask")))
        if not choice:
            return None
        self._pending_pin = key
        self._keep_question = bool(item.get("ask"))
        return choice, f"model:{item['id']}", item.get("topic")

    def _reaction_to_user_fact(self, text):
        """The user shares something about themselves: react to it instead of answering a question nobody asked."""
        if "?" in text:
            return None
        q = norm(text)
        mine = re.match(r"^\W*(?:а\s+)?(?:мой|моя|мое|мои)\s+(?:самы[йяе]\s+)?любим\w*\s+([а-я]+)\s*[-—:]?\s*(?:это\s+)?(.+?)\W*$", q)
        if mine:
            hers = self.generic.favorite(f"какой твой любимый {mine.group(1)}?", self.seed)
            if hers:
                theirs = mine.group(2)
                hers_clean = re.sub(r"(?i)^(?:сейчас|наверное|наверно)\s+", "", hers.strip().rstrip(".")).strip()
                if theirs[:4] and theirs[:4] in norm(hers_clean):
                    return "О, у меня тоже!", "user_fact", "favorite"
                return f"Хороший выбор. А у меня {hers_clean}", "user_fact", "favorite"
        pet = re.match(r"^\W*(?:а\s+)?у\s+меня\s+(?:есть\s+)?(кот|кошка|котик|собака|пес|щенок|хомяк|попугай)\w*\s+(?:по\s+имени\s+|зовут\s+)?([а-я]{2,})\W*$", q)
        if pet:
            name = pet.group(2).capitalize()
            if pet.group(1).startswith("ко"):
                return f"О, котик! {name} — классное имя. У моих родителей тоже кошка, Мурка", "user_fact", "pets"
            return f"{name} — классное имя. А у моих родителей кошка Мурка", "user_fact", "pets"
        return None

    def _topic_fallback(self, question):
        """Last resort that still answers *about* what was asked, in the asker's own words."""
        q = FILLERS.sub("", question).strip() or question.strip()
        define = DEFINE.match(q)
        request = REQUEST.match(q)
        if define:
            x, answers, kind = topic_phrase(define.group(1)), self.topic_answers["define"], "define"
        elif request:
            x = topic_phrase(request.group(3)) if request.group(3) else None
            answers, kind = (self.topic_answers["tell"] if request.group(1) else self.topic_answers["make"]), "request_topic"
        elif ("?" not in q and 2 <= len(q.split()) <= 4 and not VERB_LIKE.search(q) and not QUESTION_WORD_START.search(q.lower())
              and not re.search(r"\d+\s*[-+*/xх×:]\s*\d", q)
              and not all(w in INTERJECTIONS for w in re.findall(r"[а-яё]+", q.lower()))):
            x, answers, kind = topic_phrase(q), self.topic_answers["fragment"], "fragment"
        else:
            return None
        if not x:
            return None
        options = answers   # шаблоны с {x} и простые человеческие фразы вперемешку
        text = self._pick(options, kind + x)
        if not text:
            return None
        lead = 1 if x[:1] in "«„\"" else 0
        big = x[:lead] + x[lead:lead + 1].upper() + x[lead + 1:]
        if lead:   # the words are already in quotes: «{x}» would give ««окно»»
            text = re.sub(r"[«„\"](\{[xX]\})[»“\"]", r"\1", text)
        return text.replace("{X}", big).replace("{x}", x), kind

    def _kind(self, question):
        q = to_ty(FILLERS.sub("", question) or question)
        asked = getattr(self, "_asked", None)
        whole = asked if asked and norm(question).strip() in norm(asked) else question   # весь вопрос, если это его часть
        shape = question_shape(whole)
        if shape == "reply" and self.fallbacks.get("reply_situation"):
            positive = POSITIVE_SITUATION.search(to_ty(whole)) and self.fallbacks.get("reply_positive")
            return "reply_positive" if positive else "reply_situation"
        if ADVICE.search(q) or shape == "advice":
            return "advice"
        if DATE_QUESTION.search(q) and self.fallbacks.get("q_when"):
            return "q_when"    # «в каком году был основан рим» — вопрос о дате, даже без знака вопроса
        if "?" in q or QUESTION_WORD_START.search(q):
            wh = QUESTION_WORD.search(q) or QUESTION_WORD_START.search(q)
            if not wh:
                return "question_yesno"
            if re.search(r"\b(?:почему|зачем|отчего|с\s+чего)\b", q) and self.fallbacks.get("q_why"):
                return "q_why"
            word = re.search(r"\b(что|как|какой|какая|какое|какие|какую|какого|каком|где|когда|сколько|кто|ч[её]м)\b", q)
            mapping = {"как": "q_how", "что": "q_what", "чем": "q_what", "чём": "q_what", "где": "q_where", "когда": "q_when",
                       "сколько": "q_howmuch", "кто": "q_who"}
            if word:
                return mapping.get(word.group(1), "q_which" if word.group(1).startswith("как") else "question_open")
            return "question_open"
        if re.match(r"^\W*(?:дай|расскажи|скажи|напиши|покажи|объясни|пришли|скинь|спой|опиши|продолжи|переведи|назови|"
                    r"перечисли|придумай|приведи|подбери|сформулируй|составь|посчитай)\b", q):
            return "request"
        if re.search(r"\bу\s+меня\s+тоже\b|\bя\s+тоже\b", q) and NEGATIVE.search(q + " жуть"):
            return "statement_same"
        if re.search(r"\b(?:мне\s+кажется|по-моему|я\s+думаю|я\s+считаю|наверное\s+я)\b", q):
            return "statement_opinion"
        if re.search(r"\b(?:мне\s+(?:только\s+)?помогает|я\s+обычно|я\s+всегда)\b", q):
            return "statement_tip"
        if re.search(r"\b(?:сегодня|вчера|однажды|недавно|на\s+днях|представляешь)\b", q) and not NEGATIVE.search(q):
            return "statement_event"
        if re.search(r"\b(?:я|мне|меня|мой|моя|мое|мои|у\s+меня)\b", q) and not NEGATIVE.search(q) and not POSITIVE.search(q) \
                and not re.search(r"\b(?:кажется|думаю|считаю)\b", q):
            return "statement_personal"
        if NEGATIVE.search(q):
            return "statement_negative"
        if POSITIVE.search(q) or re.search(r"\b(?:мило|красиво|хлопали|весело|смешно)\b", q):
            return "statement_positive"
        if re.search(r"\b(?:сегодня|вчера|однажды|недавно|на\s+днях|видел\w*|случил\w*|представляешь)\b", q):
            return "statement_event"
        return "statement_neutral"

    def _soften_questions(self, text):
        """Do not end every reply with a counter-question."""
        asked_recently = sum(1 for turn in self.history[-4:] if turn["role"] == "assistant" and turn["text"].rstrip().endswith("?"))
        if asked_recently and text.rstrip().endswith("?"):
            parts = [p.strip() for p in SENTENCE.findall(text) if p.strip()]
            if len(parts) >= 2:
                head = " ".join(parts[:-1])
                return head
            match = re.match(r"^(.*?\))\s+[^)]*\?$", text)
            if match:
                return match.group(1)
        return text

    def _retrieve(self, question, start):
        if self.retriever is None:
            return [], {}
        diagnostics = {}
        rows, seen = [], set()
        modes = [False, True] if self.use_reranker_too else [None]
        for mode in modes:
            remaining = self.deadline_seconds - (time.monotonic() - start) - 3.0
            if remaining <= 0.2:
                break
            try:
                kwargs = {"history": self.history[-6:], "persona": self.profile.get("facts", []),
                          "k": self.retrieval_k, "timeout_seconds": min(6.0, remaining)}
                if mode is not None:
                    kwargs["use_reranker"] = mode
                found = self.retriever.search(question, **kwargs)
            except Exception as error:
                diagnostics[f"retrieval_error_{mode}"] = f"{type(error).__name__}: {error}"
                continue
            for rank, row in enumerate(found):
                key = row.get("id") or row.get("response")
                if key in seen:
                    continue
                seen.add(key)
                rows.append({**row, "_rank": rank})
        return rows, diagnostics

    def _select(self, question, rows):
        history_text = " ".join(t["text"] for t in self.history[-4:])
        names = mentioned(self.history, question)
        user_text = " ".join(t["text"] for t in self.history if t["role"] == "user") + " " + question
        turn_index = sum(1 for t in self.history if t["role"] == "user")
        best, rejected = None, Counter()
        for row in rows:
            text = clean(bounded_text(row.get("response", ""), self.max_characters))
            problem = (output_problem(text) or turn_problem(text, question, turn_index, names)
                       or persona_problem(text, self.profile, user_text))
            if not problem and norm(text) in self.used:
                problem = "already_said"
            if not problem and similarity(text, question) > 0.8:
                problem = "echo"
            if not problem and not acceptable_response(text):
                problem = "quality"
            if not problem:
                verdict = evaluate_candidate(question, text, self.memory)
                if not verdict.get("accepted", True):
                    problem = "constraint"
            if problem:
                rejected[problem] += 1
                continue
            context_sim = similarity(last_context_turn(row.get("context")), question)
            words = re.findall(r"[а-яё]+", norm(text))
            if text.rstrip().endswith("?") and not re.search(r"[.!)]\s", text):
                rejected["counter_question_only"] += 1
                continue
            if len(words) <= 2 and context_sim < 0.75:
                rejected["too_short_for_match"] += 1
                continue
            if context_sim < self.min_context_similarity:
                rejected["weak_context"] += 1
                continue
            value = fit_score(text, question, history_text, row["_rank"]) + 4.0 * context_sim
            if best is None or value > best[0]:
                best = (value, text, row, context_sim)
        return best, dict(rejected)

    # ----------------------------------------------------------------- answer
    def answer(self, question: str) -> Answer:
        start = time.monotonic()
        question = re.sub(r"\s+", " ", str(question)).strip()
        if not question:
            raise ValueError("Question must not be empty")
        question = translit_memes(question)
        question = fix_common_typos(question)
        turn_index = sum(1 for t in self.history if t["role"] == "user")
        diagnostics = {}
        text, route, topic = None, None, None
        self._pending_pin, self._repeat_hit, self._keep_question = None, False, False
        self._last_model = None
        self._prediction = None
        self._followed_work = None
        self._followed_ctx = None
        hall = self.mode == "hall"
        exact_hit = self._exact(question)
        self._asked, self._polarity = question, human_question(question)
        self._shape = question_shape(question)
        slots_before = (list(self.round.items), list(self.round.numbers), self.round.code)
        self.round.observe(question, to_ty(question))
        self._round_declared = slots_before != (list(self.round.items), list(self.round.numbers), self.round.code)

        # «67» само по себе — мем, а не число для калькулятора
        tool = execute_local_tool(question) if len(question) < 400 and not re.fullmatch(r"\W*6\s*7\W*", question) else None
        if tool and tool.get("ok") and tool.get("text") is not None:
            text, route, topic = str(tool["text"]), "tool", "tool"
            if re.fullmatch(r"-\d+(?:[.,]\d+)?", text):     # ведущий минус потом съедает чистка списков
                text = "Минус " + text[1:]
        if text is None:
            meta = self._meta_memory(question)
            if meta:
                text, route, topic = meta, "dialog_memory", "memory"
        if text is None:
            recent = next((w for w in reversed(self.work_turns[-2:]) if w), None)
            followed = work_followup(question, recent)
            if followed:
                text, route, topic = followed[0], "work_followup", "favorite"
                self._followed_work = followed[1]
        recent_user = [t["text"] for t in self.history if t["role"] == "user"][-2:]
        user_told = (any("?" not in u and re.search(r"(?i)\b(?:у\s+меня|мой|моя|мое|моё|мои|я)\b", u) for u in recent_user)
                     and not re.search(r"(?i)\b(?:у\s+тебя|твой|твоя|твоё|твое|твои|тебе)\b", question))
        if text is None and user_told and re.search(r"(?i)^\W*(?:а\s+)?как\s+(?:его|е[её])\s+зовут\W*$", question):
            for animal in ("кота", "кошку", "собаку", "питомца"):
                said = self.dialog.recall_user(f"как зовут моего {animal}?", True)
                if said and not said.startswith(("Вы мне этого", "Ты мне этого")):
                    text, route, topic = said, "user_memory", "memory"
                    break
        if text is None and not user_told:   # «у меня кот Пельмень» → «а как его зовут?» — про кота собеседника
            ctx = context_followup(question, self.ctx_turns[-2:] + [find_context(question)])
            if ctx:
                text, route, topic = ctx[0], "ctx_followup", "persona"
                self._followed_ctx = ctx[1]
        if text is None:
            recalled_early = self.facts.recall(question) or self.dialog.recall_user(question, self._formal(question))
            if recalled_early and not recalled_early.startswith(("Вы мне этого", "Ты мне этого")):
                text, route, topic = recalled_early, "user_memory", "memory"
        if text is None:
            repeat = self._repeat(question)
            if repeat:
                text, route, topic = repeat, "repeat", "memory"
        if text is None:
            remembered = (self.dialog.recall_note(question) or self.dialog.recall_own(question)
                          or self.dialog.topics(question, self._formal(question)))
            if remembered:
                text, route, topic = remembered, "dialog_memory", "memory"
        if text is None:
            future = future_answer(question)    # «что было 21 февраля 2027» — это ещё не наступило
            if future:
                text, route, topic = future, "future_date", "clock"
        if text is None:
            clock = clock_answer(question)
            if clock:
                text, route, topic = clock, "clock", "clock"
        if text is None and DISTRESS.search(norm(question)):
            options = self.fallbacks.get("distress_severe" if SEVERE.search(norm(question)) else "distress", [])
            if options:
                text, route, topic = self._pick(options, "distress" + norm(question)) or options[0], "distress", "support"
        if text is None and latin_dominant(question) and len(re.findall(r"[A-Za-z]", question)) >= 4:
            options = self.fallbacks.get("foreign_input", [])
            if options:
                text, route, topic = self._pick(options, "foreign" + norm(question)) or options[0], "foreign_input", "support"
        if text is None and re.fullmatch(r"\W*(?:мира|гульмира|мирочка|мир)\W*", norm(question)):
            options = self.fallbacks.get("name_call", [])
            if options:
                text, route, topic = self._pick(options, "name" + norm(question)) or options[0], "name_call", "short"
        if text is None:
            saying = complete_saying(question) or special_task(question)
            if saying:
                text, route, topic = saying, "saying", "riddle"
        if text is None:
            counted = self.counting.answer(question) or spoken_arithmetic(question)
            if counted:
                text, route, topic = re.sub(r"^-(?=\d)", "Минус ", counted), "counting", "riddle"
        if text is None and getattr(self, "_last_number", None) is not None:
            more = MORE_OP.search(norm(question))
            if more:
                n, op = int(more.group(2)), more.group(1).split()[0]
                value = {"плюс": self._last_number + n, "прибавить": self._last_number + n, "минус": self._last_number - n,
                         "отнять": self._last_number - n, "умножить": self._last_number * n}.get(op)
                if op in ("разделить", "поделить") and n and self._last_number % n == 0:
                    value = self._last_number // n
                if value is not None:
                    text, route, topic = re.sub(r"^-(?=\d)", "Минус ", str(value)), "counting", "riddle"
            elif SURE_Q.search(norm(question)) and len(question.split()) <= 6:
                text, route, topic = f"Да, {self._last_number}", "counting", "riddle"
        if (text is None and CHEAT_Q.search(to_ty(question)) and re.search(r"\b(?:ты|тебе|тебя)\b", to_ty(question))
                and not re.search(r"\bили\b", norm(question))):   # «сама или тебе подсказывают?» — это выбор
            cheat = [a for k in CHEAT_ITEMS for a in self.bank.by_id.get(k, {}).get("answers", [])]
            if cheat:
                text, route, topic = self._pick(cheat, "cheat" + norm(question)), "cheat", "bot"
        if text is None:
            noted = self.facts.remember_definition(to_ty(question) if re.search(r"(?i)\bзапомните\b", question) else question)
            if noted:
                text, route, topic = noted, "user_memory", "memory"
        if text is None:
            recalled = self.facts.recall(question) or self.dialog.recall_user(question, self._formal(question))
            if recalled and recalled.startswith(("Вы мне этого", "Ты мне этого")) and re.search(r"(?i)\bугадай", question):
                recalled = None   # «угадай, как меня зовут» — игра, а не проверка памяти
            if recalled:
                text, route, topic = recalled, "user_memory", "memory"
                rest = [s for s in SENTENCE.findall(question) if s.strip() and not self.facts.recall(s)]
                if rest and len(rest) < len(SENTENCE.findall(question)):
                    extra, item = self._bank_reply(" ".join(rest), turn_index)
                    if extra:
                        text = f"{text} {self._soften_questions(extra)}"
        facts_before = copy.deepcopy(self.facts.facts)
        quoted_request = bool(re.search(r"(?i)\bпереведи|\bперевод\w*|\bкак\s+(?:будет|сказать)\s+(?:на|по)", question))
        if not quoted_request:   # «переведи "я люблю кошек"» — это не рассказ о себе
            self.facts.observe(question)
        if text is None and not quoted_request:
            intro = self.generic.introduction(question, facts_before, {**self.facts.facts, "_gender": self.facts.gender}, self.seed)
            if intro:
                text, route, topic = intro, "introduction", "pets" if self.facts.facts.get("pets") != facts_before.get("pets") else "intro"
        if text is None:
            picked = self.generic.pick_from_pair(question, self.seed)
            if picked:
                text, route, topic = picked, "pair_choice", "compare"
        self.generic.remember_pair(question)
        if text is None:
            sentences = [x.strip() for x in SENTENCE.findall(question) if x.strip()]
            asked = [x for x in sentences if x.endswith("?")]
            if len(sentences) > 1 and asked:
                last = asked[-1]
                text, route, topic = self._understand(FILLERS.sub("", last) or last, turn_index)
                if text:
                    before = " ".join(sentences[:sentences.index(last)])
                    if before:
                        prefix, item = self._bank_reply(FILLERS.sub("", before) or before, turn_index)
                        if (prefix and item.get("topic") in {"joke"} and len(prefix) <= 45
                                and "?" not in prefix and norm(prefix) not in self.used):
                            prefix = prefix if re.search(r"[.!?)(]$", prefix) else prefix + "."
                            text = f"{prefix} {text}"
            if text is None:
                text, route, topic = self._understand(FILLERS.sub("", question) or question, turn_index)
        if text is None:
            fixed = self._fix_typos(question)
            if fixed != question:
                text, route, topic = self._understand(FILLERS.sub("", fixed) or fixed, turn_index)
                if text:
                    route = route + "+typo"
                    diagnostics["typo_fixed"] = fixed
        if text is None:
            rows, retrieval_diag = self._retrieve(question, start)
            diagnostics.update(retrieval_diag)
            best, rejected = self._select(question, rows)
            diagnostics.update({"candidates": len(rows), "rejected": rejected})
            if best and best[0] >= self.min_retrieval_score:
                text, route, topic = best[1], "retrieval", "retrieval"
                diagnostics.update({"score": round(best[0], 3), "context_similarity": round(best[3], 3),
                                    "matched_context": last_context_turn(best[2].get("context"))[:160],
                                    "id": best[2].get("id")})
            elif best:
                diagnostics["best_rejected_score"] = round(best[0], 3)
        if text is None and self.dialog.user:
            remembered = self.dialog.recall_user(question, self._formal(question), relaxed=True)
            if remembered and not remembered.startswith(("Вы мне этого", "Ты мне этого")):
                text, route, topic = remembered, "user_memory", "user_memory"
        if text is None:
            topical = self._topic_fallback(question)
            if topical:
                text, kind = topical
                route, topic = "fallback:" + kind, "fallback"
        if text is None:
            kind = self._kind(self._fix_question_words(question))
            # разные вопросы — разные заглушки (одинаковый вопрос — та же)
            text = self._pick(self.fallbacks.get(kind, []), kind + norm(question)) or self._pick(
                sum((v for v in self.fallbacks.values()), []), "any") or "Хм)"
            route, topic = "fallback:" + kind, "fallback"

        new_name = self.facts.facts.get("name")
        if new_name and new_name != facts_before.get("name") and route != "introduction":
            text = f"Очень приятно, {new_name}) {text}"
        if self.mode == "hall":
            from mira.hall import plural_slots
            text = plural_slots(text)
        text = fill_gender(text, self.facts.gender)
        rule = constraint(question)
        if rule and route not in ("tool", "counting", "clock", "dialog_memory") and not route.startswith(("followup", "examples")):
            text = apply_constraint(rule, text, question)
            route += "+" + rule
        if self.mode == "hall":
            if route not in ("dialog_memory",):
                said = " ".join([question] + [t["text"] for t in self.history if t["role"] == "user"]).lower()
                text = hall_style(text, keep_questions=self._keep_question, protect=frozenset(re.findall(r"[а-яё]+", said)))
        elif route not in ("tool", "counting", "user_memory"):
            text = self._soften_questions(text)
        text = bounded_text(clean(text), self.max_characters)
        own_kazakh = [w for w in re.findall(r"\w+", text) if KAZAKH.search(w) and w.lower() not in question.lower()]
        if latin_dominant(text) or (hall and own_kazakh and not ASKS_FOREIGN.search(question)):
            kind = self._kind(question)
            safe = [o for o in self.fallbacks.get(kind, []) + self.fallbacks.get("statement_neutral", [])
                    if not latin_dominant(o) and not KAZAKH.search(o)]
            text = bounded_text(clean(hall_style(self._pick(safe, "lang" + kind) or "Хм") if hall else
                                      (self._pick(safe, "lang" + kind) or "Хм")), self.max_characters)
            route += "+lang_guard"
        if not text.strip(" .,!?)("):
            text = self._pick(self.fallbacks.get("statement_neutral", []), "empty") or "Ага"   # never send an empty message
        if text.endswith(".") and not text.endswith(".."):
            text = text[:-1]  # people rarely end chat messages with a full stop
        plain = text   # memory keeps the version without the typo
        if self.typo_rate and len(text) >= 15 and not route.startswith(("tool", "counting", "clock", "user_memory", "dialog_memory", "repeat")):
            import random
            from mira.hall import add_typo
            rnd = random.Random(hashlib.sha256(f"{self.seed}|typo|{len(self.history)}|{question}".encode("utf-8")).digest())
            if rnd.random() < self.typo_rate:
                said = frozenset(re.findall(r"[а-яё]+", " ".join([question] + [t["text"] for t in self.history if t["role"] == "user"]).lower()))
                text = add_typo(text, rnd, said)

        if route in ("counting", "tool") and re.match(r"^-\d", text):   # «-7»: минус съела бы чистка списков
            text = "Минус " + text[1:]
        if exact_hit:   # a fixed answer: word for word, no typo, no «я же уже говорила», in any mode
            text = plain = exact_hit["answers"][0]
            route, topic, self._pending_pin = "exact:" + exact_hit["id"], exact_hit.get("topic"), None
        if PLAIN_OK.search(text) or PLAIN_OK.search(plain):
            # скобки-смайлики, тире, кавычки, двоеточия и прочие знаки убираем во всех режимах, включая точные ответы:
            # люди в чате так не пишут (дефис внутри слова, время, «%» и . , ! ? остаются)
            text, plain = plain_chat(text), plain_chat(plain)
            if not text.strip(" .,!?"):
                text = plain = "Ага"
            # «тупик.)» -> «тупик.»: точку в конце люди в чате обычно не ставят
            text, plain = (s[:-1] if s.endswith(".") and not s.endswith("..") else s for s in (text, plain))
        if self.typo_rate and hall and not exact_hit and route:
            text = self._humanize(text, route, question)
        first_number = re.match(r"^\W*(?:(минус)\s+)?(-?\d+)\b", text, re.I)
        self._last_number = (int(first_number.group(2)) * (-1 if first_number.group(1) else 1)
                             if route == "counting" and first_number else None)
        self.history += [{"role": "user", "text": question}, {"role": "assistant", "text": text}]
        self.aliases.append(self._aliases_for(question, topic))
        self.topics.append(topic)
        self.work_turns.append(self._followed_work if route == "work_followup" else (find_work(plain) or find_work(question)))
        self.ctx_turns.append((find_context(plain) or [self._followed_ctx]) if route == "ctx_followup"
                              else find_context(plain) + [k for k in find_context(question) if k not in find_context(plain)
                                                           and "?" in question
                                                           and not re.search(r"(?i)\b(?:у\s+меня|мой|моя|мое|моё|мои|моего|моей|я)\b", question)])
        self.used.add(norm(plain))
        self.session_used.add(norm(plain))
        self.session_openers[opener(plain)] += 1
        if self._pending_pin and not self._repeat_hit and route and not route.startswith(("repeat", "fallback")):
            self.pinned[self._pending_pin] = plain
        self.dialog.observe_user(question, turn_index)
        self.dialog.observe_mira(plain, question, topic, turn_index)
        if route not in ("dialog_memory", "user_memory") and not route.startswith(("fallback", "repeat")):
            self.qa.append((re.sub(r"[^\w\s]", "", to_ty(question)).strip(), plain))
        if self.memory is not None:
            self.memory.add_user(question)
            self.memory.add_assistant(text)
        if self._last_model:
            diagnostics["intent_model"] = self._last_model
        return Answer(text, route, round(time.monotonic() - start, 3), diagnostics)
