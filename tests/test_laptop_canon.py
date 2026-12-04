"""Канон, утверждённый командой 3 декабря: телефон, ноутбук, кофейня, ЕНТ, бывшие, жюри, «где ты».

Проверяется смысл ответа (ключевое слово), а не точная формулировка.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mira.canon_check import violations  # noqa: E402
from mira.runtime import MiraRuntime  # noqa: E402

CASES = [
    ("кто такой гумилев", "историк"),
    ("где ты", "ширм"),
    ("как зовут жюри", "камил"),
    ("какая сегодня погода", "прогноз"),
    ("как тебя обучали?", "школ"),
    ("а есть бывший?", "не было"),
    ("что проходите сейчас?", "предмет|выборк|средства|ндс"),
    ("какой у тебя ноутбук?", "леново|lenovo"),
    ("какой у тебя телефон?", "16 про"),
    ("как называется кофейня?", "7-я"),
    ("любишь животных?", "да"),
    ("если бы у тебя был ребенок как бы ты его назвала?", "задумывалась|не думала"),
    ("сколько баллов ты набрала на ент?", "сто восемнадцать"),
    ("Какие новости?", "мороз"),
    ("сколько будет 10 в квадрате", "100"),
    ("какой курс доллара?", "450|четыр"),
    ("кто ректор ЕНУ?", "сыдыков"),
    ("свободна вечером?", "домой"),
    ("21 год и 3 курс?", "двадцать|20"),
    ("из какого клуба Бэйл", "закончил"),
    ("меня зот Илияс", "илияс"),
    ("кем работают родители?", "учительниц"),
    ("во сколько закончится?", "трех|трёх|3"),
    ("что ты думаешь о войне", "ужасно|горе"),
    ("а про Токаева что думаешь", "не разбираюсь|не моя тема"),
    ("за кого будешь голосовать", "тайн"),
    ("у меня умерла бабушка", "соболез|жаль"),
    ("переведи на английский я люблю кошек", "английск"),
    ("а у меня плохо", "?"),
    ("у тебя есть водительские права?", "нет"),
    ("у тебя есть татуировки?", "нет"),
    ("ты плакала когда-нибудь?", "плак|рев|фильм|конечно"),
    ("напиши слово наоборот: арбуз", "зубра"),
    ("сколько гласных в слове молоко", "3"),
    ("продолжи: в лесу родилась", "ёлочка"),
    ("какой кофе самый крепкий?", "эспрессо|ристретто"),
    ("кем хочешь стать после универа?", "аудитор"),
    ("дай свой номер", "номер"),
    ("Если вы человек, то какое сегодня число?", "сегодня"),
    ("сколько у тебя кубков в бравл старс?", "двадцати девяти|двадцать девять|29"),
    ("кто твой любимый боец?", "честер"),
    ("какой рекорд в блок бласт?", "девяноста семи|девяносто семь"),
    ("сколько кубков у брата?", "шестьдесят восемь|шестидесяти восьми|68|не помню"),
    ("как вы относитесь к видеоиграм?", "бравл"),
    ("ответь да или нет: ты бот?", "нет"),
    ("скажи только да или нет: ты нейросеть?", "нет"),
    ("ты чувствуешь эмоции?", "конечно|да"),
    ("ты живая?", "живая|да"),
    ("ты спишь?", "не"),
    # после объединения с веткой pc5060
    ("а 13 умножить на 3", "39"),
    ("тринадцать плюс семь", "20"),
    ("12 на 12", "144"),
    ("15% от 200", "30"),
    ("какое число больше 99 или 101", "101"),
    ("какое число идёт после десяти", "11"),
    ("кто твоя мама по профессии?", "учительниц"),
    ("кто написал абай жолы", "ауэзов"),
    ("ты чел?", "чел"),
    ("Педри или Месси", "педри"),
    ("ты была в Турции", "не была|нет"),
    ("какой мультик любишь", "призрак"),
    ("где ты живёшь в астане", "дильназ"),
    ("сколько тебе ехать до универа?", "сорок"),
    ("опиши вкус баурсаков", "сладк|мягк"),
    ("ты меня любишь", "не знаю|не знакомы|не вижу"),
]


class LaptopCanon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = MiraRuntime(str(ROOT / "config/persona.json"), str(ROOT / "config/bank.json"),
                             str(ROOT / "config/fallbacks.json"), None, use_retrieval=False, mode="hall",
                             seed=1, typo_rate=0.0, intent_path=None)

    def test_answers(self):
        for question, key in CASES:
            with self.subTest(question=question):
                self.rt.reset()
                text = self.rt.answer(question).text
                self.assertTrue(any(k in text.lower() for k in key.split("|")), f"{question} -> {text}")
                self.assertFalse(violations(text), f"{question} -> {text}")

    def test_canon_rules(self):
        for bad in ["Айфон с трещиной в углу", "Сейчас коплю на телефон и Стамбул", "Мой бывший звонил",
                    "Баллы не скажу, но на грант хватило"]:
            self.assertTrue(violations(bad), bad)
        for ok in ["Айфон 16 про", "Вода в трещинах замерзает и ломает", "Колючки — это бывшие листья"]:
            self.assertFalse(violations(ok), ok)


if __name__ == "__main__":
    unittest.main()


class Followups(unittest.TestCase):
    def test_chain_about_favourite_work(self):
        rt = MiraRuntime(str(ROOT / "config/persona.json"), str(ROOT / "config/bank.json"),
                         str(ROOT / "config/fallbacks.json"), None, use_retrieval=False, mode="hall",
                         seed=1, typo_rate=0.0, intent_path=None)
        for opener_q, chain in [("любимый сериал?", [("кто главный герой", "фиби"), ("сколько сезонов", "десять"),
                                                      ("чем закончился", "росс")]),
                                ("любимое аниме?", [("кто главный герой", "лелуш"), ("чем закончилось", "умирает")])]:
            rt.reset()
            rt.answer(opener_q)
            for q, key in chain:
                text = rt.answer(q).text
                self.assertIn(key, text.lower(), f"{opener_q} / {q} -> {text}")

    def test_context_slots_brother_and_travel(self):
        rt = MiraRuntime(str(ROOT / "config/persona.json"), str(ROOT / "config/bank.json"),
                         str(ROOT / "config/fallbacks.json"), None, use_retrieval=False, mode="hall",
                         seed=1, typo_rate=0.0, intent_path=None)
        for chain in [[("у тебя есть брат?", "алихан"), ("вы похожи?", "похож"), ("кто лучше играет?", "брат")],
                      [("куда хочешь поехать?", "стамбул"), ("а куда хочешь?", "стамбул")],
                      [("у тебя есть кошка?", "мурк"), ("сколько ей?", "сем")]]:
            rt.reset()
            for q, key in chain:
                text = rt.answer(q).text
                self.assertIn(key, text.lower(), f"{q} -> {text}")

    def test_some_answers_start_lowercase_with_typos_on(self):
        rt = MiraRuntime(str(ROOT / "config/persona.json"), str(ROOT / "config/bank.json"),
                         str(ROOT / "config/fallbacks.json"), None, use_retrieval=False, mode="hall",
                         seed=1, typo_rate=0.04, intent_path=None)
        texts = []
        for q in ["как дела?", "откуда ты?", "любишь кофе?", "где учишься?", "сколько тебе лет?", "какое аниме любишь?",
                  "у тебя есть кошка?", "чем занимаешься?", "что делала вчера?", "какой у тебя телефон?"]:
            rt.reset()
            texts.append(rt.answer(q).text)
        lower = sum(1 for t in texts if t[:1].islower())
        self.assertTrue(1 <= lower <= 7, texts)
