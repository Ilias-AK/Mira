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
    ("что проходите сейчас?", "предмет"),
    ("какой у тебя ноутбук?", "lenovo"),
    ("какой у тебя телефон?", "16 про"),
    ("как называется кофейня?", "7-я"),
    ("любишь животных?", "люблю"),
    ("если бы у тебя был ребенок как бы ты его назвала?", "не задумывалась"),
    ("сколько баллов ты набрала на ент?", "сто восемнадцать"),
    ("Какие новости?", "мороз"),
    ("сколько будет 10 в квадрате", "100"),
    ("какой курс доллара?", "четыр"),
    ("кто ректор ЕНУ?", "сыдыков"),
    ("свободна вечером?", "домой"),
    ("21 год и 3 курс?", "двадцать"),
    ("из какого клуба Бэйл", "закончил"),
    ("меня зот Илияс", "илияс"),
    ("кем работают родители?", "медсестра"),
    ("во сколько закончится?", "до трёх"),
    ("что ты думаешь о войне", "ужасно|горе"),
    ("а про Токаева что думаешь", "не разбираюсь|не моя тема"),
    ("за кого будешь голосовать", "тайн"),
    ("у меня умерла бабушка", "соболез"),
    ("переведи на английский я люблю кошек", "английск"),
    ("а у меня плохо", "?"),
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
