"""Language detection by alphabet: enough for English, Russian and Kazakh."""

import re

NO_ANSWER = {
    "en": "I could not find the answer in the company documents.",
    "ru": "Я не нашёл ответа в документах компании.",
    "kk": "Компания құжаттарынан жауап таба алмадым.",
}
INCOMPLETE_ANSWER = {
    "en": "(The answer is not complete, because it reached the length limit. Ask me to continue.)",
    "ru": "(Ответ неполный: достигнут предел длины. Попросите меня продолжить.)",
    "kk": "(Жауап толық емес: ұзындық шегіне жетті. Жалғастыруымды сұраңыз.)",
}


def detect_language(text: str) -> str:
    # shortcut: every Latin text counts as English, use a real detector when you add such a language
    text = text.lower()
    cyrillic = len(re.findall(r"[а-яёәғқңөұүһі]", text))
    if cyrillic <= len(re.findall(r"[a-z]", text)):
        return "en"
    return "kk" if re.search(r"[әғқңөұүһі]", text) else "ru"
