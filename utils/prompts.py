from pypinyin import pinyin, Style

# examples
# todo: add loading from file? stable examples form db?
PROMPTS = [
    {"id": "greeting", "level": "HSK 1", "title": "Self-introduction",
     "text": "你好！我叫小明，我是学生。我住在北京，我喜欢喝茶，也喜欢听音乐。认识你很高兴。",
     "en": "Hello! My name is Xiaoming, I am a student. I live in Beijing, I like drinking tea and listening to music. Nice to meet you."},
    {"id": "tones-ma", "level": "HSK 1", "title": "The four tones of ma",
     "text": "妈妈骑马，马慢，妈妈骂马。麻布很好，我买了一块。",
     "en": "Mum rides a horse, the horse is slow, mum scolds the horse. The hemp cloth is nice, I bought a piece."},
    {"id": "weather", "level": "HSK 2", "title": "Weather",
     "text": "今天天气很好，天空是蓝色的。明天可能会下雨，所以我们应该带一把伞。",
     "en": "The weather is nice today, the sky is blue. Tomorrow it may rain, so we should bring an umbrella."},
    {"id": "restaurant", "level": "HSK 2", "title": "At the restaurant",
     "text": "服务员，请给我一碗面条和一杯水。这个菜太辣了，有没有不辣的？谢谢！",
     "en": "Waiter, please give me a bowl of noodles and a glass of water. This dish is too spicy, do you have a non-spicy one? Thanks!"},
    {"id": "jingyesi", "level": "Classic", "title": "静夜思 (Li Bai)",
     "text": "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
     "en": "Moonlight before my bed, I suspect it is frost on the ground. I raise my head to watch the moon, lower it and think of home."},
]

def with_pinyin(p: dict) -> dict:
    py = pinyin(p["text"], style=Style.TONE)
    return {**p, "pinyin": " ".join(s[0] for s in py)}

def all_prompts():
    return [with_pinyin(p) for p in PROMPTS]