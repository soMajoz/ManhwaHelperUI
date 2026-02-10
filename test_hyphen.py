import pyphen

dic = pyphen.Pyphen(lang='ru')
text = "сталкивалась..."
print(f"Testing '{text}'")
pairs = list(dic.iterate(text))
print(f"Hyphens: {pairs}")

text_clean = "сталкивалась"
print(f"Testing '{text_clean}'")
pairs_clean = list(dic.iterate(text_clean))
print(f"Hyphens: {pairs_clean}")

text_phrase = "Наша академия уже сталкивалась..."
print(f"Testing phrase: {text_phrase}")
words = text_phrase.split()
for w in words:
    h = list(dic.iterate(w))
    print(f"Word '{w}': {h}")
