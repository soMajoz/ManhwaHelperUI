# check_fonts.py
import photoshop.api as ps

app = ps.Application()
print(f"Всего шрифтов: {len(app.fonts)}")

# Ищем конкретный (например Anime Ace)
search = ""
for font in app.fonts:
    if search.lower() in font.name.lower(): # font.name - это отображаемое имя
        print(f"Name: {font.name} | PostScript: {font.postScriptName}")
