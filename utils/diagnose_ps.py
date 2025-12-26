import win32com.client.gencache
import sys
import os


def diagnose():
    print("--- ЗАПУСК ДИАГНОСТИКИ PHOTOSHOP COM ---")

    # 1. Очистка кэша (иногда старый кэш мешает)
    try:
        if win32com.client.gencache.is_readonly:
            print("Внимание: кэш win32com только для чтения.")

        print("Попытка генерации статических прокси...")
        # Это самое важное: EnsureDispatch заставляет Python прочитать TypeLib Фотошопа
        # и создать жесткую привязку, вместо "угадывания" (dynamic dispatch)
        app = win32com.client.gencache.EnsureDispatch("Photoshop.Application.200")
        print("УСПЕХ: Статические прокси сгенерированы!")
        print(f"Объект приложения: {app}")

    except Exception as e:
        print(f"ОШИБКА генерации прокси: {e}")
        print("Попробуем старый добрый Dispatch...")
        try:
            app = win32com.client.Dispatch("Photoshop.Application.200")
            print("Динамический Dispatch работает.")
        except Exception as e2:
            print(f"Критическая ошибка подключения: {e2}")
            return

    # 2. Проверка метода SaveAs у активного документа
    try:
        if app.Documents.Count > 0:
            doc = app.ActiveDocument
            print(f"\nАктивный документ: {doc.Name}")

            # Пытаемся вытащить документацию метода, если она есть
            try:
                # В статическом режиме у методов есть __doc__
                print("\nСправка по методу SaveAs (из TypeLib):")
                print(doc.SaveAs.__doc__)
            except:
                print("Справка по методу SaveAs недоступна (вероятно, используется Dynamic Dispatch).")
        else:
            print("\nНет открытых документов для проверки методов.")
    except Exception as e:
        print(f"Ошибка доступа к документам: {e}")

    print("\n--- КОНЕЦ ДИАГНОСТИКИ ---")


if __name__ == "__main__":
    diagnose()
