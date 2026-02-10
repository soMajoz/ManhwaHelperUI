
import os
import sys
from fontTools.ttLib import TTFont

def analyze_font_metrics(font_path):
    print(f"Analyzing: {font_path}")
    if not os.path.exists(font_path):
        print("Font not found")
        return

    try:
        tt = TTFont(font_path)
        
        print("\n--- OS/2 Table ---")
        if 'OS/2' in tt:
            os2 = tt['OS/2']
            print(f"usWinAscent: {os2.usWinAscent}")
            print(f"usWinDescent: {os2.usWinDescent}")
            print(f"sTypoAscender: {os2.sTypoAscender}")
            print(f"sTypoDescender: {os2.sTypoDescender}")
            print(f"sTypoLineGap: {os2.sTypoLineGap}")
            print(f"sxHeight: {getattr(os2, 'sxHeight', 'N/A')}")
            print(f"sCapHeight: {getattr(os2, 'sCapHeight', 'N/A')}")
            print(f"fsSelection: {os2.fsSelection}")
            # Check bit 7 (mask 0x0080 or 128)
            use_typo_metrics = (os2.fsSelection & 128) != 0
            print(f"USE_TYPO_METRICS (Bit 7): {use_typo_metrics}")
        else:
            print("No OS/2 table")

        print("\n--- hhea Table ---")
        if 'hhea' in tt:
            hhea = tt['hhea']
            print(f"ascent: {hhea.ascent}")
            print(f"descent: {hhea.descent}")
            print(f"lineGap: {hhea.lineGap}")
        else:
            print("No hhea table")

        print("\n--- head Table ---")
        if 'head' in tt:
            head = tt['head']
            print(f"unitsPerEm: {head.unitsPerEm}")
            print(f"yMax: {head.yMax}")
            print(f"yMin: {head.yMin}")

        upm = head.unitsPerEm if 'head' in tt else 1000
        print(f"\n--- SCALED TO 30pt (DPI=72) ---")
        scale = 30.0 / upm
        
        if 'OS/2' in tt:
            print(f"usWinAscent px: {os2.usWinAscent * scale:.2f}")
            print(f"sTypoAscender px: {os2.sTypoAscender * scale:.2f}")
        
        if 'hhea' in tt:
            print(f"hhea.ascent px: {hhea.ascent * scale:.2f}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Test with the problematic font
    path = r"C:\Users\1\AppData\Local\Microsoft\Windows\Fonts\2V_CCWILDWORDSROMAN_V3.ttf"
    analyze_font_metrics(path)
