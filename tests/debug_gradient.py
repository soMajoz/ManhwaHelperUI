import win32com.client as win32
import os
import tempfile


def get_full_dump():
    app = win32.GetObject(None, "Photoshop.Application")

    jsx = """
    (function() {
        function typeIDToString(typeID) {
            try { return typeIDToStringID(typeID); } catch(e) { return typeID; }
        }

        // Рекурсивный дампер
        function dumpObj(obj, indent) {
            var res = "";
            var count = obj.count;
            for (var i = 0; i < count; i++) {
                var key = obj.getKey(i);
                var keyStr = typeIDToString(key);
                var type = obj.getType(key);

                res += indent + keyStr + ": ";

                if (type == DescValueType.OBJECTTYPE) {
                    res += "OBJECT (" + typeIDToString(obj.getObjectType(key)) + ")\\n";
                    res += dumpObj(obj.getObjectValue(key), indent + "  ");
                } else if (type == DescValueType.LISTTYPE) {
                    res += "LIST\\n";
                } else if (type == DescValueType.BOOLEANTYPE) {
                    res += obj.getBoolean(key) + "\\n";
                } else if (type == DescValueType.STRINGTYPE) {
                    res += '"' + obj.getString(key) + '"\\n';
                } else if (type == DescValueType.INTEGERTYPE) {
                    res += obj.getInteger(key) + "\\n";
                } else if (type == DescValueType.DOUBLETYPE) {
                    res += obj.getDouble(key) + "\\n";
                } else if (type == DescValueType.ENUMERATEDTYPE) {
                    res += "ENUM (" + typeIDToString(obj.getEnumerationValue(key)) + ")\\n";
                } else if (type == DescValueType.UNITDOUBLE) {
                    res += obj.getUnitDoubleValue(key) + " (Unit)\\n";
                } else {
                    res += "[Unknown Type]\\n";
                }
            }
            return res;
        }

        try {
            var ref = new ActionReference();
            ref.putEnumerated(charIDToTypeID("Lyr "), charIDToTypeID("Ordn"), charIDToTypeID("Trgt"));
            var desc = executeActionGet(ref);

            if (desc.hasKey(stringIDToTypeID("layerEffects"))) {
                return "=== LAYER EFFECTS ===\\n" + dumpObj(desc.getObjectValue(stringIDToTypeID("layerEffects")), "  ");
            } else {
                return "NO LAYER EFFECTS FOUND. (Are you sure 'fx' is enabled?)";
            }
        } catch(e) { return "Error: " + e; }
    })();
    """

    fd, path = tempfile.mkstemp(suffix=".jsx", text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(jsx)

    result = app.DoJavaScriptFile(path, [], 1)
    try:
        os.remove(path)
    except:
        pass
    return result


if __name__ == "__main__":
    print("Выделите слой с Градиентом (через fx) и нажмите ENTER...")
    input()
    print(get_full_dump())
