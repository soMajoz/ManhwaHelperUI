// ps_probe.jsx — Photoshop Text Collision Research
// Цель: измерить реальные текстовые метрики PS и сравнить с нашими расчётами
(function() {
    var doc = app.activeDocument;
    var originalRuler = app.preferences.rulerUnits;
    var originalType  = app.preferences.typeUnits;
    try {
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits  = TypeUnits.POINTS;

        var res = doc.resolution; // dpi

        // --- Create a test paragraph text layer ---
        var testW = 300;  // px
        var testH = 200;  // px
        var testX = 100;
        var testY = 100;
        var ratio = 72.0 / res; // px -> pt

        var testText = "\u0411\u0420\u0410\u0419\u0410\u041d\n\u041e\u0427\u041d\u0423\u041b\u0421\u042f!"; // БРАЙАН\nОЧНУЛСЯ!

        var layer = doc.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "ps_probe_test";

        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        ti.position = [new UnitValue(testX * ratio, 'pt'), new UnitValue(testY * ratio, 'pt')];
        ti.width    = new UnitValue(testW * ratio, 'pt');
        ti.height   = new UnitValue(testH * ratio, 'pt');
        ti.size     = new UnitValue(24 * ratio, 'pt'); // 24px font
        ti.font     = "ArialMT";
        ti.contents = testText;
        ti.justification = Justification.CENTER;

        // --- Read back geometry ---
        // textItem.bounds = [left, top, right, bottom] in RULER units (pixels here)
        var b = ti.bounds; // Array of UnitValues
        var inkLeft   = b[0].as('px');
        var inkTop    = b[1].as('px');
        var inkRight  = b[2].as('px');
        var inkBottom = b[3].as('px');

        // The "frame" is what we set: testX, testY, testW, testH
        var frameLeft   = testX;
        var frameTop    = testY;
        var frameRight  = testX + testW;
        var frameBottom = testY + testH;

        // Key deltas (how PS places text inside its frame)
        var deltaTop    = inkTop    - frameTop;   // + means ink is below frame top
        var deltaBottom = inkBottom - frameBottom; // - means ink is above frame bottom
        var deltaLeft   = inkLeft   - frameLeft;
        var deltaRight  = inkRight  - frameRight;

        var inkH = inkBottom - inkTop;
        var inkW = inkRight  - inkLeft;

        // --- Get raw metrics via ActionManager ---
        var idProp = stringIDToTypeID("property");
        var idTextLayer = stringIDToTypeID("textLayer");
        
        // Read textStyleRange to get actual font metrics
        var ref = new ActionReference();
        ref.putEnumerated(stringIDToTypeID("textLayer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        var desc = executeActionGet(ref);
        var textDesc = desc.getObjectValue(stringIDToTypeID("textKey"));
        
        // bounds from textKey
        var boundsDesc = textDesc.getObjectValue(stringIDToTypeID("bounds"));
        var bTop    = boundsDesc.getUnitDoubleValue(stringIDToTypeID("top"));
        var bBottom = boundsDesc.getUnitDoubleValue(stringIDToTypeID("bottom"));
        var bLeft   = boundsDesc.getUnitDoubleValue(stringIDToTypeID("left"));
        var bRight  = boundsDesc.getUnitDoubleValue(stringIDToTypeID("right"));

        // boundingBox is the REAL INK bounds (tight box)
        var hasBB = textDesc.hasKey(stringIDToTypeID("boundingBox"));
        var bbTop=0, bbBottom=0, bbLeft=0, bbRight=0;
        if (hasBB) {
            var bbDesc = textDesc.getObjectValue(stringIDToTypeID("boundingBox"));
            bbTop    = bbDesc.getUnitDoubleValue(stringIDToTypeID("top"));
            bbBottom = bbDesc.getUnitDoubleValue(stringIDToTypeID("bottom"));
            bbLeft   = bbDesc.getUnitDoubleValue(stringIDToTypeID("left"));
            bbRight  = bbDesc.getUnitDoubleValue(stringIDToTypeID("right"));
        }

        // Get textStyleRange for ascender/descender info
        var hasStyleRange = textDesc.hasKey(stringIDToTypeID("textStyleRange"));
        var ascender = 0, descender = 0, leading = 0, fontSize = 0;
        if (hasStyleRange) {
            var styleList = textDesc.getList(stringIDToTypeID("textStyleRange"));
            if (styleList.count > 0) {
                var firstStyle = styleList.getObjectValue(0);
                var styleProps = firstStyle.getObjectValue(stringIDToTypeID("textStyle"));
                if (styleProps.hasKey(stringIDToTypeID("size"))) {
                    fontSize = styleProps.getUnitDoubleValue(stringIDToTypeID("size"));
                }
                if (styleProps.hasKey(stringIDToTypeID("leading"))) {
                    leading = styleProps.getUnitDoubleValue(stringIDToTypeID("leading"));
                }
            }
        }

        // Build result string
        var result = "=== PS TEXT COLLISION PROBE ===\n";
        result += "Document DPI: " + res + "\n";
        result += "ratio (72/res): " + ratio.toFixed(4) + "\n\n";
        result += "--- FRAME (what we set) ---\n";
        result += "Frame: X=" + frameLeft + " Y=" + frameTop + " W=" + testW + " H=" + testH + "\n\n";
        result += "--- INK BOUNDS (textItem.bounds) ---\n";
        result += "Ink: L=" + inkLeft.toFixed(2) + " T=" + inkTop.toFixed(2) + " R=" + inkRight.toFixed(2) + " B=" + inkBottom.toFixed(2) + "\n";
        result += "Ink W=" + inkW.toFixed(2) + " H=" + inkH.toFixed(2) + "\n\n";
        result += "--- DELTAS (Ink - Frame) ---\n";
        result += "dTop=" + deltaTop.toFixed(2) + " (positive = ink below frame top)\n";
        result += "dBottom=" + deltaBottom.toFixed(2) + " (negative = ink above frame bottom)\n";
        result += "dLeft=" + deltaLeft.toFixed(2) + "\n";
        result += "dRight=" + deltaRight.toFixed(2) + "\n\n";
        result += "--- ACTION MANAGER: bounds (frame) ---\n";
        result += "AM.bounds: T=" + bTop.toFixed(2) + " B=" + bBottom.toFixed(2) + " L=" + bLeft.toFixed(2) + " R=" + bRight.toFixed(2) + "\n\n";
        result += "--- ACTION MANAGER: boundingBox (ink/tight) ---\n";
        if (hasBB) {
            result += "AM.boundingBox: T=" + bbTop.toFixed(2) + " B=" + bbBottom.toFixed(2) + " L=" + bbLeft.toFixed(2) + " R=" + bbRight.toFixed(2) + "\n";
            result += "BB Height=" + (bbBottom - bbTop).toFixed(2) + "\n";
            result += "BB vs Frame dTop=" + (bbTop - bTop).toFixed(2) + " dBottom=" + (bbBottom - bBottom).toFixed(2) + "\n";
        } else {
            result += "NOT AVAILABLE in this PS version\n";
        }
        result += "\n--- FONT METRICS ---\n";
        result += "fontSize (pt from AM): " + fontSize.toFixed(2) + "\n";
        result += "leading (pt from AM): " + leading.toFixed(2) + "\n";

        // Write to file
        var f = new File("c:/temp/ps_probe_result.txt");
        f.open("w");
        f.write(result);
        f.close();

        // alert("PROBE DONE. Results saved to c:/temp/ps_probe_result.txt\n\n" + result);

    } catch(e) {
        // alert("PROBE ERROR: " + e.message + " line:" + e.line);
    } finally {
        app.preferences.rulerUnits = originalRuler;
        app.preferences.typeUnits  = originalType;
        // Clean up test layer
        try {
            for (var i = 0; i < doc.artLayers.length; i++) {
                if (doc.artLayers[i].name === "ps_probe_test") {
                    doc.artLayers[i].remove();
                    break;
                }
            }
        } catch(e2) {}
    }
})();
