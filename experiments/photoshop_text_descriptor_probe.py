# -*- coding: utf-8 -*-
"""Offline probe for Photoshop's internal paragraph-text ActionDescriptor."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote


def jsx(font: str = "Calibri", size: float = 30.0, leading: float = 36.0, contents: str = "СТРОКА") -> str:
    return f"""(function(){{var doc=null;
function name(k){{try{{return typeIDToStringID(k);}}catch(e){{try{{return typeIDToCharID(k);}}catch(e2){{return ''+k;}}}}}}
function quote(s){{return '"'+encodeURIComponent(String(s))+'"';}}
function stringify(x){{if(x===null)return 'null';var t=typeof x;if(t==='string')return quote(x);if(t==='number'||t==='boolean')return ''+x;if(x instanceof Array){{var a=[];for(var i=0;i<x.length;i++)a.push(stringify(x[i]));return '['+a.join(',')+']';}}var p=[];for(var k in x)if(x.hasOwnProperty(k))p.push(quote(k)+':'+stringify(x[k]));return '{{'+p.join(',')+'}}';}}
function list(v){{var a=[];for(var i=0;i<v.count;i++)a.push(value(v,i,true));return a;}}
function desc(v){{var o={{}};for(var i=0;i<v.count;i++){{var k=v.getKey(i);o[name(k)]=value(v,k,false);}}return o;}}
function value(v,k,isList){{var t=isList?v.getType(k):v.getType(k);try{{
if(t===DescValueType.OBJECTTYPE)return desc(v.getObjectValue(k));
if(t===DescValueType.LISTTYPE)return list(v.getList(k));
if(t===DescValueType.STRINGTYPE)return v.getString(k);
if(t===DescValueType.DOUBLETYPE)return v.getDouble(k);
if(t===DescValueType.INTEGERTYPE)return v.getInteger(k);
if(t===DescValueType.LARGEINTEGERTYPE)return v.getLargeInteger(k);
if(t===DescValueType.UNITDOUBLE)return {{unit:name(v.getUnitDoubleType(k)),value:v.getUnitDoubleValue(k)}};
if(t===DescValueType.BOOLEANTYPE)return v.getBoolean(k);
if(t===DescValueType.ENUMERATEDTYPE)return {{enumType:name(v.getEnumerationType(k)),value:name(v.getEnumerationValue(k))}};
if(t===DescValueType.CLASSTYPE)return name(v.getClass(k));
if(t===DescValueType.ALIASTYPE)return v.getPath(k).fsName;
return {{unsupported:''+t}};
}}catch(e){{return {{error:e.message,type:''+t}};}}}}
try{{doc=app.documents.add(500,300,72,'MH_TEXT_DESCRIPTOR',NewDocumentMode.RGB,DocumentFill.TRANSPARENT);var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var ti=l.textItem;ti.kind=TextType.PARAGRAPHTEXT;ti.position=[50,50];ti.width=300;ti.height=100;ti.contents={json.dumps(contents, ensure_ascii=False)};ti.font={json.dumps(font)};ti.size={size};ti.useAutoLeading=false;ti.leading=new UnitValue({leading},'pt');var ref=new ActionReference();ref.putIdentifier(stringIDToTypeID('layer'),l.id);return stringify(desc(executeActionGet(ref)));
}}finally{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}}})();"""


def capture(output: Path) -> dict:
    import win32com.client

    raw = win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx())
    def decode(value):
        if isinstance(value, dict):
            return {unquote(key): decode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item) for item in value]
        return unquote(value) if isinstance(value, str) else value

    data = decode(json.loads(str(raw)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


if __name__ == "__main__":
    capture(Path("tmp/alt_frame_probe/text_descriptor.json"))
