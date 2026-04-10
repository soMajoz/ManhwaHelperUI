import win32com.client as win32
import json

def get_docs():
    try:
        app = win32.GetObject(None, "Photoshop.Application")
        print(f"Connected to Photoshop {app.Version}")
    except Exception as e:
        print(f"Failed to connect: {e}")
        return

    script = """
    (function() {
        var docs = [];
        for (var i = 0; i < app.documents.length; i++) {
            var doc = app.documents[i];
            docs.push(doc.name + "|" + doc.id);
        }
        return docs.join(";");
    })()
    """
    
    try:
        result = app.DoJavaScript(script)
        print("Raw result:", result)
        if result:
            docs = result.split(";")
            for i, d in enumerate(docs):
                parts = d.split("|")
                print(f"Doc: {parts[0]} (Index: {i + 1}, ID: {parts[1]})")
            
        # Also get active document
        active_script = """
        (function() {
            try {
                var doc = app.activeDocument;
                return doc.name + "|" + doc.id;
            } catch(e) {
                return "null";
            }
        })()
        """
        active_res = app.DoJavaScript(active_script)
        print("Active Doc:", active_res)

    except Exception as e:
        print(f"Error executing JSX: {e}")

if __name__ == "__main__":
    get_docs()
