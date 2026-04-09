
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter

def main():
    print("Testing Photoshop Connection...")
    try:
        adapter = PhotoshopClientAdapter()
        if adapter.connect():
            print("Connected to Photoshop!")
            
            docs = adapter.get_open_documents()
            print(f"Open documents: {len(docs)}")
            for d in docs:
                print(f" - ID: {d.get('id')}, Name: {d.get('name')}")
                
            active = adapter.get_active_document()
            if active:
                print(f"Active document: {active.get('name')} (ID: {active.get('id')})")
            else:
                print("No active document.")
        else:
            print("Failed to connect to Photoshop.")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
