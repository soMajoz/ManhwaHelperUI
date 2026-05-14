import os
import sys
from pathlib import Path


LABEL_STUDIO_ROOT = Path(r"D:\detect_bubble_dataset\.label_studio_venv\Lib\site-packages\label_studio")
PROJECT_ID = 11
STORAGE_PATH = Path(r"D:\detect_bubble_dataset\main_detection_expanded\images")
TITLE = "expanded-detection-images"
PROJECT_TITLE = "Expanded Bubble Detection"


def bootstrap_django():
    os.chdir(LABEL_STUDIO_ROOT)
    sys.path.insert(0, str(LABEL_STUDIO_ROOT))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings.label_studio")
    os.environ.setdefault("LOCAL_FILES_SERVING_ENABLED", "true")
    os.environ.setdefault("LOCAL_FILES_DOCUMENT_ROOT", r"D:\detect_bubble_dataset")
    import django

    django.setup()


def main():
    bootstrap_django()
    from io_storages.localfiles.models import LocalFilesImportStorage
    from projects.models import Project

    try:
        project = Project.all_objects.get(title=PROJECT_TITLE)
    except Project.DoesNotExist:
        project = Project.all_objects.get(id=PROJECT_ID)
    storage = (
        LocalFilesImportStorage.objects.filter(project=project, path=str(STORAGE_PATH))
        .order_by("id")
        .first()
    )
    if storage is None:
        inherited = LocalFilesImportStorage.objects.filter(path=str(STORAGE_PATH)).order_by("id").first()
        if inherited is not None:
            storage = LocalFilesImportStorage(
                project=project,
                path=inherited.path,
                title=TITLE,
                description=inherited.description,
                use_blob_urls=True,
                recursive_scan=inherited.recursive_scan,
            )
            storage.validate_connection()
            storage.save()
            print(
                f"[storage] cloned from project={inherited.project_id} to project={project.id} "
                f"id={storage.id} path={storage.path}"
            )
            return

    if storage is None:
        storage = LocalFilesImportStorage(
            project=project,
            path=str(STORAGE_PATH),
            title=TITLE,
            description="Serves expanded detection dataset images for imported tasks.",
            use_blob_urls=True,
            recursive_scan=False,
        )
        storage.validate_connection()
        storage.save()
        print(f"[storage] created id={storage.id} path={storage.path}")
    else:
        changed = False
        if storage.title != TITLE:
            storage.title = TITLE
            changed = True
        if not storage.use_blob_urls:
            storage.use_blob_urls = True
            changed = True
        if changed:
            storage.validate_connection()
            storage.save()
        print(f"[storage] exists id={storage.id} path={storage.path}")


if __name__ == "__main__":
    main()
