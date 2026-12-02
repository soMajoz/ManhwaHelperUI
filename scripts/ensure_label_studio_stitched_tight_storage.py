import os
import sys
from pathlib import Path


SITE_PACKAGES = Path(r"D:\detect_bubble_dataset\.label_studio_venv\Lib\site-packages")
LABEL_STUDIO_ROOT = SITE_PACKAGES / "label_studio"
PROJECT_ID = 13
STORAGE_PATH = Path(r"D:\detect_bubble_dataset\stitched_problem_tight_v1")
TITLE = "stitched-problem-tight-v1"


def bootstrap_django():
    os.chdir(LABEL_STUDIO_ROOT)
    sys.path.insert(0, str(SITE_PACKAGES))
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

    project = Project.objects.get(id=PROJECT_ID)
    storage = (
        LocalFilesImportStorage.objects.filter(project=project, path=str(STORAGE_PATH))
        .order_by("id")
        .first()
    )
    if storage is None:
        storage = LocalFilesImportStorage(
            project=project,
            path=str(STORAGE_PATH),
            title=TITLE,
            description="Serves stitched_problem_tight_v1 images for imported tasks.",
            use_blob_urls=False,
            recursive_scan=True,
        )
        storage.validate_connection()
        storage.save()
        print(f"[storage] created id={storage.id} path={storage.path}")
    else:
        changed = False
        if storage.title != TITLE:
            storage.title = TITLE
            changed = True
        if storage.use_blob_urls:
            storage.use_blob_urls = False
            changed = True
        if changed:
            storage.validate_connection()
            storage.save()
        print(f"[storage] exists id={storage.id} path={storage.path}")


if __name__ == "__main__":
    main()
