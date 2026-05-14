import json
import math
import os
import sys
from pathlib import Path
from datetime import datetime


LABEL_STUDIO_ROOT = Path(r"D:\detect_bubble_dataset\.label_studio_venv\Lib\site-packages\label_studio")
TASKS_JSON = Path(r"D:\detect_bubble_dataset\label_studio\tasks_detection_expanded.json")
CONFIG_XML = Path(r"D:\detect_bubble_dataset\label_studio\project_config_detection_expanded.xml")
PROJECT_TITLE = "Expanded Bubble Detection"
PROJECT_DESCRIPTION = "Expanded detection dataset imported from the rebuilt canonical base and curated expansion set."
USER_ID = 1
BATCH_SIZE = 250


def bootstrap_django():
    os.chdir(LABEL_STUDIO_ROOT)
    sys.path.insert(0, str(LABEL_STUDIO_ROOT))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings.label_studio")
    import django

    django.setup()


def chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def main():
    bootstrap_django()

    from data_import.serializers import ImportApiSerializer
    from django.db import transaction
    from projects.models import Project
    from tasks.models import Prediction, Task
    from users.models import User

    if not TASKS_JSON.exists():
        raise FileNotFoundError(f"Tasks file not found: {TASKS_JSON}")
    if not CONFIG_XML.exists():
        raise FileNotFoundError(f"Config XML not found: {CONFIG_XML}")

    user = User.objects.get(id=USER_ID)
    label_config = CONFIG_XML.read_text(encoding="utf-8")

    existing = list(Project.all_objects.filter(title=PROJECT_TITLE, organization_id=user.active_organization_id))
    if existing:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for index, old in enumerate(existing, start=1):
            old.title = f"{PROJECT_TITLE} [archived {stamp} #{index}]"
            old.save(update_fields=["title"])
        print(f"[import] archived {len(existing)} existing project(s) titled {PROJECT_TITLE!r}")

    project = Project.objects.create(
        title=PROJECT_TITLE,
        description=PROJECT_DESCRIPTION,
        organization_id=user.active_organization_id,
        created_by_id=user.id,
        label_config=label_config,
    )
    print(f"[import] created project id={project.id} title={project.title!r}")

    tasks = json.loads(TASKS_JSON.read_text(encoding="utf-8"))
    total = len(tasks)
    total_batches = math.ceil(total / BATCH_SIZE)
    print(f"[import] importing {total} tasks in {total_batches} batch(es) of {BATCH_SIZE}")

    imported = 0
    for batch_index, batch in enumerate(chunked(tasks, BATCH_SIZE), start=1):
        with transaction.atomic():
            serializer = ImportApiSerializer(data=batch, many=True, context={"project": project})
            serializer.is_valid(raise_exception=True)
            task_qs = serializer.save(project_id=project.id)

            task_count = len(task_qs)
            annotation_count = len(serializer.db_annotations)
            prediction_count = len(serializer.db_predictions)

            recalculate_stats_counts = {
                "task_count": task_count,
                "annotation_count": annotation_count,
                "prediction_count": prediction_count,
            }

            project.update_tasks_counters_and_task_states(
                tasks_queryset=task_qs,
                maximum_annotations_changed=False,
                overlap_cohort_percentage_changed=False,
                tasks_number_changed=True,
                recalculate_stats_counts=recalculate_stats_counts,
            )
            project.summary.update_data_columns(batch)

        imported += len(batch)
        print(f"[import] batch {batch_index}/{total_batches}: {imported}/{total}")

    project.refresh_from_db()
    print(
        json.dumps(
            {
                "project_id": project.id,
                "title": project.title,
                "num_tasks": Task.objects.filter(project=project).count(),
                "num_predictions": Prediction.objects.filter(task__project=project).count(),
                "organization_id": project.organization_id,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
