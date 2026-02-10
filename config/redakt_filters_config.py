# -*- coding: utf-8 -*-
"""
Конфигурация пользовательских фильтров редакта.
Профили с списками строк точного совпадения (to lower); при загрузке редакта
совпадающие строки помечаются красным (passed), не удаляются.
"""

import json
import os
from typing import List, Optional


def _default_path() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "redakt_filters.json"
    )


def load(path: Optional[str] = None) -> dict:
    """
    Загрузить конфиг фильтров.
    Returns: {"active_profile": str, "profiles": [{"name": str, "filters": [str]}]}
    """
    path = path or _default_path()
    default = {
        "active_profile": "",
        "profiles": [
            {"name": "По умолчанию", "filters": ["...", "—", "[звук]", "[sound]"]}
        ]
    }
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        profiles = data.get("profiles") or default["profiles"]
        active = data.get("active_profile") or (profiles[0]["name"] if profiles else "")
        return {"active_profile": active, "profiles": profiles}
    except Exception:
        return default


def save(data: dict, path: Optional[str] = None) -> None:
    """Сохранить конфиг фильтров."""
    path = path or _default_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_active_filters(path: Optional[str] = None) -> List[str]:
    """Список строк фильтра для активного профиля (для точного совпадения to lower)."""
    data = load(path)
    active_name = data.get("active_profile") or ""
    for p in data.get("profiles") or []:
        if p.get("name") == active_name:
            return [s for s in (p.get("filters") or []) if isinstance(s, str) and s.strip()]
    return []
