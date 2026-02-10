# Dialog components (refactored with DRY)
from .base_dialog import BaseDialog, BaseStyleMixin

# Import dialog classes from the legacy file (UI/dialogs_legacy.py)
# TODO: Split these into separate files as part of the refactoring
from UI.dialogs_legacy import (
    ClassSelectionDialog,
    NestedValidationDialog,
    TextCorrectionDialog,
    ResultDialog
)
from .style_calibration_dialog import StyleCalibrationDialog
from .settings_dialog import SettingsDialog, AppSettings
from .redakt_filters_dialog import RedaktFiltersDialog
from .preset_editor_dialog import PresetEditorDialog
from .notification_dialog import (
    NotificationDialog,
    show_notification,
    LEVEL_INFO,
    LEVEL_WARNING,
    LEVEL_ERROR,
    LEVEL_CRITICAL,
)

__all__ = [
    'BaseDialog',
    'BaseStyleMixin',
    'ClassSelectionDialog',
    'NestedValidationDialog',
    'TextCorrectionDialog',
    'ResultDialog',
    'StyleCalibrationDialog',
    'SettingsDialog',
    'AppSettings',
    'RedaktFiltersDialog',
    'PresetEditorDialog',
    'NotificationDialog',
    'show_notification',
    'LEVEL_INFO',
    'LEVEL_WARNING',
    'LEVEL_ERROR',
    'LEVEL_CRITICAL',
]
