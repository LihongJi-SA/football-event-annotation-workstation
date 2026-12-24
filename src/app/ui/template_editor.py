from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.annotation.schema import EventSchema, SchemaField
from app.annotation.templates import (
    EventTemplate,
    TemplateField,
    TemplateManager,
)
from app.annotation.validation import format_field_value, parse_field_text

_FIELD_NAME_ROLE = Qt.ItemDataRole.UserRole
_EVENT_TYPE_ROLE = Qt.ItemDataRole.UserRole


def _centered(widget: QWidget) -> QWidget:
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(widget)
    return container


class TemplateEditorDialog(QDialog):
    saveRequested = Signal(str, str, object)
    reloadRequested = Signal()
    templateSaved = Signal(object)

    def __init__(
        self,
        schema: EventSchema,
        templates: TemplateManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._schema = schema
        self._templates = templates
        self._current_type: str | None = None
        self._drafts: dict[str, tuple[str, tuple[TemplateField, ...]]] = {}
        self._saving = False
        self._row_widgets: dict[str, dict[str, QWidget]] = {}
        self._row_field_names: list[str] = []
        self._selecting = False

        self.setWindowTitle("Event templates")
        self.resize(1040, 620)

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Visible/required presentation, order, source, default, and auto-fill "
            "controls are enabled only where config/event_schema.json permits them. "
            "Saving changed fields creates a new template version; existing events "
            "keep their recorded template snapshot.",
            self,
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #475569;")
        layout.addWidget(intro)

        body = QHBoxLayout()
        self.template_list = QListWidget(self)
        self.template_list.setMaximumWidth(230)
        self.template_list.currentItemChanged.connect(self._on_list_current_changed)
        body.addWidget(self.template_list)

        right = QVBoxLayout()
        header_row = QHBoxLayout()
        header_row.addWidget(QLabel("Label:", self))
        self.label_edit = QLineEdit(self)
        self.label_edit.setMaximumWidth(240)
        header_row.addWidget(self.label_edit)
        self.type_label = QLabel("", self)
        self.type_label.setStyleSheet("color: #475569;")
        header_row.addWidget(self.type_label)
        header_row.addStretch(1)
        self.version_label = QLabel("", self)
        self.version_label.setStyleSheet("color: #475569;")
        header_row.addWidget(self.version_label)
        right.addLayout(header_row)

        self.fields_table = QTableWidget(self)
        self.fields_table.setColumnCount(8)
        self.fields_table.setHorizontalHeaderLabels(
            ["Field", "Type", "Required", "Visible", "Order", "Source", "Default", "Auto-fill"]
        )
        self.fields_table.verticalHeader().setVisible(False)
        self.fields_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fields_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.fields_table.horizontalHeader().setStretchLastSection(True)
        self.fields_table.setColumnWidth(0, 185)
        self.fields_table.setColumnWidth(1, 88)
        self.fields_table.setColumnWidth(2, 74)
        self.fields_table.setColumnWidth(3, 64)
        self.fields_table.setColumnWidth(4, 64)
        self.fields_table.setColumnWidth(5, 96)
        self.fields_table.setColumnWidth(6, 120)
        right.addWidget(self.fields_table, 1)

        self.error_label = QLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b91c1c;")
        self.error_label.setVisible(False)
        right.addWidget(self.error_label)

        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #0f766e;")
        right.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.reload_button = QPushButton("Reload from disk", self)
        self.reload_button.clicked.connect(self.request_reload)
        buttons.addWidget(self.reload_button)
        buttons.addStretch(1)
        self.save_button = QPushButton("Save template", self)
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self.save)
        buttons.addWidget(self.save_button)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        right.addLayout(buttons)

        body.addLayout(right, 1)
        layout.addLayout(body, 1)

        self.refresh_from_manager(clear_drafts=True)

    def _template_label(self, template: EventTemplate) -> str:
        return f"{template.label} ({template.event_type}) · v{template.version}"

    def _refresh_list(self, select_type: str | None, *, clear_drafts: bool) -> None:
        if clear_drafts:
            self._drafts.clear()
        templates = self._templates.all_templates()
        target = select_type or self._current_type
        if target not in {item.event_type for item in templates} and templates:
            target = templates[0].event_type
        self._selecting = True
        try:
            self.template_list.clear()
            selected_row = 0
            for row, template in enumerate(templates):
                item = QListWidgetItem(self._template_label(template))
                item.setData(_EVENT_TYPE_ROLE, template.event_type)
                self.template_list.addItem(item)
                if template.event_type == target:
                    selected_row = row
            if templates:
                self.template_list.setCurrentRow(selected_row)
        finally:
            self._selecting = False
        if templates:
            self._current_type = target
            self._load_current_state()
        else:
            self._current_type = None
            self.fields_table.setRowCount(0)
            self._row_widgets.clear()
            self._row_field_names.clear()
            self.label_edit.setText("")
            self.type_label.setText("")
            self.version_label.setText("")
            self._set_error("No templates are defined.")

    def refresh_from_manager(
        self, select_type: str | None = None, *, clear_drafts: bool = False
    ) -> None:
        self._set_error("")
        self._refresh_list(select_type, clear_drafts=clear_drafts)

    def select_template(self, event_type: str) -> bool:
        for row in range(self.template_list.count()):
            item = self.template_list.item(row)
            if item.data(_EVENT_TYPE_ROLE) == event_type:
                if row == self.template_list.currentRow():
                    return True
                self.template_list.setCurrentRow(row)
                return True
        return False

    def current_template_type(self) -> str | None:
        return self._current_type

    def _on_list_current_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if self._selecting or current is None:
            return
        new_type = current.data(_EVENT_TYPE_ROLE)
        if not isinstance(new_type, str) or new_type == self._current_type:
            return
        if self._current_type is not None and not self._store_current_draft():
            self._select_item_without_signal(self._current_type)
            return
        self._current_type = new_type
        self._clear_messages()
        self._load_current_state()

    def _select_item_without_signal(self, event_type: str) -> None:
        self._selecting = True
        try:
            for row in range(self.template_list.count()):
                if self.template_list.item(row).data(_EVENT_TYPE_ROLE) == event_type:
                    self.template_list.setCurrentRow(row)
                    break
        finally:
            self._selecting = False

    def _store_current_draft(self) -> bool:
        if self._current_type is None or self.fields_table.rowCount() == 0:
            return True
        try:
            fields = self.collect_fields()
        except ValueError as exc:
            self._set_error(str(exc))
            return False
        label = self.label_edit.text().strip()
        if not label:
            self._set_error("Template label must not be blank.")
            return False
        active = self._templates.maybe_get(self._current_type)
        if active is not None and label == active.label and fields == active.all_fields():
            self._drafts.pop(self._current_type, None)
        else:
            self._drafts[self._current_type] = (label, fields)
        return True

    def _load_current_state(self) -> None:
        event_type = self._current_type
        if event_type is None:
            return
        active = self._templates.maybe_get(event_type)
        if active is None:
            self._set_error(f"No active template is defined for {event_type!r}.")
            return
        if event_type in self._drafts:
            label, fields = self._drafts[event_type]
            self.version_label.setText(
                f"Version {active.version} · unsaved edits "
                f"(save to create version {active.version + 1})"
            )
        else:
            label = active.label
            fields = active.all_fields()
            self.version_label.setText(
                f"Version {active.version} · changed saves create version {active.version + 1}"
            )
        self.type_label.setText(f"Event type: {event_type}")
        self.label_edit.setText(label)
        self._populate_fields_table(fields)

    def _field_type_text(self, field: SchemaField) -> str:
        if field.field_type == "enum" and field.choices:
            return f"enum ({', '.join(str(choice) for choice in field.choices)})"
        return field.field_type

    def _populate_fields_table(self, fields: tuple[TemplateField, ...]) -> None:
        self.fields_table.setRowCount(0)
        self._row_widgets.clear()
        self._row_field_names.clear()
        ordered = sorted(fields, key=lambda item: item.order)
        self.fields_table.setRowCount(len(ordered))
        for row, template_field in enumerate(ordered):
            schema_field = self._schema.field(template_field.name)
            config = schema_field.template_config
            self._row_field_names.append(template_field.name)

            name_item = QTableWidgetItem(f"{schema_field.label} ({schema_field.name})")
            name_item.setData(_FIELD_NAME_ROLE, schema_field.name)
            name_item.setToolTip(
                f"Schema field {schema_field.name!r}, type {schema_field.field_type}, "
                f"default source {schema_field.source}"
            )
            self.fields_table.setItem(row, 0, name_item)

            type_item = QTableWidgetItem(self._field_type_text(schema_field))
            type_item.setToolTip("Fixed by schema/config/event_schema.json")
            self.fields_table.setItem(row, 1, type_item)

            required_check = QCheckBox(self.fields_table)
            required_check.setChecked(template_field.required or schema_field.required)
            if schema_field.required:
                required_check.setEnabled(False)
                required_check.setToolTip("Required by the authoritative schema")
            elif not config.required:
                required_check.setEnabled(False)
                required_check.setToolTip("Requiredness is fixed by the schema for this field")
            else:
                required_check.setToolTip("Template may require this optional field")
            self.fields_table.setCellWidget(row, 2, _centered(required_check))

            visible_check = QCheckBox(self.fields_table)
            visible_check.setChecked(template_field.visible)
            visible_check.setEnabled(config.visible)
            visible_check.setToolTip(
                "Show this field on the event editor form"
                if config.visible
                else "Visibility is fixed by the schema for this field"
            )
            self.fields_table.setCellWidget(row, 3, _centered(visible_check))

            order_spin = QSpinBox(self.fields_table)
            order_spin.setRange(0, 999)
            order_spin.setValue(template_field.order)
            order_spin.setEnabled(config.order)
            order_spin.setToolTip(
                "Display order within the event form; orders must be unique"
                if config.order
                else "Order is fixed by the schema for this field"
            )
            self.fields_table.setCellWidget(row, 4, order_spin)

            source_combo = QComboBox(self.fields_table)
            source_combo.addItems(list(schema_field.allowed_sources))
            index = source_combo.findText(template_field.source)
            if index >= 0:
                source_combo.setCurrentIndex(index)
            source_combo.setEnabled(config.source and len(schema_field.allowed_sources) > 1)
            source_combo.setToolTip(
                "Choose from the schema-permitted sources for this field"
                if config.source and len(schema_field.allowed_sources) > 1
                else "Source is fixed by the schema for this field"
            )
            self.fields_table.setCellWidget(row, 5, source_combo)

            default_edit = QLineEdit(self.fields_table)
            default_edit.setText(
                format_field_value(schema_field, template_field.default)
                if template_field.default is not None
                else ""
            )
            default_edit.setPlaceholderText("blank = no default")
            default_edit.setEnabled(config.default)
            default_edit.setToolTip(
                "Default value for new events (blank means none)"
                if config.default
                else "Defaults are not permitted for this field by the schema"
            )
            self.fields_table.setCellWidget(row, 6, default_edit)

            auto_check = QCheckBox(self.fields_table)
            auto_check.setChecked(template_field.auto_fill_on_select)
            auto_check.setEnabled(config.auto_fill_on_select and schema_field.is_coordinate_pair)
            auto_check.setToolTip(
                "Auto-fill this coordinate pair when a detection box is clicked"
                if config.auto_fill_on_select and schema_field.is_coordinate_pair
                else "Auto-fill is not permitted for this field by the schema"
            )
            self.fields_table.setCellWidget(row, 7, _centered(auto_check))

            self._row_widgets[schema_field.name] = {
                "required": required_check,
                "visible": visible_check,
                "order": order_spin,
                "source": source_combo,
                "default": default_edit,
                "auto_fill": auto_check,
            }

    def row_for_field(self, name: str) -> int:
        if name not in self._row_field_names:
            return -1
        return self._row_field_names.index(name)

    def _widget_for(self, name: str, key: str) -> Any:
        if name not in self._row_widgets:
            raise KeyError(f"Field {name!r} is not shown in the template editor")
        return self._row_widgets[name][key]

    def required_checkbox(self, name: str) -> QCheckBox:
        return self._widget_for(name, "required")

    def visible_checkbox(self, name: str) -> QCheckBox:
        return self._widget_for(name, "visible")

    def order_spin(self, name: str) -> QSpinBox:
        return self._widget_for(name, "order")

    def source_combo(self, name: str) -> QComboBox:
        return self._widget_for(name, "source")

    def default_edit(self, name: str) -> QLineEdit:
        return self._widget_for(name, "default")

    def auto_fill_checkbox(self, name: str) -> QCheckBox:
        return self._widget_for(name, "auto_fill")

    def set_required(self, name: str, value: bool) -> None:
        self.required_checkbox(name).setChecked(value)

    def set_visible(self, name: str, value: bool) -> None:
        self.visible_checkbox(name).setChecked(value)

    def set_order(self, name: str, value: int) -> None:
        self.order_spin(name).setValue(value)

    def set_source(self, name: str, value: str) -> None:
        combo = self.source_combo(name)
        index = combo.findText(value)
        if index < 0:
            raise ValueError(f"{value!r} is not an available source for {name!r}")
        combo.setCurrentIndex(index)

    def set_default_text(self, name: str, text: str) -> None:
        self.default_edit(name).setText(text)

    def set_auto_fill(self, name: str, value: bool) -> None:
        self.auto_fill_checkbox(name).setChecked(value)

    def set_label(self, text: str) -> None:
        self.label_edit.setText(text)

    def collect_fields(self) -> tuple[TemplateField, ...]:
        fields: list[TemplateField] = []
        for name in self._row_field_names:
            schema_field = self._schema.field(name)
            widgets = self._row_widgets[name]
            required: bool = widgets["required"].isChecked()
            visible: bool = widgets["visible"].isChecked()
            order: int = widgets["order"].value()
            source: str = widgets["source"].currentText()
            try:
                default = parse_field_text(schema_field, widgets["default"].text())
            except ValueError as exc:
                raise ValueError(f"Default for {schema_field.label} ({name}): {exc}") from exc
            auto_fill: bool = widgets["auto_fill"].isChecked()
            fields.append(
                TemplateField(
                    name=name,
                    required=required,
                    visible=visible,
                    order=order,
                    source=source,
                    default=default,
                    auto_fill_on_select=auto_fill,
                )
            )
        return tuple(sorted(fields, key=lambda item: item.order))

    def _set_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def _clear_messages(self) -> None:
        self._set_error("")
        self.status_label.setText("")

    def error_text(self) -> str:
        return self.error_label.text()

    def status_text(self) -> str:
        return self.status_label.text()

    def version_text(self) -> str:
        return self.version_label.text()

    def is_saving(self) -> bool:
        return self._saving

    def set_saving(self, saving: bool) -> None:
        self._saving = bool(saving)
        self.fields_table.setEnabled(not self._saving)
        self.label_edit.setEnabled(not self._saving)
        self.template_list.setEnabled(not self._saving)
        self.save_button.setEnabled(not self._saving)
        self.reload_button.setEnabled(not self._saving)
        self.close_button.setEnabled(not self._saving)

    def save(self) -> bool:
        if self._saving:
            return False
        self._clear_messages()
        if self._current_type is None:
            self._set_error("No template is selected.")
            return False
        try:
            fields = self.collect_fields()
        except ValueError as exc:
            self._set_error(str(exc))
            return False
        label = self.label_edit.text().strip()
        if not label:
            self._set_error("Template label must not be blank.")
            return False
        active = self._templates.maybe_get(self._current_type)
        if active is not None and label == active.label and fields == active.all_fields():
            self._drafts.pop(self._current_type, None)
            self.status_label.setText(
                f"No changes to {label} ({self._current_type}); version {active.version} kept."
            )
            self.templateSaved.emit(active)
            return True
        self._drafts[self._current_type] = (label, fields)
        self.set_saving(True)
        self.saveRequested.emit(self._current_type, label, fields)
        return True

    def on_save_succeeded(self, template: EventTemplate) -> None:
        self.set_saving(False)
        self._drafts.pop(template.event_type, None)
        self._set_error("")
        self.refresh_from_manager(template.event_type, clear_drafts=False)
        self.status_label.setText(
            f"Saved {template.label} ({template.event_type}) as version {template.version}."
        )
        self.templateSaved.emit(template)

    def on_save_failed(self, message: str) -> None:
        self.set_saving(False)
        self._set_error(message)

    def request_reload(self) -> None:
        if self._saving:
            return
        self._clear_messages()
        self.set_saving(True)
        self.reloadRequested.emit()

    def on_reload_succeeded(self) -> None:
        self.set_saving(False)
        self._drafts.clear()
        self.refresh_from_manager(self._current_type, clear_drafts=True)
        self.status_label.setText("Reloaded event templates from disk.")

    def on_reload_failed(self, message: str) -> None:
        self.set_saving(False)
        self._set_error(message)
