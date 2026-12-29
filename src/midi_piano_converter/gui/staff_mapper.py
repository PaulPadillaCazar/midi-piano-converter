"""Interactive table widget for reviewing and overriding staff-to-hand mapping."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..models import StaffInfo, StaffMapping

_HAND_RH = "Right Hand"
_HAND_LH = "Left Hand"
_HAND_IGNORE = "Ignore"


class StaffMapperWidget(QWidget):
    """Displays detected staves/parts and lets the user override RH/LH assignment."""

    mapping_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._staves: list[StaffInfo] = []
        self._default_mapping: StaffMapping | None = None
        self._combos: list[QComboBox] = []
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header_row = QHBoxLayout()
        self._hint_label = QLabel("No MusicXML staves inspected yet.")
        self._hint_label.setStyleSheet("color: gray;")
        header_row.addWidget(self._hint_label, 1)

        self.swap_btn = QPushButton("Swap RH / LH")
        self.swap_btn.setEnabled(False)
        self.swap_btn.clicked.connect(self.swap_hands)
        header_row.addWidget(self.swap_btn)

        self.reset_btn = QPushButton("Reset to Auto")
        self.reset_btn.setEnabled(False)
        self.reset_btn.clicked.connect(self.reset_to_default)
        header_row.addWidget(self.reset_btn)
        layout.addLayout(header_row)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Staff #", "Part / Staff", "Clef", "Measures", "Notes", "MIDI Range", "Hand Assignment"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setMaximumHeight(165)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)

    def clear(self, message: str = "Staves will appear after inspection or OMR conversion.") -> None:
        self._updating = True
        self._staves = []
        self._default_mapping = None
        self._combos = []
        self.table.setRowCount(0)
        self._hint_label.setText(message)
        self.swap_btn.setEnabled(False)
        self.reset_btn.setEnabled(False)
        self._updating = False

    def set_staves(self, staves: list[StaffInfo], mapping: StaffMapping, default_mapping: StaffMapping | None = None) -> None:
        self._updating = True
        self._staves = list(staves)
        self._default_mapping = default_mapping if default_mapping is not None else StaffMapping(
            rh_staves=list(mapping.rh_staves),
            lh_staves=list(mapping.lh_staves),
        )
        self._combos = []
        self.table.setRowCount(len(staves))

        for row, info in enumerate(staves):
            rng = f"{info.pitch_min}..{info.pitch_max}" if info.pitch_min is not None else "empty"
            values = [
                str(info.staff_index),
                info.part_name,
                info.clef,
                str(info.measure_count),
                str(info.note_count),
                rng,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                self.table.setItem(row, col, item)

            combo = QComboBox()
            combo.addItems([_HAND_RH, _HAND_LH, _HAND_IGNORE])
            if info.staff_index in mapping.rh_staves:
                combo.setCurrentText(_HAND_RH)
            elif info.staff_index in mapping.lh_staves:
                combo.setCurrentText(_HAND_LH)
            else:
                combo.setCurrentText(_HAND_IGNORE)
            combo.currentTextChanged.connect(self._on_combo_changed)
            self._combos.append(combo)
            self.table.setCellWidget(row, 6, combo)

        has_rows = bool(staves)
        self.swap_btn.setEnabled(len(staves) >= 2)
        self.reset_btn.setEnabled(has_rows)
        self._hint_label.setText(
            f"Detected {len(staves)} staff(ves). Adjust assignment if needed and convert/re-export."
            if has_rows
            else "No staves detected."
        )
        self._updating = False

    def _on_combo_changed(self, _text: str) -> None:
        if not self._updating:
            self.mapping_changed.emit()

    def swap_hands(self) -> None:
        if not self._combos:
            return
        self._updating = True
        for combo in self._combos:
            cur = combo.currentText()
            if cur == _HAND_RH:
                combo.setCurrentText(_HAND_LH)
            elif cur == _HAND_LH:
                combo.setCurrentText(_HAND_RH)
        self._updating = False
        self.mapping_changed.emit()

    def reset_to_default(self) -> None:
        if not self._staves or self._default_mapping is None:
            return
        self.set_staves(self._staves, self._default_mapping, self._default_mapping)
        self.mapping_changed.emit()

    def get_mapping(self) -> StaffMapping | None:
        if not self._staves or not self._combos:
            return None
        rh: list[int] = []
        lh: list[int] = []
        for info, combo in zip(self._staves, self._combos):
            choice = combo.currentText()
            if choice == _HAND_RH:
                rh.append(info.staff_index)
            elif choice == _HAND_LH:
                lh.append(info.staff_index)
        return StaffMapping(rh_staves=rh, lh_staves=lh)

    def is_overridden(self) -> bool:
        cur = self.get_mapping()
        if cur is None or self._default_mapping is None:
            return False
        return (
            cur.rh_staves != self._default_mapping.rh_staves
            or cur.lh_staves != self._default_mapping.lh_staves
        )
