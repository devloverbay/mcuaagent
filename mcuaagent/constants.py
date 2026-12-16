"""Role sets / constants shared by the AX reader and the candidate builder."""
from __future__ import annotations

# Roles that are directly clickable / editable and should always be candidates (if enabled & visible).
CLICK_ROLES: set[str] = {
    "AXButton",
    "AXLink",
    "AXMenuItem",
    "AXMenuBarItem",
    "AXMenuButton",
    "AXPopUpButton",
    "AXComboBox",
    "AXCheckBox",
    "AXRadioButton",
    "AXTabGroup",
    "AXRadioGroup",
    "AXSlider",
    "AXDisclosureTriangle",
    "AXDockItem",
    "AXToolbarButton",
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
}

# Roles for which we pay the extra cross-process call to read AXActions.
# Row / cell / image / static text are included only if they actually expose AXPress.
ACTION_ROLES: set[str] = CLICK_ROLES | {"AXRow", "AXCell", "AXOutline", "AXImage", "AXStaticText", "AXGroup"}

# Roles that can hold editable text (used by rules to read AXValue after typing).
TEXT_INPUT_ROLES: set[str] = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}

# Roles that mostly represent static text (useful evidence for text_visible).
STATIC_TEXT_ROLES: set[str] = {"AXStaticText", "AXTextArea", "AXTextField", "AXHeading", "AXLink", "AXCell"}

CLICK_ACTIONS: set[str] = {"AXPress", "AXShowMenu", "AXOpen", "AXConfirm", "AXPick"}
