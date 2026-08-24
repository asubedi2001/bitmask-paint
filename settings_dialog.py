"""
Settings dialog for LLSM processing and geometry parameters.

Provides a tkinter Toplevel dialog with labeled entry fields for all
configurable parameters, validation, and default values.
"""

import tkinter as tk
from tkinter import messagebox


# Default processing and geometry parameters
DEFAULT_PARAMS = {
    'dz_data': 0.5,
    'dx_data': 0.104,
    'dz_psf': 0.1,
    'dx_psf': 0.104,
    'deskew_angle': 31.5,
    'n_iters': 10,
    'objective_angle': 60.0,
    'llsm_laser_angle': 150.0,
    'slm_angle': 270.0,
}


class SettingsDialog(tk.Toplevel):
    """
    Dialog for configuring LLSM processing parameters and geometry angles.

    Usage:
        dialog = SettingsDialog(parent, current_params)
        parent.wait_window(dialog)
        if dialog.result is not None:
            params = dialog.result
    """

    # Define field layout: (dict_key, label_text, is_integer)
    FIELDS = [
        ('dz_data',          'Z step of raw data (µm):',        False),
        ('dx_data',          'XY pixel size of raw data (µm):', False),
        ('dz_psf',           'Z step of PSF (µm):',             False),
        ('dx_psf',           'XY pixel size of PSF (µm):',      False),
        ('deskew_angle',     'Deskew angle (degrees):',          False),
        ('n_iters',          'RL iterations:',                   True),
        ('objective_angle',  'Objective angle (degrees):',       False),
        ('llsm_laser_angle', 'LLSM laser angle (degrees):',     False),
        ('slm_angle',        'SLM angle (degrees):',             False),
    ]

    def __init__(self, parent, current_params=None):
        super().__init__(parent)
        self.title("Processing Settings")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.result = None
        params = dict(DEFAULT_PARAMS)
        if current_params:
            params.update(current_params)

        self.entries = {}

        # Header
        header = tk.Label(self, text="LLSM Processing & Geometry Settings",
                          font=("TkDefaultFont", 11, "bold"))
        header.grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 5), sticky="w")

        # Separator: Processing section
        sep1_label = tk.Label(self, text="— Data Processing —",
                              font=("TkDefaultFont", 9, "italic"), fg="gray")
        sep1_label.grid(row=1, column=0, columnspan=2, padx=10, pady=(5, 2), sticky="w")

        row = 2
        for key, label_text, is_int in self.FIELDS:
            # Insert geometry section separator before objective_angle
            if key == 'objective_angle':
                sep2_label = tk.Label(self, text="— Geometry (unit-circle angles) —",
                                      font=("TkDefaultFont", 9, "italic"), fg="gray")
                sep2_label.grid(row=row, column=0, columnspan=2, padx=10, pady=(10, 2), sticky="w")
                row += 1

            label = tk.Label(self, text=label_text, anchor="w")
            label.grid(row=row, column=0, padx=(10, 5), pady=3, sticky="w")

            entry = tk.Entry(self, width=12)
            entry.insert(0, str(params.get(key, '')))
            entry.grid(row=row, column=1, padx=(5, 10), pady=3, sticky="w")

            self.entries[key] = (entry, is_int)
            row += 1

        # Angle convention note
        note = tk.Label(self,
                        text="Angles measured counter-clockwise from horizontal (coverslip plane).\n"
                             "Objective=60°, LLSM=150°, SLM=270° (straight down).",
                        font=("TkDefaultFont", 8), fg="gray", justify="left")
        note.grid(row=row, column=0, columnspan=2, padx=10, pady=(5, 5), sticky="w")
        row += 1

        # Buttons
        btn_frame = tk.Frame(self)
        btn_frame.grid(row=row, column=0, columnspan=2, pady=(5, 10))

        tk.Button(btn_frame, text="OK", command=self._on_ok, width=10).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Cancel", command=self._on_cancel, width=10).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Reset Defaults", command=self._on_reset, width=12).pack(side=tk.LEFT, padx=5)

        # Center on parent
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_y() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")

    def _on_ok(self):
        """Validate and accept the settings."""
        result = {}
        for key, (entry, is_int) in self.entries.items():
            raw = entry.get().strip()
            if not raw:
                messagebox.showerror("Validation Error",
                                     f"'{key}' cannot be empty.", parent=self)
                entry.focus_set()
                return

            try:
                if is_int:
                    val = int(raw)
                    if val < 1:
                        raise ValueError("Must be at least 1")
                else:
                    val = float(raw)
                    if val <= 0 and key not in ('objective_angle', 'llsm_laser_angle', 'slm_angle', 'deskew_angle'):
                        raise ValueError("Must be positive")
            except ValueError as e:
                messagebox.showerror("Validation Error",
                                     f"Invalid value for '{key}': {e}", parent=self)
                entry.focus_set()
                return

            result[key] = val

        self.result = result
        self.destroy()

    def _on_cancel(self):
        """Close without saving."""
        self.destroy()

    def _on_reset(self):
        """Reset all fields to default values."""
        for key, (entry, is_int) in self.entries.items():
            entry.delete(0, tk.END)
            entry.insert(0, str(DEFAULT_PARAMS.get(key, '')))
