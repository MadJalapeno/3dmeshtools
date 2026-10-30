"""Run slow work in a background thread with a progress dialog, keeping the window alive."""

import os
import subprocess
import threading
import traceback

from qtpy import QtCore, QtWidgets


class Task:
    """Handed to the background function: set .progress (0-1) and .alg (a VTK filter)."""

    def __init__(self):
        self.progress = None  # None = unknown -> busy indicator
        self.alg = None       # a VTK algorithm that Cancel can abort
        self.cancelled = False
        self.result = None
        self.error = None


def run_task(parent, label, fn, cancellable=False, title="Working", freeze=None):
    """
    Run fn(task) in a thread. Returns its result, or None if cancelled.
    Re-raises any exception from fn in the main thread.

    The work must not touch Qt or the 3D view. `freeze` (the 3D view widget) stops
    repainting while the work runs: drawing with VTK on the main thread while VTK also
    works in the background thread can make both wait for each other forever.
    If Cancel is pressed and the work can't stop within a few seconds, it is abandoned.
    """
    import time

    task = Task()

    def target():
        try:
            task.result = fn(task)
        except Exception as e:  # handed back to the main thread
            task.error = e
            task.tb = traceback.format_exc()

    pd = QtWidgets.QProgressDialog(label, "Cancel" if cancellable else "", 0, 0, parent)
    if not cancellable:
        pd.setCancelButton(None)
    pd.setWindowTitle(title)
    pd.setWindowModality(QtCore.Qt.WindowModal)
    pd.setMinimumDuration(300)  # quick jobs finish without the dialog flashing up
    pd.setAutoClose(False)
    pd.setAutoReset(False)
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
    if freeze is not None:
        freeze.setUpdatesEnabled(False)
    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    cancel_time = None
    try:
        while worker.is_alive():
            if cancel_time is not None and time.time() - cancel_time > 3:
                break  # abandon it; the result is thrown away
            worker.join(0.03)
            if task.progress is not None:
                if pd.maximum() != 100:
                    pd.setRange(0, 100)
                pd.setValue(min(99, int(task.progress * 100)))
            else:
                pd.setValue(0)
            QtWidgets.QApplication.processEvents()
            if cancellable and pd.wasCanceled() and not task.cancelled:
                task.cancelled = True
                cancel_time = time.time()
                if task.alg is not None:
                    task.alg.SetAbortExecute(1)
                pd.setLabelText("Cancelling...")
    finally:
        if freeze is not None:
            freeze.setUpdatesEnabled(True)
        QtWidgets.QApplication.restoreOverrideCursor()
        pd.reset()
        pd.close()  # not deleted by hand: Qt frees it with the window (see ButtonRow)
    if task.cancelled:
        return None
    if task.error is not None:
        raise task.error
    return None if task.cancelled else task.result


def run_process(parent, label, cmd, env=None, title="Working"):
    """
    Run an external command with a progress dialog and a Cancel button that always
    works (it stops the process). The command may print "progress 0.42" and
    "stage <text>" lines. Returns (returncode, stderr text), or None if cancelled.
    """
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=flags)
    err = []
    state = {"progress": None, "stage": None}

    def read_stdout():
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("progress "):
                try:
                    state["progress"] = float(line.split()[1])
                except ValueError:
                    pass
            elif line.startswith("stage "):
                state["stage"] = line[6:]

    reader = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    reader.start()
    out_reader = threading.Thread(target=read_stdout, daemon=True)
    out_reader.start()
    pd = QtWidgets.QProgressDialog(label, "Cancel", 0, 0, parent)
    pd.setWindowTitle(title)
    pd.setWindowModality(QtCore.Qt.WindowModal)
    pd.setMinimumDuration(300)
    pd.setAutoClose(False)
    pd.setAutoReset(False)
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
    cancelled = False
    try:
        shown_stage = None
        while proc.poll() is None:
            try:
                proc.wait(0.05)
            except subprocess.TimeoutExpired:
                pass
            if state["stage"] and state["stage"] != shown_stage and not cancelled:
                shown_stage = state["stage"]
                pd.setLabelText(f"{label}\n{shown_stage}")
            if state["progress"] is not None:
                if pd.maximum() != 100:
                    pd.setRange(0, 100)
                pd.setValue(min(99, int(state["progress"] * 100)))
            else:
                pd.setValue(0)
            QtWidgets.QApplication.processEvents()
            if pd.wasCanceled() and not cancelled:
                cancelled = True
                proc.terminate()
                pd.setLabelText("Cancelling...")
                try:
                    proc.wait(3)
                except subprocess.TimeoutExpired:
                    proc.kill()
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()
        pd.reset()
        pd.close()  # not deleted by hand: Qt frees it with the window (see ButtonRow)
    reader.join(2)
    if cancelled:
        return None
    text = err[0].decode("utf-8", "replace") if err and err[0] else ""
    return proc.returncode, text
