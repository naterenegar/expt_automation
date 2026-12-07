"""Real stage/LED drivers talking to serial emulators on a pseudo-terminal.

Regression tests for the "unusably slow on real hardware" bug: each LED command used
to block for the full 1 s serial timeout.
"""
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("serial")
if not hasattr(os, "openpty"):
    pytest.skip("needs a POSIX pty", allow_module_level=True)

from fake_serial_devices import FakePE800, FakePrior  # noqa: E402

from dendritic_stim.hardware.coolled import CoolLED  # noqa: E402
from dendritic_stim.hardware.prior import PriorStage  # noqa: E402


def timed(fn, n=1):
    t0 = time.perf_counter()
    for _ in range(n):
        out = fn()
    return (time.perf_counter() - t0) / n, out


@pytest.fixture
def led():
    fake = FakePE800()
    dev = CoolLED(fake.port)
    yield dev, fake
    dev.port.close()
    fake.close()


@pytest.fixture
def stage():
    fake = FakePrior()
    dev = PriorStage(fake.port)
    yield dev, fake
    dev.port.close()
    fake.close()


def test_led_commands_are_fast(led):
    dev, fake = led
    assert dev.wavelengths["D"] == "470"
    dt, _ = timed(lambda: dev.set_on("D", True), 10)
    assert dt < 0.05, f"set_on took {dt * 1000:.0f} ms"
    dt, states = timed(dev.status, 3)
    assert dt < 0.15               # ~70 chars at 9600 baud is ~73 ms of wire time
    assert states[3].on
    dev.set_intensity("D", 37.5)
    st = {x.channel: x for x in dev.status()}
    assert st["D"].intensity == 37.5      # not 3.7 (reply has a decimal point)
    dt, _ = timed(dev.all_off)
    assert dt < 0.3, f"all_off took {dt * 1000:.0f} ms"
    assert not any(s.on for s in dev.status())


def test_led_trial_cycle(led):
    dev, fake = led
    dev.set_intensity("D", 12.5)
    dev.select("D")
    dt, _ = timed(lambda: (dev.set_on("D", True), dev.set_on("D", False)), 20)
    assert dt < 0.06               # LED on+off per trial
    assert fake.state["D"]["i"] == 125
    assert fake.received[-3:] == ["CDF", "CDN", "CDF"]


def test_stage_commands_are_fast_and_correct(stage):
    dev, fake = stage
    dt, _ = timed(lambda: dev.move_xy(100, -50))
    assert dt < 0.05
    dt, pos = timed(dev.position, 10)
    assert dt < 0.05 and pos == (100.0, -50.0, 0.0)
    dev.move_z(7)
    dev.wait_idle()
    assert dev.position()[2] == 7


def test_device_manager_threads_and_partial_simulation(stage):
    """Stage real (emulated serial), LED simulated, DMD left disconnected."""
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication

    from dendritic_stim.config import Settings
    from dendritic_stim.devices import DeviceManager

    _dev, fake = stage
    _dev.port.close()                      # free the pty for the manager's driver
    app = QApplication.instance() or QApplication([])  # noqa: F841
    s = Settings()
    s.sim = {"stage": False, "led": True, "dmd": True, "cam": True}
    s.stage_port = fake.port
    s.save = lambda *a, **k: None          # don't touch the user's settings file
    mgr = DeviceManager(s)
    positions = []
    mgr.worker("stage").set_poll(lambda d: d.position(), positions.append, 0.05)
    loop = QEventLoop()

    def check():
        if mgr.is_connected("stage") and mgr.is_connected("led") and len(positions) >= 3:
            loop.quit()
    mgr.state_changed.connect(lambda _n: check())
    timer = QTimer(interval=20, timeout=check)
    timer.start()
    QTimer.singleShot(3000, loop.quit)
    t0 = time.perf_counter()
    mgr.connect_device("stage")
    mgr.connect_device("led")
    gui_block = time.perf_counter() - t0
    loop.exec_()
    timer.stop()
    assert gui_block < 0.02, "connect must not block the GUI thread"
    assert mgr.is_connected("stage") and not mgr.worker("stage").simulated
    assert mgr.is_connected("led") and mgr.worker("led").simulated
    assert not mgr.is_connected("dmd")
    assert positions and positions[-1] == (0.0, 0.0, 0.0)
    mgr.close_all()


def test_failed_connect_releases_port():
    import tty
    from dendritic_stim.hardware.serial_port import DeviceError
    m, sl = os.openpty()
    tty.setraw(sl)
    silent = os.ttyname(sl)        # port exists but nothing answers
    for cls in (CoolLED, PriorStage):
        t0 = time.perf_counter()
        with pytest.raises(DeviceError):
            cls(silent)
        assert time.perf_counter() - t0 < 1.5
    import serial                  # port must be free again
    serial.Serial(silent, exclusive=True).close()
    os.close(m)
    os.close(sl)


def test_focus_steps_are_whole_steps():
    fake = FakePrior()
    st = PriorStage(fake.port)
    try:
        assert st.set_focus_step(0.25 / 0.02) == 12.0       # 0.25 µm at 50 steps / µm
        assert st.set_focus_step(0.004) == 1.0               # never zero
        st.focus_up(); st.focus_up(); st.focus_down()
        assert st.position()[2] == 1.0
        st.move_z(-8421.6)
        assert st.position()[2] == -8422.0
        assert "C,12" in fake.received and "V,-8422" in fake.received
        assert any("MICRONS/REV" in l for l in st.focus_info())
    finally:
        st.close(); fake.close()


def test_zero_sets_controller_position():
    fake = FakePrior()
    st = PriorStage(fake.port)
    try:
        fake.pos = [1500, -20, -8377]
        st.set_position_z(0)
        assert st.position() == (1500.0, -20.0, 0.0)
        st.set_position_xy(0, 0)
        assert st.position() == (0.0, 0.0, 0.0)
        assert "PZ,0" in fake.received and "PS,0,0" in fake.received
    finally:
        st.close(); fake.close()


def test_step_ok_tolerance():
    from dendritic_stim.gui.stage_panel import step_ok
    u = 168.44 / 8377                       # fine focus drive, ~0.02 µm / step
    assert step_ok(0.25 / u, 12, u)         # rounded to whole steps: fine
    assert not step_ok(0.25, 1, 1.0)        # coarse drive turned 0.25 µm into 1 µm
    assert not step_ok(0.25, 0, 1.0)        # rounded to nothing
    assert step_ok(2.0, 2.0, 1.0)


@pytest.mark.parametrize("csx_set", [True, False])
def test_led_deselect_lit_line(csx_set):
    """A lit line must end up off and deselected, even on a unit that ignores CxX while
    the line is on and/or lacks the CSX set command (driver falls back to CxF, CxX)."""
    fake = FakePE800(keep_lit_selected=True, csx_set=csx_set)
    dev = CoolLED(fake.port)
    try:
        dev.set_intensity("D", 40.0)
        st = dev.set_channel("D", True, True)
        assert (st.selected, st.on) == (True, True)
        assert st.intensity == pytest.approx(40.0)
        st = dev.set_channel("D", False, False)
        assert (st.selected, st.on) == (False, False)
        assert fake.state["D"]["i"] == 400          # intensity kept
    finally:
        dev.port.close()
        fake.close()


def test_bnc_user_labels():
    from dendritic_stim.hardware.daq import line_label, line_of, terminal_name
    w = {"USER1": "Dev1/port0/line0", "USER2": "Dev1/port0/line1"}
    assert terminal_name("Dev1/port0/line5") == "P0.5"
    assert line_label("Dev1/port0/line0", w) == "Dev1/port0/line0  (P0.0 → USER1 BNC)"
    assert line_label("Dev1/port0/line2", w) == "Dev1/port0/line2  (P0.2)"
    for line in ("Dev1/port0/line0", "Dev1/port0/line2", "Dev1/PFI3"):
        assert line_of(line_label(line, w)) == line
