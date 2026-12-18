# Experiment Automation (prototype)

A PyQt5 GUI for automating optogenetic ROI stimulation experiments. It has two parts:

* **The core** connects, controls and coordinates the devices: stage, LED, DMD, ephys
  recordings, ROIs, the camera → DMD calibration, Z-stacks and the status column.
* **Experiment modules** add an experiment on top: its own tabs (e.g. a condition list and
  a runner), its own settings and how its recordings are named. Pick one in the
  **Experiment** menu; see [Experiment modules](#experiment-modules).

The core controls:

| Device | Interface | Module |
|---|---|---|
| Prior OptiScan III stage + focus | USB COM port (`P`, `G`, `V`, `$`, `I`, `COMP,0`) | `hardware/prior.py` |
| CoolLED pE-800 | USB COM port (`LAMS`, `CSX?`, `CxIXn`, `CxN/F`, `CxS`, `CSF`) | `hardware/coolled.py` |
| Andor Mosaic 3 DMD | SDK3 `atcore.dll` via ctypes (frame memory, sequences, Live) | `hardware/mosaic.py` |

LEDs are shown and planned **by wavelength** (sorted ascending). The pE-800 channel letters
are internal only: a condition stores e.g. `470` nm, and the runner looks up which channel
carries 470 nm when it runs. Condition CSVs keep working if LED modules are moved to other
slots. The last-seen wavelengths are cached, so you can plan with the LED switched off.

Each device connects on its own and can be **simulated individually**. For example, you can run the
real LED and stage while the DMD is switched off.

## Run

```
pip install -r requirements.txt
python -m expt_automation                      # per-device settings from last time
python -m expt_automation --simulate           # simulate everything
python -m expt_automation --simulate dmd ephys   # simulate only these; the rest is real
python -m expt_automation --hardware           # everything real
python -m expt_automation --no-connect         # start without connecting anything
python -m expt_automation --experiment control_only   # start with this experiment module
python -m expt_automation --experiment list    # list the experiment modules
```

Settings are saved to `~/.expt_automation/settings.json`. That includes which devices are
simulated and which were connected; those reconnect at the next startup, and the
experiment module used last. A settings file from before the rename
(`~/.dendritic_stim/settings.json`) is taken over on the first start. Each run writes a CSV
log to `~/.expt_automation/logs/`, with a wall-clock `unix_time` for each condition start and
each DMD pulse.

Tests: `pytest tests`.
- `test_hardware_io.py` runs the real stage and LED drivers against serial-port emulators
  (`tests/fake_serial_devices.py`, Linux/macOS only). It checks command timing and the
  connect/failure behaviour.
- `test_core.py` covers the `.rgn` parsing, the coordinate maths, condition generation and a
  full simulated run.
- `test_modules.py` covers module discovery, module settings, migration of an old settings
  file and switching modules in the main window.

## Experiment modules

```
expt_automation/
  hardware/ devices.py config.py roi.py calibration.py recording.py ...   the core
  gui/        core tabs: ROIs & DMD, DMD calibration, Stage & Z-stack, Hardware, status
  experiments/
    base.py            ExperimentModule, Rig (what the core gives a module)
    dendritic/         Dendritic integration: Experiment + Sequences tabs
    control_only/      Device control only: no experiment tabs
```

**Switching:** *Experiment* menu. The module's tabs come first, then the core's. Switching
is refused while an experiment runs. Each module keeps its own settings; the choice is
remembered.

**Writing a module:** make a package `expt_automation/experiments/<name>/` whose
`__init__.py` defines `MODULE`, a subclass of `ExperimentModule`. It is listed in the menu
automatically. Details are in the docstring of `experiments/base.py`; `dendritic/` is the
full example. In short:

```python
from dataclasses import dataclass
from ..base import ExperimentModule

@dataclass
class MySettings:                  # saved under "modules": {"my_expt": {...}}
    repeats: int = 5

class MyModule(ExperimentModule):
    name = "my_expt"               # stored in the settings: don't change it later
    title = "My experiment"        # menu and window title
    settings_cls = MySettings

    def __init__(self, rig):
        super().__init__(rig)      # self.s: this module's settings + the core's, one object
        self.panel = MyPanel(self.s, rig)

    def tabs(self):
        return [(self.panel, "My experiment")]

MODULE = MyModule
```

What a module gets in `rig`: `settings` (core), `mgr` (the device manager:
`mgr.dev("led" | "dmd" | "stage" | "ephys")`), `recording` (one ephys recording per
condition), `rois` (the ROIs & DMD tab: ROIs, DMD transform, `rois_changed`), `status`,
`hardware` and `dmd_busy()` (e.g. a Z-stack is using the DMD).

What a module tells the core:

* `running(bool)`: while True, the core locks its own DMD/ROI/Z-stack/hardware controls and
  the Experiment menu. `abort()` must stop a run (emergency stop); `can_close()` is asked
  before switching modules or quitting.
* `status_changed(html)`: the experiment paragraph in the status column.
* `preview_rois` / `preview_active`: ROI outlines and highlights on the DMD preview.
* `naming`: a `recording.Naming` subclass for the recording file names (the fields the
  Hardware tab's *File name* template can use). Without it, recordings get generic names
  and the field is disabled.
* Connect core signals with `self.link(signal, slot)` so they are disconnected when the
  module is unloaded.

## Architecture: why the GUI stays responsive

- **No hardware access on the GUI thread.** Each device has a worker thread (`devices.py`) that
  runs queued commands in order. When idle, it polls the stage position (4 Hz) or the LED
  status (1 Hz).
- **The experiment runs on its own thread** and talks to the LED and DMD drivers directly.
  LED status polling pauses during a run.
- **Serial replies return as soon as the reply line arrives.** On the emulators, an LED command
  takes about 8 ms and a stage position read about 9 ms.
- **Trials are timed by the DMD.** Each condition
  is one DMD sequence: the stimulus (a pulse, or a sequence from the Sequences tab), then
  the inter-trial interval as dark (the all-off frame), looped once per trial with
  `SequenceLoopCount`. The PC starts it with one command, so no PC delay can move a trial.
  * The LED is switched on once before the condition and off after it, never during the
    trials: no light reaches the sample while the DMD isn't exposing.
  * The pulse times in the log and the recordings metadata are the sequence start +
    k × (stimulus + interval), i.e. the DMD's schedule.
  * A dark interval longer than the DMD's maximum exposure is split into repeats
    (`FrameCycleCount`).
  * Every trial is followed by its interval, the last one too, and Pause takes effect
    between conditions.
- **STOP, DMD Abort and the emergency stop bypass the queues**, so they act immediately.

## Screen size and display scaling

The app enables Qt's high-DPI scaling, so on Windows at 125 % or 150 % everything scales
together. Without it, Qt 5 enlarges the text but not the widgets, and text gets clipped. The
window opens at about 90 % of the screen. Long labels wrap, and tabs with two columns stack
them when the window is narrow. Each tab scrolls if the window is shorter than its content.

## Status column (right side)

Always visible next to the tabs (the old LED tab is gone; its controls live here). Drag the
divider to resize the column. Window and column sizes are remembered between sessions.
* **Emergency stop**: LED off, DMD blank, stage stop.
* **Devices**: connection state of each device; simulated ones in orange.
* **Experiment**: idle / running, the current condition, trial, and time remaining.
* **Stage position** in chip-frame µm (read-only).
* **DMD**: what it is showing, the calibration in use, and *White mask (all on)* / *No mask
  (blank)*. The white mask is held until blanked (`TriggerMode InternalSoftware`).
  Below the buttons, a **preview** of the whole DMD shows the mask on the mirrors right now
  (mirrors on = light). It comes from the driver's own record of what it last exposed and
  for how long, so it costs no USB traffic. Short experiment pulses are held on screen for
  0.3 s so they can be seen. For sequences, the first frame is shown.
  During a run the preview also outlines every ROI (blue) and highlights in yellow the
  ROIs the current condition stimulates: its ROI set, or every ROI in its
  sequence. The highlight lasts for the whole condition, and the outlines go away when the
  run ends.
* **pE-800 LED**, laid out like the CoolLED software, sorted by wavelength:
  * A slider and a % box set the intensity of each line.
  * The round buttons select lines, and the big button switches the selected lines on
    (`CSN`) or turns all light off. The big button is a master switch: it stays ON when
    you deselect the last line, so the next line you select lights up straight away. You
    can also press ON with nothing selected. OFF, the emergency stop and the start of an
    experiment switch it off.
  * Deselecting a line also switches it off, in one command (`CSX<ch>XF<n>`, the manual's
    set command). The driver then reads the state back, and if the unit ignored it, it
    retries as `C<ch>F` followed by `C<ch>X` (off before deselect). If the unit still keeps
    the line selected, the LED box says so in red.
  * A wavelength box fills with its colour while that line is on.

  These controls are locked while an experiment runs.

## Workflow (tabs)

Experiment and Sequences belong to the *Dendritic integration* module; the others are the
core's and are there with every module.

1. **Hardware**: one row per device. Tick *Simulate* or set its port, then *Connect*,
   *Reconnect* or *Disconnect* that device alone. Status lights for every device are in the
   status bar; simulated ones are labelled "(sim)" in orange.
2. **Stage & Z-stack**:
   * Zero XY/Z to chip coordinates.
   * Rotation: record two points on one chip row or column, compute the angle, then apply it.
   * Jog and go-to positions (chip-frame µm).
   * **Zero** sets the controller's own position to 0 (`PS,0,0` / `PZ,0`), so the zero can't
     disagree with the raw position. Older versions kept a software offset in the settings
     file. That offset went stale whenever the controller restarted at 0, and it is now
     cleared on startup.
   * **Z units.** The controller counts focus position in motor steps. The default is 50
     steps/µm (0.02 µm/step); change it as "µm / step Z" on the Hardware tab.
   * Z jogs and Z-stacks set the focus step (`C`, whole steps), read it back, then move with
     `U`/`D`. A red warning appears if the step the controller reports is far from the request.
   * Z-stack runs bottom → top and needs the DMD. At each plane it waits *Dwell before
     light*, then shows a white mask (all mirrors on) for *Exposure*, as a one-event DMD
     sequence. The camera is triggered by the DMD's exposure-active output, so the program
     sends no camera trigger of its own. The time between planes isn't critical: it is
     set by the stage moves and the dwell.
   * The LED is not switched by the Z-stack: set it in the LED box first.
   * A Z-stack and an experiment can't run at the same time (both use the DMD).
   * To set the limits, focus on the bottom and press *Set Z* on the Bottom line, then focus
     on the top and press *Set Z* on the Top line. This switches *Relative to current Z* off,
     since the limits are now absolute positions.
3. **ROIs & DMD**: **draw ROIs on a camera image or z-stack** (recommended, see below), or
   load Andor iQ `.rgn` files. For `.rgn` files only `_FRAPPA` regions are loaded, named by
   their iQ label, and each file must first be **aligned to a camera image** (see below).
   ROIs are in camera pixels, and the camera → DMD calibration (next tab) maps them to
   mirrors. The *On the DMD* page shows the result, together with the DMD controls. ROIs that
   fall partly off the DMD are listed in red. You can test-expose an ROI, and build or run
   DMD sequences. ROIs can be loaded and planned without a DMD connected.
3b. **DMD calibration** (camera → DMD), see below.
4. **Experiment**: pick wavelengths and power lists (`1,3,5,10` or `5:5:40`), a trial count and an
   order, then generate. You can edit, reorder, duplicate, delete, shuffle, and save or load the
   list as CSV. The run-time estimate updates live.
   * **ROI sets** stimulate several ROIs together in one condition; their DMD masks are OR'ed
     into one pattern. Type the sets separated by `;`, e.g. `3-5,7-9; 12; 2,6`.
     * Within a set, use names or ranges separated by commas. `3-5,7-9` means ROIs 3, 4, 5,
       7, 8 and 9.
     * Plain numbers also find prefixed names: with ROIs `D1`…`D9`, `3-5` means `D3`, `D4`,
       `D5`. An exact name always wins, and a number that fits two prefixes is an error.
     * Leave the field empty to use every checked ROI on its own, as before.
   * **+ single ROIs** (next to *Stimulus*) adds one condition for each ROI checked in the
     ROIs & DMD tab, before the ROI sets or the sequence.
     * The ROI cell of the condition table also accepts a typed set. Sets are written in a
       short form (`9,8,7` → `7-9`), and a set with unknown ROIs is shown in red.
5. **RUN** needs the LED and DMD connected. It asks for confirmation if either one is simulated.
   * Finished conditions turn grey and the running one is highlighted.
   * The progress bar shows elapsed time and an ETA.
   * Pause takes effect between conditions. Abort and the emergency stop switch off the LEDs and
     blank the DMD.
   * Already-finished conditions are skipped, so an aborted run can be resumed.

## Drawing ROIs on a z-stack (ROIs & DMD tab → Camera image)

This avoids the iQ coordinate problem below. ROIs drawn here are in camera pixels from the
start.

1. **Load the image** with one of two buttons:
   * **Load image / stack…**: a single image, or a z-stack as a multi-page TIFF (ImageJ
     stacks and hyperstacks; all planes in file order) or a 3-D `.npy`. Uncompressed TIFFs
     are memory-mapped, so large stacks open quickly.
   * **Load folder…**: a folder of single images, one plane per file, like ImageJ's
     *Import › Image Sequence*.
     * Files are sorted by name with numbers in numeric order, so `img_2` comes before `img_10`.
     * Only the most common file type in the folder is used.
     * Planes are read as they are shown, so large sequences don't have to fit in memory.

   Contrast is set once for the whole stack. The image may use any binning (see
   [Binning and crop](#binning-and-crop)).
2. **Change plane** with Shift+wheel, the slider or PgUp/PgDn. The plain wheel zooms. *Max
   projection* shows the brightest value through the stack.
3. **Pick a tool**:

   | Tool | How |
   |---|---|
   | Rectangle | drag; Shift = square |
   | Ellipse | drag; Shift = circle |
   | Polygon | click the corners. **Right-click**, double-click, Enter or a click on the first corner closes it. Backspace removes the last corner, and Esc cancels. |
   | Freehand | hold the button and draw the outline; it closes when you let go |
   | Line | hold the button and draw along a dendrite; the ROI is the stroke at the set width (px) |

   A right-click (without dragging) finishes the ROI being drawn, and a right-drag pans.
   A tool stays active, so you can draw several ROIs in a row. Esc returns to *Select*.
4. **Edit**:
   * In *Select*, click an ROI to select it, and drag (or use the arrow keys) to move it.
   * **Delete** removes the selected ROIs.
   * **Undo** (Ctrl+Z) reverts the last drawing, move or alignment change.
5. **Save drawn…** writes the drawn ROIs to a JSON file, with camera coordinates, shape, plane
   and the image path. **Load ROI file(s)…** reads it back, with no alignment needed. The
   image comes back too if it still exists. The app asks before quitting with unsaved
   drawn ROIs.

Drawn ROIs are numbered with the lowest free number (1, 2, …), and the list shows the plane each was drawn on. The plane is
only a note: the DMD pattern is the same 2-D mask whatever the plane.

### Binning and crop

The z-stack and the calibration image usually differ in camera binning. The imaging software
writes the binning and the capture region into each TIFF's image description. The program
reads it from:
* the calibration image (DMD calibration tab, saved with the calibration);
* the loaded image or stack (for a folder, its first file).

The image is then scaled, and shifted if the crops differ, onto the calibration image's
pixels. ROIs are always stored in calibration-image pixels, so a ROI drawn on a 4×4-binned
stack lands on the same mirrors as on a 1×1 image.

The **Binning** box next to the image shows what was read. Set it by hand for files without
metadata. "?" means the same as the calibration. The calibration tab has the same box, which
also edits the saved calibration when no image is loaded. Saved drawn-ROI files record the
calibration binning, and are converted if you load them under a calibration with another
binning.

## Aligning iQ ROI files to the camera (ROIs & DMD tab)

iQ draws ROIs on its "live capture" screen region, and the `.rgn` points are pixels of
that region. The region's size and position are not saved in the file. So the same file
means different camera positions depending on how big the capture window was. The
coordinates have to be matched to the camera image by hand, once per file:

1. Load the ROI file, then **Load image / stack…** with the camera image the ROIs were drawn on.
   Its binning is taken into account (see [Binning and crop](#binning-and-crop)).
2. Line the ROIs up with the structures in the image:
   * Drag any ROI to move all ROIs of that file.
   * **Ctrl+wheel** scales about the cursor (add Shift for fine steps).
   * Arrow keys nudge by 1 px (Shift: 10), and **+/−** scale by 0.5 %.
   * You can also type the scale and offset. The X/Y scale stays the same unless you untick
     *Same X/Y scale*.

   A tip for the scale: put the mouse on a structure near one ROI and Ctrl+wheel there, so
   that ROI stays put while the others move. Then move everything with a drag.
3. Tick **Aligned** for the file.

All ROIs of a file share one alignment: camera = file × scale + offset. If you load several
files, choose which one to align with the *File* box, or by clicking one of its ROIs.

The alignment and the image path are saved per ROI file path in the settings. The next
time you load the same file, they come back. ROIs of files not ticked as aligned are marked
⚠ in the list, and RUN warns before using them. The run log lists the alignment of every
ROI file used.

## Camera → DMD calibration (DMD calibration tab)

This maps camera pixels to DMD mirrors. Together with the per-file alignment above, the
full path is: ROI file → (alignment) → camera px → (calibration) → DMD mirrors.

1. **Project the spot pattern**: a grid of squares (3×3 by default) at known mirror
   positions. Spot 1 is the largest and spot 2 medium, so rotation and mirror flips are
   unambiguous. Spots are numbered row by row in DMD space, as shown in the thumbnail.
2. **Image it** on a flat fluorescent sample, save it as TIFF (16-bit is fine) and load it.
   Its camera binning is read from the metadata, or you can type it in. Images you draw ROIs
   on may use another binning.
3. **Click spots 1, 2 and the other spot next to spot 1** (spot 4 on a 3×3 grid). Each click
   snaps to the spot's centre. The other spots are then predicted and found automatically.
   Spots that can't be found (off the image or too faint) are shown dashed red: click near one
   to mark it, or fit without it. Click any spot to re-mark it; Shift+click places a mark
   exactly, without snapping.
4. **Fit**:
   * *Affine* (≥3 spots) covers shift, rotation, scale, shear and mirror flips.
   * *Projective* (≥4 spots) also corrects tilt and keystone.

   The table shows each spot's error in mirrors, and errors under 1 mirror are good. *Save
   calibration* stores the matrix in the settings file. ROI masks, the preview and experiments
   then use it, and the Experiment tab warns before running without one.
5. **Check**: in *test mode*, clicking a point on the image projects a small spot where the
   calibration says that point is. With the camera live, it should land on the click. Exposing
   an aligned ROI from the ROIs & DMD tab is the end-to-end test.

*Practice image (simulated)* makes a synthetic camera image of the pattern, with random
rotation, scale and flip, so the procedure can be tried without the rig.

Coordinates are continuous pixel coordinates: pixel *i* covers [i, i+1). If iQ counts .rgn
coordinates from pixel centres instead, there is a constant half-pixel offset of at most 0.5
camera px, which is well below one mirror at typical magnifications.

## ROI sequences (Sequences tab)

A sequence says when each ROI is exposed, drawn like a digital waveform viewer: one track
per ROI (or ROI set), high while that ROI is lit. At every moment the DMD shows the OR of
the tracks that are high.

**Editing:**

| Action | How |
|---|---|
| Add a track | type an ROI or ROI set (`3-5`) next to *ROI*, then **Add track**. Each ROI or set gets one track: a set with exactly the same ROIs as an existing track is refused (sets that only partly overlap are fine). |
| Add a pulse | hover over any dark stretch of a track (a **+** and a ghost pulse appear) and click. A track can have any number of pulses; a new one keeps at least the minimum dT from the track's other pulses and shrinks to fit a short gap. *New pulse* sets the width. |
| Move in time | drag a pulse (or a dark part of its track): the whole track moves |
| Move several tracks | Shift/Ctrl+click tracks (or their names) to select them, then drag one |
| Change timing | drag a pulse's rising or falling edge (the cursor shows ↔), or type start and width under *Selected pulse* |
| Delete | select a pulse and press Delete, or use the right-click menu |
| View | wheel zooms, Shift+wheel scrolls, right/middle-drag pans, **Fit** |
| Undo | **Undo** or Ctrl+Z |
| During a run | the sequences the run plays are locked; other sequences can still be edited. *Play on DMD*, overlap mode and the minimum dT are locked for the whole run. |

Edges snap to nearby edges and to a grid that follows the zoom.

**Minimum dT:** edges are either at the same time or at least *Min dT* apart. That is at
least 0.1 ms, and at least the DMD's shortest sequence exposure, which is read from the SDK
once the DMD is connected. Dragging respects it. Stretches that constraints or sweep values
make shorter are shaded red, and the run refuses them.

**Constraints** keep the timing between pulses fixed:
* Right-click an edge, choose *Constrain … to another edge*, then click the reference edge
  (Esc cancels).
* The rule is *edge = reference + value*. It gets a default name (`c1`, `c2`, …) and starts
  at the present distance, so nothing jumps.
* Rename it or change its value in the *Constraints* table. A yellow dimension line shows
  it, and a diamond marks the constrained edge.
* Moving the reference moves the constrained edge with it. A constrained rising edge moves
  its whole pulse; a constrained falling edge changes the width.
* Moving the constrained edge itself changes the constraint's value.
* Constraints can chain. A constraint that would make a loop is refused.

**On the DMD:** each unique combination of ROIs that are on becomes one stored frame, and the
sequence plays from the DMD's sequence memory with the DMD's own timing.
* **Overlap mode** (on by default) sets the DMD's `OverlapMode`: there are no mirrors-off
  periods between frames. Dark stretches are then shown as an all-off frame.
* With overlap off, dark stretches become the DMD's gap time.
* **Play on DMD** uploads the sequence and plays it once. It does not switch the LED; the
  status column previews it frame by frame.

**In an experiment:** on the Experiment tab, set *Stimulus* to *Sequence*, pick the sequence,
and optionally a constraint to **sweep** with its values (`0,5,10,20` or `0:5:50` ms).
* You get one stimulus per value, crossed with the wavelengths and powers as usual.
* Each trial plays the sequence once (the LED is gated around it), and the ITI counts from
  the trial start.
* The condition table shows `seq1 (c1 = 10 ms)`. Its ROI column holds all the sequence's
  ROIs, which is what `{roi}` gives in file names.
* Conditions point to sequences by name. Edits made in the Sequences tab apply at run time,
  and the run-time estimate follows them.
* The recording metadata stores the resolved sequence: every pulse's on/off times relative
  to the sequence start, and the constraint values.
* Sequence and ROI-set conditions can be mixed in one list. All the run's patterns (the
  all-off frame included) must fit in frame memory together (139).

Sequences are saved in the settings file. *Export…*/*Import…* write and read one as JSON.

## DMD connection

atcore.dll loads the device libraries itself, at `AT_InitialiseLibrary`, using Windows'
default DLL search: python.exe's folder, the system folders, the current directory and `PATH`.
`os.add_dll_directory` does not reach those loads. So before initialising, the driver adds the
SDK folder to the DLL search (`SetDllDirectory`, `AddDllDirectory`, `PATH`) and runs the
initialisation from inside that folder. `C:\Program Files\Andor Mosaic 3 SDK\sdk` is searched
by default.

*Device index* = auto opens the first device whose type contains "Mosaic". If the SDK still
reports 0 devices, the error lists which DLLs from the SDK folder were actually loaded:
* Only `atcore.dll` loaded: the device libraries were still not found.
* They are loaded: the SDK ran but saw no hardware. Check power, USB, and that Andor iQ is
  closed.

To test outside the GUI:

    python -c "from expt_automation.hardware.mosaic import MosaicDMD; print(MosaicDMD(r'C:\Program Files\Andor Mosaic 3 SDK\sdk\atcore.dll').description)"

## Ephys recordings over SSH (Hardware tab → Ephys rig)

Each condition gets its own recording on the ephys PC. The program runs your recording
script there over SSH, using the system `ssh` client, so your `~/.ssh/config` applies:
host alias, user, key and port.

**Order within a condition:**

1. Start the script. Wait until it is running, or until it prints *Ready text* if that is set.
2. Wait *Record before* seconds, then select the LED line and run the trials.
3. Wait *Record after* seconds, then stop the script and wait for it to exit (it saves its file).
4. Pause for the inter-condition interval, then start the next condition.

The program never switches on light outside a recording. If the script fails to start, the
run stops before that condition is stimulated. On abort, the light goes off first, then the
recording is stopped.

**Settings:**

* **SSH host:** the alias from `~/.ssh/config`. Logging in must not ask for a password
  (use a key or an agent). Connecting checks the login and that `setsid` exists on the ephys PC.
* **Command:** for example `python3 ~/record.py {filename}`. `{filename}` is replaced by the
  shell-quoted file name. The script must record until it gets Ctrl+C (SIGINT), then save
  and exit. It runs in its own process group, and the stop signal goes to the whole group.
  It is escalated to SIGTERM, then SIGKILL, if the script hasn't exited after *Stop with … timeout*.
* **File name:** a template filled per condition. It belongs to the experiment module (each
  module keeps its own and decides the fields; the core's fields are
  `{run_id} {date} {time} {index} {rep}`). With *Dendritic integration*:
  `{run_id} {date} {time} {index} {roi} {nm} {power} {trials} {pulse} {pulse_ms} {channel} {rep} {seq}`.
  * Format specs work (`{index:03d}`), and `2.5 %` is written `2p5`.
  * `{roi}` is the condition's ROI set, with commas written as `n` and letter prefixes of numbered ROIs dropped: `D3-5,D7-9` becomes `3-5n7-9`.
  * `{pulse}` is the DMD pulse length with its unit (`10ms`); `{pulse_ms}` is the number alone.
    For a sequence condition both give the sequence's length.
  * `{seq}` is `_seq-NAME_c1-10ms` for a sequence condition (its name and swept constraint
    values) and empty otherwise.
  * The default is
    `{date}_{time}_c{index:03d}_roi-{roi}_{nm}nm_{power}pct_{pulse}{seq}_{trials}x`.
  * A preview shows an example.
  * **Repetitions:** if the same condition (ROI set, wavelength, power, trials) appears more
    than once in the list, its recordings get `_1`, `_2`, … at the end. The count runs over
    the whole list, finished conditions included, so a resumed run keeps the numbers. Put
    `{rep}` in the template to place the number yourself.
  * If two different conditions still end up with the same name, the second gets `_dup2`.
  * Use `/` for directories, e.g. `{date}/{run_id}/c{index:03d}_roi-{roi}`.
  * A relative path is relative to the script's working directory. Your script must create
    those directories if they don't exist.
  * A path starting with `/` or `~/` is absolute, and the program creates its directories
    on the ephys PC first.
  * Within each part, characters other than letters, digits and `. _ , -` become `-`. Empty
    and `..` parts are dropped.
  * The metadata JSON uses the full path as the key.
* **Metadata dir** (optional): a folder on the ephys PC that also gets a copy of the metadata file.
* **Test recording (3 s):** starts, stops and shows the script's output.

**Metadata:** `~/.expt_automation/logs/<run_id>_recordings.json` is updated after every condition.
It maps each recording file name to that recording's metadata:

* the condition: ROI set and its member ROIs, wavelength, power, trials, LED channel;
* each ROI's camera vertices and source file, and the combined DMD mask's centroid/size;
* timing and the unix time of every pulse;
* recording start/ready/stop times, status, the script's exit code and the end of its output.

The file also holds run-level information: stage position, calibration, ROI image and file
alignments. The `<run_id>.csv` stimulation log now also has `record_start` and `record_stop`
rows. Keep the two PCs' clocks synchronised (NTP) so unix times line up.

With *Simulate* ticked nothing runs over SSH, but the metadata file is still written. If the
rig is not connected, the run asks before going ahead without recordings. The run-time
estimate includes the before/after time plus about 2 s of SSH overhead per condition.

## ⚠ Check on the rig

* **Sequences on the DMD.** These are untested on the hardware so far:
  * `OverlapMode` is set before the events are uploaded (and again before each sequence
    plays).
  * Each event uses `FrameCount 1`, `SequenceExposureTime` = the segment length in seconds
    and `SequenceGapTime` = the dark stretch after it (overlap off).
  * The device refuses a gap of 0 (`AT_ERR_OUTOFRANGE`), even in overlap mode where it
    ignores the gap. The gap is therefore set to at least the device's minimum
    (`AT_GetFloatMin(SequenceGapTime)`): in overlap mode just that minimum, with overlap off
    the missing time is taken from the frame's exposure so the total length is unchanged.
    An out-of-range error now also names the value and the allowed range.
  * The minimum dT floor is read with `AT_GetFloatMin(SequenceExposureTime)`.

  Use *Play on DMD* with a camera (or a photodiode) to check the timing of a short sequence.
* **DMD-timed trials.** Check with a photodiode that a condition's pulses come exactly one
  period apart (`SequenceLoopCount` repeats the stimulus + dark interval), and that an
  interval longer than the DMD's maximum exposure (split with `FrameCycleCount`) is right.

* **Capture region units.** Binning is read from `Binning = n`. The crop offset from
  `Capture Region = (X0=…, Y0=…)` is assumed to be in *unbinned* sensor pixels. It only
  matters when the calibration image and the stack have different crops. To check, load a
  cropped stack and see whether it sits on the same structures as a full-frame image.

* **`.rgn` overlay types.** Type 5 (polygon) is confirmed. Type 4 is assumed to be an ellipse
  filling the box between its 2 points (see `SHAPE_TYPES` in `roi.py`).
* **Z scale.** Check 50 steps/µm against the microscope's focus readout.
* **pE-800 replies.** The driver expects one reply line per set command (per the manual). If
  the unit doesn't reply, it stops waiting for replies after the first timeout.
* **Wavelength readout.** The LED controls in the status column should list your actual wavelengths. If a row shows
  "unknown λ", or none appear at all, the `LAMS` reply differs from the expected
  `LAM:<ch>:<nm>` lines. That needs a fix in `CoolLED._read_wavelengths`.
