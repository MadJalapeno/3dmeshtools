"""Help text shown in the window."""

HELP_VIEW = ("<b>View:</b> Rotate = left-drag &nbsp;·&nbsp; Pan = middle-drag or Shift+left-drag"
             " &nbsp;·&nbsp; Zoom = scroll wheel &nbsp;·&nbsp; Roll = Ctrl+left-drag"
             " &nbsp;·&nbsp; Fit to window = Ctrl+0")

QUICK_START = """
<h3>Quick start</h3>
<p><b>Picking points:</b> <b>right-click</b> on the model (or hover over it and press <b>P</b>).
Picks are numbered P1, P2, P3. A 4th pick starts a new set. <b>Esc</b> clears them.
Every pick shows its coordinates; 2 picks show the distance; 3 picks also show the angle at
P2 and the diameter of the circle through all three (pick 3 points round a hole).
<i>Edit &gt; Copy measurements</i> copies them.</p>
<ol>
<li><b>Check and clean the scan</b> (optional) - <i>Mesh &gt; Check mesh</i> (Ctrl+I) lists holes,
    loose pieces and other problems. <i>Remove small pieces</i> deletes scanner debris;
    <i>Fill holes</i> closes small holes so the mesh is watertight for printing.</li>
<li><b>Level the part</b> - pick 3 points spread out on the face that should sit on the bed,
    or use <i>Plane &gt; Find plane</i> (Ctrl+R; repeat to cycle through flat areas).
    Optionally <i>Refine</i> (Ctrl+E) to fit the whole face, <i>Flatten face</i> (Ctrl+G) to
    make a rough scanned face perfectly flat, <i>Flip</i> (Ctrl+F) if the arrow
    points the wrong way, then <i>Level</i> (Enter). The arrow shows the new +Z.</li>
<li><b>Square it up</b> - pick 2 points along a straight edge (or 3 on a side face) and use
    <i>Align &gt; parallel to X / Y</i> (Ctrl+1 / Ctrl+2). Only rotates about Z.</li>
<li><b>Scale</b> (optional) - pick 2 points across a known dimension, <i>Scale &gt; Set
    distance</i> (Ctrl+K), type the real value.</li>
<li><b>Set the origin</b> - <i>Origin &gt; Center of extents XY</i> (Ctrl+4), or put the centre
    of a hole (3 picks round it) on the origin.</li>
<li><b>Reduce file size</b> (optional) - <i>Mesh &gt; Reduce file size</i> (Ctrl+D).</li>
<li><b>Check what changed</b> - <i>View &gt; Deviation map</i> (Ctrl+Shift+D) colours the part by
    how far each point has moved from the original scan.</li>
<li><b>Save</b> (Ctrl+S) - writes <tt>name_aligned.stl</tt> plus <tt>name_aligned_matrix.txt</tt>
    (the combined 4x4 transform, for <tt>--apply-matrix</tt>).</li>
</ol>
<p>Every step can be undone with Ctrl+Z. Drag a file onto the window to open it;
<i>File &gt; Open recent</i> lists the last ten.</p>
<p><b>Working with Claude:</b> line the scan up here and save it, then Claude can do the
rest - check, repair, compare, cut sections and export them as flat STEP surfaces - through
the MCP server (<tt>3dmeshtools.py --mcp</tt>; needs <tt>pip install mcp cadquery-ocp</tt>).
See the README for setup.</p>
<p><b>Sections as STEP surfaces</b> (flat sections, radial planes or cylindrical rings) is in
<b>3D Mesh Sections</b>: run <tt>3dmeshsections.py</tt>.</p>
"""

CONTROLS = """
<h3>Mouse</h3>
<table cellpadding="3">
<tr><td>Rotate</td><td>left-drag</td></tr>
<tr><td>Pan</td><td>middle-drag, or Shift + left-drag</td></tr>
<tr><td>Zoom</td><td>scroll wheel</td></tr>
<tr><td>Roll (spin in screen plane)</td><td>Ctrl + left-drag</td></tr>
<tr><td>Pick a point</td><td>right-click on the model, or hover and press P</td></tr>
</table>
<h3>3D mouse (3Dconnexion SpaceMouse, SpacePilot...)</h3>
<p>Works when the optional <i>hidapi</i> package is installed
(<code>python -m pip install hidapi</code>). The model follows the cap: push, pull, lift,
tilt and twist it the way you want the model to go. The device's buttons work too: Fit,
Top / Front / Right, Iso, Roll, +/&minus; speed, Rotation and Pan/Zoom on/off, Dominant
axis, and Menu for the settings (<i>View &gt; 3D mouse settings</i>), where you can set
the speed and reverse any motion.</p>
<h3>Keyboard</h3>
<table cellpadding="3">
<tr><td>Ctrl+O / Ctrl+S</td><td>Open / Save</td></tr>
<tr><td>Ctrl+Z</td><td>Undo</td></tr>
<tr><td>Esc</td><td>Clear picks</td></tr>
<tr><td>Ctrl+Shift+C</td><td>Copy measurements</td></tr>
<tr><td>Ctrl+I</td><td>Check mesh</td></tr>
<tr><td>Ctrl+R</td><td>Find plane - repeat for the next one</td></tr>
<tr><td>Ctrl+E / Ctrl+F</td><td>Refine plane / Flip plane normal</td></tr>
<tr><td>Ctrl+G</td><td>Flatten face onto plane</td></tr>
<tr><td>Enter or Ctrl+L</td><td>Level on plane</td></tr>
<tr><td>Ctrl+1 / Ctrl+2 / Ctrl+3</td><td>Align to X / Align to Y / Rotate 90&deg;</td></tr>
<tr><td>Ctrl+4 / Ctrl+5</td><td>Origin to center of extents XY / XYZ</td></tr>
<tr><td>Ctrl+K</td><td>Scale so P1-P2 is a typed distance</td></tr>
<tr><td>Ctrl+T</td><td>Set plane tolerance</td></tr>
<tr><td>Ctrl+D</td><td>Reduce file size</td></tr>
<tr><td>Ctrl+Shift+D</td><td>Deviation map on/off</td></tr>
<tr><td>Ctrl+0</td><td>Fit view</td></tr>
<tr><td>F1</td><td>Quick start</td></tr>
</table>
"""

ABOUT_BODY = (
    "<p>Level, flatten, square up, scale, repair, shrink and re-origin STL / PLY / OBJ"
    " meshes - built for tidying up 3D scans before CAD or printing.</p>"
    "<p>Planes from 3 picked points or RANSAC, least-squares refinement, face flattening,"
    " edge/face alignment, measuring, distance-based scaling, mesh checking, small-piece"
    " removal, hole filling, file-size reduction, a deviation map, and a saved 4x4"
    " transform that can be re-applied to other files.</p>")
