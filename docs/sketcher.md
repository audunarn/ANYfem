# Sketcher

Start a sketch from Geometry, or open an existing sketch from the model tree.
Choose a construction plane or a flat plate face. New sketches start with
Connected lines; existing sketches open with Select.

## Draw and edit

- **Select:** click a point or segment. Hold Shift to select several. Drag a
  point to move it within its plane; existing constraints remain active.
- **Line:** click the start and end. Clicking an existing endpoint reuses it.
- **Connected lines:** click successive points. Enter completes the chain;
  Close loop joins it to its first point.
- **Arc:** click the start, a point on the arc, and the end.
- **Circle:** click the centre and a point on its circumference.
- **Spline:** choose Fit-point spline or Control-point NURBS. Click the points,
  then press Enter. Closed profile creates a closed curve. Degree and optional
  control-point weights are available under Advanced.
- **Rounded corner:** Shift-select two straight segments meeting at a corner,
  enter the radius, then apply it.

Enter accepts the active numeric field first, then completes the drawing tool,
then finishes the sketch. Escape abandons the pending tool or drag and returns
to Select. Cancel discards the whole working sketch. Undo sketch and Redo sketch
operate within the sketch; after Finish sketch, document undo restores the
previous saved model.

## Dimensions and constraints

Select two points to set their distance in Dimensions and constraints. Select
an arc or circle to edit its radius or diameter. Use project units or explicit
units such as `250 mm`. Dimensions can also be selected in the canvas.

Coincident, Horizontal, Vertical and Fixed constrain the selected geometry.
Constraints are listed individually and can be removed. A fixed point cannot
be dragged. An inconsistent edit keeps the last valid sketch and reports the
problem; remaining degrees of freedom describe how much movement is available.

## Cut a plate

Finish the sketch, then use Cut plate, the sketch's model-tree context menu,
or Edit → Cut plate with sketch. Choose the target plate and the closed
contours to use. Preview opening validates and displays the proposed cut
without changing the project. Cut plate saves it as a linked feature.

Editing the source sketch updates its cuts. Existing holes and plate section
assignments are retained. Remove dependent cuts before deleting or suppressing
their source sketch. A successful geometry edit invalidates the existing mesh.

A contour may cross an edge of the plate or of a hole in it: only the part on
the plate is cut, and the mesh follows the notch. A contour right across gives
two or more plates; all are kept, with the same section and the same loads,
supports and mesh sizes. This works for lines and circular arcs, on a flat plate. A beam on the
cut edge stays whole and spans the notch. A line load or support on the edge
stays on the parts where plate or beam is left. The total of a line load is then
lower, and the program says by how much: in the preview, the model tree, the
progress log and the results. A finer mesh zone round the whole plate needs four
sides and is refused after a notch; give the plate itself the size. What acts on a
corner that is cut away is reported when the model is built. A plate with a wet
surface, mass or imperfection cannot be cut right across.

The contours must be coplanar with a flat plate. Refused, each with its reason:
open, self-intersecting, touching and nested contours, a contour that cuts
nothing or covers the whole plate, and one that touches an edge only in a point.
An edit of the sketch is refused, with nothing changed, if a later cut is on a
piece that would be gone, or if it joins pieces and a load, support, mesh
size or named region acts on some of them only. Separated circular
and spline holes can coexist. A contour combining arcs and NURBS, or mixed
contours with overlapping conservative bounds, is currently refused when its
validity cannot be certified. Display sampling is never used to accept an
uncertain cut.

## Extrude a curved profile

Draw a spline or control-point NURBS and press Enter to complete the curve.
Set Sketch extrusion before Finish sketch, or finish the profile first and
extrude its selected curve edges in Geometry. The swept plate follows the
actual curve; fit points and control polygons are not substituted for it.
Saving, reopening and editing the sketch retain its curve definition.

Geometry validation still applies. A rejected extrusion keeps the editable
draft and accepted model. Curves carried by an existing NURBS surface remain
unsupported as extrusion inputs.

## Internal editor boundary

`anyfem.sketcher` is an internal application subsystem. One `SketchController`
instance per window serves both the task panel and the canvas. It owns the
editing session, tool transitions, selection, drag gestures, dimensions,
local undo and commit/cancel decisions. `SketchPorts` supplies preview,
document-command, focus and notification callbacks without importing Qt.

The panel translates fields and units; the viewport translates native events,
picks and projects points, and renders overlays. `FaceSketchTask` holds the
working copy. Its former `anyfem.geometry.sketching` import remains a direct
compatibility alias. ANYgeometry continues to own curves, constraints and
validation; accepted edits still use the existing document commands and formats.

Pointer previews use batched line geometry and coalesced refreshes. Hover and
drag previews do not rebuild the form's constraint records. Curve samples are
derived display caches keyed by entity dependencies; accepted geometry always
uses the authoritative geometry and constraint operations. The last drag
position is applied on release, and ending a session cancels pending previews.
