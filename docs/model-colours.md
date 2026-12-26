# Model colour modes

The camera toolbar offers **Thickness**, **Section**, **Density**, **Intersections** and **Panels** (icons only) and **Default**. These change only the displayed model or mesh. The selected colour mode stays active when switching between Model and Mesh. Default restores the ordinary colours. Results and diagnostic mesh inspection keep their own colours.

- Thickness groups plates by their actual SI thickness. Equal thicknesses share a colour even when section names differ. The legend uses the project's length units.
- Section gives each stable beam-section definition a deterministic colour, including both its axis and displayed profile. Grey identifies unassigned entities.
- Density in Model displays the mesher's requested target size, sampled on displayed geometry using the project's resolved local refinement controls. Its legend says **Target mesh size**. If no global target is stored, or a refinement cannot be resolved, the legend explains why the target is unavailable.
- Density in Mesh displays **Actual element size**: the square root of the shell corner-polygon area or the end-to-end beam length. This is a characteristic size, not a quality score or a guarantee of meshing tolerance. Imported meshes use their elements and any available section-owner information; no geometry is inferred.

The legend is bounded to the canvas. Large category lists are shortened on the canvas; the active colour button's tooltip contains the full category key. Show legend, legend width and font settings also apply. Colour modes do not edit sections, mesh controls, selection, geometry, saved project data or result field colour maps.

Density legends use evenly spaced range levels and four significant figures. Numerically different sizes that share the same displayed range endpoint value use a single display colour; this changes only the colour scale.

## Intersections

A wireframe that shows where other plates and beams meet the inside of a plate. It has three line types:

- **Plate edges**: the outline and holes of each plate, corners, and seams between two plates;
- **Other plates inside a plate**: another plate crosses or lands inside the plate, or three or more plates share the line;
- **Beams inside a plate**: a beam runs along the plate, away from its outline.

A point in the beam colour marks where a beam ends in or passes through a plate and no line is drawn. A point in the plate colour marks where another plate touches only at a point.

**Visualization > Intersections view** has a thickness slider (1 to 12 pixels) and a colour for each line type. The view follows the slider. The settings are saved with the project and Reset appearance restores them. Both intersection types are drawn on top of plate edges. Where a plate and a beam share a line, the thinner of the two is on top so that both stay visible.

The lines show through everything in front of them, and the render mode does not affect this view. Plates are not drawn but can still be selected, and so can the plate edges that the ordinary view shows. The intersection lines cannot be selected. Beams and lines away from the plates, vertices, supports, loads and wet surfaces are not shown. Seams where the surface of a generated part simply continues appear when the part is exploded.

In Model, plate edges and shared edges appear at once, and the other crossings follow from a background calculation of the authored geometry. The legend says while that runs, and gives the reason if it cannot be completed; missing lines then do not mean that there is no crossing. A calculation that failed is tried again after a change that concerns what is shown (another thickness moves no line), or with **Calculate now**. The first calculation of a large model with many curved plates can take minutes (nearly two for the floating tripod example, on up to four processor cores); after an edit it is usually much shorter. In Mesh, the lines follow the connected elements and need no calculation; plate joints that the mesh ties without shared nodes are counted in the legend but not drawn. Plates that touch only at a point are marked in Model only. For an imported mesh that does not name its plates, the legend says that seams between plates in one plane are unknown.

When some crossings cannot be calculated, for example between two plates that overlap in one plane, the view shows all the others. It outlines the plates concerned in orange (**Plates not fully calculated**) and names them in the legend. Such a plate can have crossings that are not drawn. Lines on warped and NURBS plates are approximate: the legend names those plates, and a line can be missing there. Meshing refuses the model until the cause is removed.

The calculation does not wait for this view: about two seconds after the last change of the model it starts in the background at low priority, whichever view is shown, so that the lines are usually there when the view is chosen. Generating a mesh, solving or running a submodel goes first: unless the Intersections or Panels view is shown, it stops the calculation within a second, which continues from its finished steps afterwards. A calculation started with **Calculate now** while automatic calculation is off goes on beside the job, since nothing would start it again. The window of a submodel does the same, and waits for the jobs of the window it was opened from too.

When a project is saved, finished lines of the present model are saved with it, in the file `intersections.lines` of its data folder. An opened project shows them at once, and the legend says that they were saved with the project until the calculation has confirmed or replaced them. With manual calculation they stay until the geometry changes or a plate or beam gets its first section; another section or thickness does not move a line. The file is for display only: a mesh never uses it, it does not count for another state of the model, and it can be deleted.

On a large model the calculation can be switched to manual: clear **Calculate automatically** in **Visualization > Intersections view**. After a change of the model the view then shows only plate edges and shared edges, and says so, until **Calculate now** is pressed; the button becomes **Stop** while it runs. Nothing is then calculated in the other views either. Switching automatic calculation off also stops one that is running. A result for the present model stays. The setting is saved with the project and does not affect meshing.

ANYfem keeps the finished steps of the calculation on this computer, so a project or an example that is opened again is ready much sooner. The files are in the folder `intersections` of the user cache of ANYfem (on Windows `%LOCALAPPDATA%\ANYfem\Cache`), about 300 MB at most; those not used for longest are deleted first, and nothing is written when the disk has less than 5 GB left. The folder can be deleted at any time; ANYfem calculates what it does not find. The environment variable `ANYFEM_CACHE_DIR` names another place. The files hold geometry of your models and never leave the computer.

The background calculation and mesh generation share their result: a mesh made after the view has finished does not search for the crossings again, and neither does the next mesh of an unchanged model, for example with another element size. The view also uses the result of a finished mesh. After a change of the geometry, most crossings that the change cannot affect are taken from the last calculation, in the view as well as in a mesh; the others are calculated again. After deleting a plate that was made early in the model, nearly everything is calculated once more. Crossings on cones, on curved surfaces of other kinds and along coplanar plates are calculated every time. The view calculates on its own for models with a seam policy (such as the floating tripod example), with structural members that have no beam section, and for some curved models. This result is kept until another project is opened or the application is closed; only the lines are saved with the project.

## Panels

Shows the plate panels of the model before it is meshed: the fields between the lines where other plates and beams meet a plate. Each panel is filled by status:

- **Ready for a check**: a flat rectangle of one thickness and one material, with a plate or a beam along each of its four sides and every crossing known;
- **Refused**: a buckling check of a simple rectangular panel does not apply. The reasons are a free edge, an opening, two thicknesses or materials, no thickness or material, a curved plate, another shape than a rectangle, a beam or plate that ends inside the panel, and one that meets it only in a point inside it (when the point is on a side that is supported, the panel can stay ready);
- **Unclear**: the model does not say. The reasons are a knuckle of less than 20 degrees without a beam or another plate along it, a side that could not be judged, a beam without a section, and crossings that could not be calculated.

No buckling is calculated, and nothing is stored in the project. Click a panel for its size, thickness, sides (the first six) and all its reasons. A plate for which the panels could not be found is grey.

Two plates in one plane that share an edge form one panel when no beam or other plate lies on that edge. An angle below 0.0000001 radians (0.1 mm on 1 km) counts as one plane; a panel of several plates is unclear when such angles add up to more, and a side in several parts is then not straight. The seams of a pipe do not divide it either. A beam that ends inside a panel does not divide it.

Sides along a beam are coloured by role. Where two beams meet on a plate, one with a profile at least 1.5 times as deep is the **girder** and the other the **stiffener**. A beam that carries one beam and is carried by a deeper one is shown as a girder. Depth is measured square to the plate, with the web direction that the model gives the beam. With less difference, without a section, or with a web that leans more than 5 degrees, the role is unclear. This does not change the status of the panel. A beam that meets no other beam on the plate has its own colour. A line on two plates that see it differently has the colour that comes first in the legend.

Panels on a freely curved plate are always refused. If the model has beams, they are unclear as well, since a crossing with the part that bulges past the outline can be missed. Panels on a plate with a crossing that is only approximate are unclear too. Panels in an unknown state are never shown as ready.

The panels come with the lines of the Intersections view, from the same background calculation: **Calculate automatically** and **Calculate now** act on both views (with manual calculation, a change needs a new press, also when it is made while a calculation runs), and changing between them calculates nothing, unless a section has changed since the panels were found. While a calculation runs, all plates are grey; panels of an unfinished calculation are not shown. After a change of a plate or beam section the lines stay, and the panels are found again. This takes the crossings from the last calculation where the views and the meshes share their result (see Intersections); for other models, such as those with a seam policy, most of them are taken from it step by step. The render mode does not affect the fill. In Mesh the ordinary mesh is shown, with a note.
