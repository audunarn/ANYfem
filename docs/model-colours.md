# Model colour modes

The camera toolbar offers **Thickness**, **Section**, **Density**, **Intersections** (icon only) and **Default**. These change only the displayed model or mesh. The selected colour mode stays active when switching between Model and Mesh. Default restores the ordinary colours. Results and diagnostic mesh inspection keep their own colours.

- Thickness groups plates by their actual SI thickness. Equal thicknesses share a colour even when section names differ. The legend uses the project's length units.
- Section gives each stable beam-section definition a deterministic colour, including both its axis and displayed profile. Grey identifies unassigned entities.
- Density in Model displays the mesher's requested target size, sampled on displayed geometry using the project's resolved local refinement controls. Its legend says **Target mesh size**. If no global target is stored, or a refinement cannot be resolved, the legend explains why the target is unavailable.
- Density in Mesh displays **Actual element size**: the square root of the shell corner-polygon area or the end-to-end beam length. This is a characteristic size, not a quality score or a guarantee of meshing tolerance. Imported meshes use their elements and any available section-owner information; no geometry is inferred.

The legend is bounded to the canvas. Large category lists are shortened on the canvas; the active colour button's tooltip contains the full category key. Show legend, legend width and font settings also apply. Colour modes do not edit sections, mesh controls, selection, geometry, saved project data or result field colour maps.

Density legends use evenly spaced range levels and four significant figures. Numerically different sizes that share the same displayed range endpoint value use a single display colour; this changes only the colour scale.

## Intersections

Shows where other plates and beams meet the inside of a plate, on a pale model:

- thick red lines: another plate crosses or lands inside the plate, or three or more plates share the line;
- thin blue lines: a beam runs along the plate, away from its outline;
- blue points: a beam ends in or passes through the plate where no line is drawn;
- red points: another plate touches the plate only at a point.

Plate outlines, corners between two plates and seams between two plates are not intersections. The lines show through plates, cannot be picked and do not change the model. Supports, loads and wet surfaces are hidden in this view.

In Model, shared edges appear at once and the other crossings follow from a background calculation of the authored geometry. The legend says while that runs, and gives the reason if it cannot be completed; missing lines then do not mean that there is no crossing. A large model with many curved plates can take several minutes (about eight for the floating tripod example). In Mesh, the lines follow the connected elements and need no calculation; plate joints that the mesh ties without shared nodes are counted in the legend but not drawn. Plates that touch only at a point are marked in Model only.
