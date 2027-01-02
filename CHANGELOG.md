# Changelog

## Unreleased

- **Panel buckling of curved plates with slanted ends:** a plate on a cylinder between two sides along the axis is now checked also when its ends are not square to the axis, as at a mitre or
  a sloping plate. It was refused before. It is calculated as a rectangle with the length of its longer straight side, with either method, and a note says so. The stresses are those of the
  plate itself, with the highest at its ends. Only plates without stiffeners: with a stiffener on a straight side they are refused, as before, and so is a stiffened panel beside one.
  The limit of one plate thickness for the bulge and the warnings are those of other curved panels. One more warning is for ends that rise by more than the width of the plate, and for a straight side
  shorter than that: the comparisons with shell models do not go further. These comparisons had both ends slanted alike, and plates up to six times as long as wide. "Mesh for buckling" gives such plates two rows of elements too.
  Another new warning is for a slanted end where only one other plate goes on at an angle (but not square to it), without a ring, beam or third plate, as at most mitres: compression pushes the plates sideways at
  such a bend, and the check does not include that. Simple shell models of a flat plate with a bend of 10 degrees collapsed at about a quarter less load than the straight one reached with webs along its sides, and at almost half without. Flat plates
  and curved rectangles that end at such a bend have the same limit, without the warning.
  A beam along a line that another plate holds as well is no stiffener here, as for all other panels. Flat plates and curved rectangles are checked as before, with the same usage factors. One thing
  can be new for a curved rectangle beside a plate with a slanted end: the warning that the stresses of the two do not meet, because there is now something to compare with.
- Fixed: a plate or line that was divided (Split plate, Split line, Strips) kept its imperfection or mesh size on one part only after the project was saved and opened again, without a message. All parts keep it now, as before saving. This concerned plates and lines made without a construction feature; reopening kept supports, loads, masses, sections, named regions and fixed divisions. Results of such a project change, to those it gave before it was first closed.
  A project file that was only saved after the division still names the divided plate, and opens complete. A file that was saved again after a faulty opening names one part, cannot be told from a deliberate choice, and is left as it is: check the imperfections and mesh sizes of divided plates in such projects.
  With a divided plate, a mesh size follows all parts through a later opening or other feature edit. With an imperfection such an edit is refused, after reopening just as it already was before saving (after reopening it used to go through, on one part only); the message says which imperfection, on which plates, and what to do: remove it, make the change, add it again. The Qt window can now edit the imperfection of a divided plate (it failed with "no face N").
- A model with beams that the mesher refuses is now prepared and meshed once more without the helper edges that start where a beam ends on a point that plates already share (ANYgeometry's seam policy
  `shared_vertex`). On a stiffened column with a base plate these edges cut slivers: the tripod example with beams (12 webs) was refused at a corner of 5.3 degrees and now meshes. A model that meshes at the first try keeps
  its mesh. The mesh record says so (`structural_preparation["seam_retry"]`, with the first refusal); if the second try fails as well, the first refusal is shown. No second try after a cancellation, a limit on
  the number of elements or a spent time limit. Such a refused model takes up to twice as long. With 48 webs the tripod did not finish within 40 minutes.
  ANYgeometry is pinned at 8a5790b0 for it (#194 and #195; no changed results).
- Fixed: Measure in the Qt window only said "Applied Measure geometry". It shows the value with its unit (the project's display units), what was measured, and, where ANYgeometry says the number is approximate, "about ... (approximate)" with the reason; the line is also in the status bar. A shown value is taken away when a measurement fails and when the selection, the model, the units or the project changes; the status line says what was measured.
  The Tk window marks an approximate value the same way and shows the reason in its status line; its units and other lines are as before. A value without a mark is not thereby stated to be exact: areas and lengths say nothing about their accuracy.

- New warning after meshing: beam ends that stop less than 1 mm from a plate without being on it. They look connected on the screen, but are not
  connected there in the calculation. The message names the beam, its line, the end point, the plate and the gap, for the first ten such points, and
  counts the other ends. It is shown in the status line and the Mesh panel, saved with the mesh record, also by `project.mesh_session()`, and given by automation as `beam_end_warning`;
  `beam_end_gaps` beside it, and Copy mesh diagnosis, have every end; the tooltip in the Mesh panel (Qt) has the first 20 entries. A mesh without such ends has
  neither entry, unless the check itself fails: then the mesh is kept and both say why. The check moves and connects nothing and changes no mesh or result. Not listed: an end that is on another plate, a point inside a beam, or where a line goes on straight (to 0.1 mrad, as after a split) in the next one that got its section by itself,
  also at a bend, a beam that is on the plate within 0.1 m of its end (the check does not say whether the mesh connects it there), and an end that a connection made by hand names or has on one of its lines. For
  each beam end only the nearest such plate is named. Curved plates beside the end that ANYgeometry cannot measure are all named as such, in addition: any of them can be nearer.
  A curved beam with a dip onto the plate in a very short knot span can be listed although it is on the plate. A beam that runs less than 1 mm beside
  a curved plate that is no cylinder, cone or extruded wall, or beside a rim that is neither straight nor an arc, takes up to 0.2 s per end to check.
  The same warning names beam ends that are on a plate while the mesh does not join them to it: the end has a node of its own that no plate element uses, nor a
  coupling to one, and the beam has none within 0.1 m of its end. It names the first ten points of this kind too. Not named: an end a
  small gap off such a plate whose beam touches the plate within 0.1 m of its end where the mesh could not join it either. That happens where ANYgeometry could not make the joint, as on a plate from a file with about nine digits, whose corners are some nanometres off its stored plane.
  The check needs the pinned ANYgeometry. **Changed result:** that version also connects a beam that lies in the plane of a flat plate and
  starts or ends exactly on its side or corner. Before, such a beam could stay unconnected without a message. Where that was so, the model gets a common node there, and other results.
- **Changed result:** a straight beam that ends where it only touches a cylindrical plate, such as a column, is now joined to it also when it ends up to 0.1 mm
  past the exact contact (less for a radius under 1.25 m). The model was refused before ("published stations do not correspond to the exact roots within the bound"). For such
  a model the intersections are calculated again for each mesh: that plan is not kept for reuse.
- A flat plate that goes through a curved free-form (NURBS) plate away from its edges, such as a deck through a dome, is now refused right after
  the connections are planned, with the numbers of the plates. Such a model cannot be meshed yet, with any strategy. With the pinned ANYgeometry its connections can be
  planned also when beams and other plates are in the model; the mesher then refused it after up to 39 minutes, without naming a plate. A dome and a deck alone did that before too.
- **Changed result:** Cut plate with sketch now takes an opening that crosses an edge of the plate, or of a hole in it, and cuts only the part on the
  plate, for outlines of lines and circular arcs. It was refused before. An opening right across gives two or more plates, all kept, with the same thickness,
  material, loads, supports, mesh sizes, named regions and result selections. A beam on the cut edge spans the notch; a line load or support on the edge stays where plate
  or beam is left. The line load that is lost in the opening is told in length and force: at the cut, in the model tree, and for the load cases, combinations, series and load patterns that are solved, with their factors, in every analysis, its saved result and its report.
  Refused by name: an opening that cuts nothing, covers the whole plate or touches an edge only in a point. A plate with a wet surface, mass or
  imperfection cannot be cut right across. A finer mesh zone round a whole plate that has got a notch is refused with the reason;
  a size for the plate itself works. `NeutralTrimHole` refuses a hole that reaches over a slanted edge. Openings inside the plate are as before.
- Pins: ANYgeometry 3193ff48 (#185 to #193; the changed results below are from #185 to #189) and ANYmesher 993cd4a5 (#67 to #69). Besides the openings over an edge they bring **changed results**:
  - A cone that ends in a point, stored from its rim to its point, could lose its tips without a message when a plate cut it, or was refused. It is now cut right;
    cuts less than about 1 cm below the point may be refused. A plate that passes a few nanometres from the point now cuts it or is refused.
    The plate area that the intersections use for such a cone with one face was 0 and is now right.
  - A cone with one face, or a wall of a pipe or closed extrusion with only one rim, was **meshed as a flat disc** without a message. It is now refused by name: divide
    it into panels. A four-sided plate that bulges by more than 0.5 % of its size between its sides, such as a round piece cut out of a pipe wall, was filled too flat.
    Automatic now meshes it on its surface; the strategy Mapped refuses it.
  - Where a plate ends in or passes through a NURBS shell, the mesher can use one common limit for the distance from the surface. It refuses such a model when two plates
    without a common line are closer than twice that limit. Many of these models are still refused before that, when their joints are prepared.
  - Where the sizes along the edges of plates cut by other plates cannot be balanced with the usual growth of 1.5, 2.0 is tried before the model is refused.
    A growth that you have chosen yourself is kept.
  - Some meshes that stopped with an error, or were refused with "final boundary changed", are now made.
  - Measure: the distance between points, straight lines, arcs and flat plates bounded by those is now calculated, in nearly all cases exactly. It was the smallest distance between samples, which could be far
    off: a point on a 4 x 3 m plate could measure 1.1 m instead of 0. Other distances are approximate, as before, and some that cannot be measured are refused.
  - `NeutralTrimHole` refuses a round hole that crosses a straight edge also where it crosses it by little. A feature that copies an edge from a cut through a pipe works.
  - Curved panels with slanted ends, such as at a mitre, have a name of their own in ANYgeometry. The panel check takes those without stiffeners, see above.
- A refusal of the mesher that names a face in its text now also names the plate of the project and its groups, if a deletion has made the numbers differ.
  In a mesh made by several processes the number can count within one separate part of the model; the message then says so.
- A beam whose middle is on the tip of a cone plate, with an automatic offset and a web direction, could be refused with "degenerate normal" on some computers,
  depending on rounding. It now always gets the offset that it got on the others.
- **Panels after a deletion:** when a plate, a line or a member had been deleted, the panel check refused the whole model ("the mesh job
  numbered the plates anew"), and the Panels view could show plates with the numbers and thicknesses of others. Both now use the
  numbers of the project. Models without gaps in their numbers give the same as before.
- **Panel buckling of curved plates:** a panel on a cylinder with two sides along the axis and two arcs across it is now checked, with either
  method, as a flat panel of the same length and arc width. All 240 panels of the leg example get a result. The stresses follow the
  surface, and the pressure is that towards the axis minus what the ring force carries. The usage factor of DNV-RP-C202 is shown for
  information only. Curved plates without stiffeners have a warning where the method can be too optimistic or the plate ends at the edge of
  the panel. Other curved plates stay refused, and results of flat panels do not change, with two exceptions:
  a pressure that cannot be read any more refuses only the panels that it can concern, not all. A stiffener whose web stands on the other side of
  the plate past a girder is calculated as one that ends there, on flat plates too. This needs the ANYgeometry and ANYbuckling with
  curved panels; with older ones these panels are refused as before.
- The pinned ANYbuckling is 85c41b58 and the pinned ANYgeometry (above) has the changes up to 0febbc00, for the curved panels above. ANYgeometry has corrections with it that
  **can change the joints, and so the mesh and the results, of some models:** plates that touch a cylinder or cone along a short arc
  are now joined, where they could be left loose without a message, and some such contacts are refused with a reason; the ends of some intersection curves on
  cylinders and extruded walls, which could be far off, are now on both surfaces, and joints that were refused only for that are made. The strict
  geometry check can approve more models with NURBS shells, and finds a shell that cuts through itself where it meets a plate. ANYbuckling warns when RP-C201
  can be too optimistic for a curved plate without stiffeners.
- ANYgeometry ee08f4c8. **Faster, same results:** after a small change of a model with curved plates cut from one cylinder, cone or
  extruded wall, the intersections of neighbouring plates are no longer calculated again, except of rectangular plates of one cylinder that meet
  along a side and are on no common sheet. The panels along a curved girder are found without measuring every arc of it. On the leg example, with 240 plates, the background calculation after a new beam takes 3 s instead of 63 s.
  The first calculation there still takes over a minute. **Changed results** from the same ANYgeometry update: a cylinder or cone plate whose outline goes past its stored surface, as in SAT imports, now gets the crossings
  that were missed without a message, or is refused by name; a beam on a flat plate that goes on past its stored axes gets the right place on that plate. Several
  separate flat plates can now be cut against one NURBS shell, and plates against a NURBS shell are calculated faster.
- Ordinary linear static solves, of one or several load cases, now warn when the mesh between stiffeners or other plates is too coarse for
  the local plate bending stress under pressure. The shorter span between two supporting lines needs 16 3-/4-node, 8 six-node or 6
  eight-node elements, and any span four, or two eight-node ones; of two spans within 10 % of each other both need the full number; two
  triangles that form a quadrilateral count as one. There is one message per result, about the place with the smallest share of the elements
  it needs, naming the first load case with pressure there where there are several. It is shown in the progress log, the Results panel and,
  for a single load case, automation, and saved in the result. The mesh is looked at after the solve, with the loads as they are then: no
  result number changes, and nothing is blocked. The panel buckling check does not depend on it. A supporting line is a stiffener along the
  element sides, also with an element size of its own, or a place where at least three plates meet, two of them at an angle of 30 degrees or
  more. Where the shorter span cannot be told, only the four (two) are asked for. The check says nothing about plating between other lines,
  such as supports (also a single panel clamped at its edges), free edges or a fold between two plates, nor about elements at supports,
  connections, welds between separate meshes or built-in imperfections, on curved faces, warped or strongly distorted ones, unpaired
  triangles, where a row of elements bends more than 10 degrees, or where a beam lies across the elements and in the strips beside it.
  Elements are counted: very uneven sizes between two lines are not noticed. Wave-following and prescribed OrcaWave pressure is not seen,
  also where it cancels other pressure; a batch with a load tolerance is looked at with the loads that were asked for. Streamed and prepared
  solves, inertia relief, buckling, nonlinear solves and imported decks are not checked.
- Intersections view: which lines are dashed and which points are crosses now comes from ANYgeometry, which marks what it calculated for display
  only, instead of from the names of the plates concerned. An exact line stays solid if its two plates are refused for another place. No model is
  known where the drawing changes with the pinned ANYgeometry. With an older one, which does not mark them, every line and point that can be
  approximate is drawn as such, also some exact ones.
- New example, File > Examples > Tripod leg section: an idealised straight middle part of one tripod leg, 12 m in diameter and 20 m long,
  without joints, with 48 longitudinal stiffeners and ring girders at 4 m, all as beam elements inside the skin. Its 240 curved panels are
  4 m by 0.785 m. The loads are water pressure from outside and 100 MN axial compression, for illustration only.
- Fixed (wrong answer): a beam on a curved or twisted plate, with a section that gives no web direction, now takes the direction square to the plate
  where the beam is, turned as far as needed to be square to the straight line between the ends of the beam. Before, it took the
  direction in the middle of the plate's surface. For a plate cut from a whole cylinder that place can be on the other side of the
  cylinder, so that webs pointed sideways or outwards: in the picture, the mesh offset, the stiffness and the results. A curved beam
  inside a curved plate often did not find its plate, which was looked for at the middle of the straight line between the ends of the
  beam. **Results change** for such models; mesh and solve them again.
  A saved mesh with other offsets than the corrected ones is out of date and is not solved, also when the model is unchanged. Sections with
  a web direction, and straight beams on flat plates, give the same as before. On a plate with an inward corner or curved edges all beams
  are on the same side, also where the coordinates of the plate fold back between its edges; a fold of a freely curved (NURBS)
  surface is not looked for. On a strongly folded plate where the side is not clear, a section without a web direction is refused at
  the edge of the plate; another line on it takes the direction in its middle.
  The same can happen on a plate with two opposite spline edges that both stand still at half their length (three control points in one
  place): its middle has no certain direction, so that the side can also be the other one there.
  A beam along a sharp bend within one plate follows one of the two sides of the bend. This direction needs an
  ANYgeometry with `oriented_normals` (75bccb3 or later); with an older one it is refused with a message that says so, and a mesh without
  recorded beam offsets (saved before 2026-11-25) counts as out of date if an offset depends on such a direction.
  A curved beam that is not the edge of a plate
  still takes the plate at the middle of the straight line between its ends, if that plate holds one of 22 points tried along the beam. If
  not, as around an opening or where another plate crosses there, it now takes the plate that it follows at its own middle, if any. A line
  inside a freely curved (NURBS) plate still needs a web direction. Where the normal at the edge of a curved plate cannot be calculated,
  as at the tip of a cone, a section without a web direction is now refused; a line on the plate that is not its edge takes the
  direction in the middle of the plate's surface there. A line still has one direction, so divide a ring into short
  lines.
- Pin ANYmesher 7dc6a45 (ANYmesher #64, #65). **Some models that Automatic refused now get a mesh**, for instance a 1.8 m pipe through two
  plate walls each way, or a 4 m pipe with a wall each way and a deck through it, both at 0.25 m. When every method refuses, and one of the
  refused meshes misses the limits only because a few neighbouring elements differ too much in size, Automatic can try to move a few of
  its free points along their own plate or pipe (linear meshes of mostly quadrilaterals). If that does not help, the model is refused as
  before. The limits are unchanged, and a model that already got a mesh keeps it.
  **A project can be meshed again after such a repair**, and after other junction and quality repairs: this was refused because the
  records of the new mesh could not be given permanent numbers. Numbers are still never reused.
  A mesh generated by an earlier version opens as before, but needs one full rebuild before a local update, as after every change of the
  ANYfem, ANYmesher or ANYgeometry version. The rebuilt mesh gets new permanent numbers. Which models can be updated locally is unchanged.
  The last record of an inspection-only mesh lists the refused triangles it knows under the numbers of that mesh.
- Fixed (wrong display): the view of a refused mesh could colour sound elements as refused. It also used the element numbers of rejected
  attempts, which can belong to other meshes. Now only elements listed for the mesh
  shown are coloured. A refused mesh made before the ANYmesher 7dc6a45 pin above keeps its old colours, because its record does not tell
  the numbers apart; generate it again to get the right ones. No mesh changes.
- Panels view: a flat rectangular field with rectangular openings (sharp or rounded corners, with or without flat bars) is now divided
  into the rectangles around the openings, instead of being one panel that is refused with "an opening". The edges of an opening are
  extended along the stiffeners, or else along the longer side of the field. Each new panel shows its own size, sides and reasons, and can
  be clicked. They are all refused, as "beside an opening": there is no rule for checking them yet. A free edge of the
  opening is named as well, on any side. A beam that lies along the side of a panel does not end inside it. In the 15 m barge, the 6 bulkhead
  fields with an opening become 24 panels, which gives 272 panels instead of 254; 248 are ready, as before. A field with round, oblique
  or other openings stays one panel, and now says why it is not divided.
- Fixed (wrong answer): a panel could be ready for a check although a beam without a section lies on its side, when that beam has an edge
  of the model of its own there, beside the edge of the plate with another beam on it, or when another plate stands on the same line. Such
  a panel is unclear. The side of a panel names all beams there, also those along another plate.
- Panels view: a point where both a beam and a plate touch a panel is named for both. A line beside a field with an opening is drawn once.
- Fixed: pointing at a panel beside a seam that differs between its two plates gave an error instead of the description.
- ANYfem no longer crashes at startup when the saved window layout is from before the View toolbar was added (seen with a
  maximized window). Such a layout is not restored: panels and toolbars start in their default places once, and the window keeps
  its saved size.
- Panels view: a free short side of a rectangular plate panel, as where a model is cut, now counts as the end of the panel, so such a panel
  can be ready for a check. A free long side, any free side of a square and a free edge of an opening are still refused. In the 15 m
  barge, 248 of 254 panels are ready instead of 208; the other 6 have an opening. In the 60 m barge all 768 are, instead of 766.
- The lines of the Intersections view are saved with the project and shown at once when it is opened again, until the calculation has
  confirmed or replaced them. They are for display only, and only for the model state they were saved with.
- The crossings are calculated in the background in every view, about two seconds after the last change of the model, so that the
  Intersections and Panels views are usually ready when they are chosen. A mesh or solve job stops such a calculation and goes first.
  Clear Calculate automatically in Visualization > Intersections view to switch this off.
- Panels view in Model, before meshing: the plate panels between the lines where plates and beams meet a plate, coloured by whether a
  check of a simple rectangular panel could use them (ready, refused or unclear). Click a panel for its size, sides and reasons. The
  panels come from the calculation of the Intersections view and follow its switch and button. No buckling is calculated.
- Pin ANYmesher 44c8a87 (ANYmesher #63). A model that Automatic refuses because the repair of the triangles failed ("bounded
  qualified-S3 repair did not satisfy the admission contract") is usually refused sooner: the direction of every plate element is then
  not checked first. In the models tried, pipes and cones cut by plates gained most: 25 s instead of 269 s, 41 s instead of 512 s, 103 s
  instead of 699 s and 129 s instead of 341 s (each run once with each version, on a busy PC). Quad-first still makes that check, and so
  does Automatic with refined panels where the refusal decides whether it tries again. Where the check is left out and a plate element
  also has a direction that cannot be determined, the refusal names the triangle repair and not that element. In 39 model setups
  compared, the 12 that give a mesh give the same mesh, and the 27 that are refused are refused for the same reason.
- Pin ANYgeometry 75bccb3 (ANYgeometry #161-#164). Contacts that were missed without a message are now found, so that **some models get
  new contacts, and some that were meshed before are now refused** with a message: a flat plate that crosses a cone through or near its axis,
  a beam that ends on the wall of a pipe or cone, and a plate, shell or beam that crosses a freely curved plate in its bulge, away from its
  edges, or a cone between its rim and its apex. Such a refusal can also come where the parts are very close without touching.
  Points on trimmed pipes and cones are found faster, with the same results.
- Pin ANYgeometry 9a0c228 (ANYgeometry #156-#160). The Panels view now takes the fields of the plates, and their division around openings,
  from ANYgeometry instead of code of its own. Some answers change in ANYgeometry: flat plates in one plane that share only a part of an
  edge are connected along all of it, also in turned models, where a part of the joint could be missing without a message; a hole of a
  flat plate that is cut by a NURBS plate goes to the right piece; and a NURBS plate with beams on its edges can be prepared.
  In the three barges and the floating tripod the Intersections view is identical, and so are the panels, but for those with openings and
  for 240 joints between curved plates of the tripod, which are straight within the tolerance and are now drawn once instead of twice.
- Pin ANYgeometry 791d282 (ANYgeometry #155). The Intersections view now also draws where a warped four-point plate crosses a flat plate
  or a straight beam, and where a NURBS plate crosses a flat plate; before, such a pair was only named as not calculated. These lines
  and points are approximate and can be incomplete. Such a line is dashed and such a point is a small cross (a very short line has both), and the legend names the pairs
  that may meet, also when nothing was found (the first three, and how many more). A crossing that cannot be decided is still listed as not calculated and outlined in orange. In the
  Panels view a flat plate with an approximate crossing is unclear, never ready.
  Lines saved with a project by an earlier version are shown until they are calculated again; an earlier version does not read the lines
  that this one saves, and shows shared edges until they are calculated there. Meshing is unchanged: it does not use
  these lines, and a model that was refused is still refused.
- Pin ANYgeometry f776494 (ANYgeometry #150-#154). The final check of the mesh of a curved free-form (NURBS) plate is faster. Two
  complete mesh jobs on 12 x 6 m panels, with Quad-first on a busy PC: 31 s instead of 256 s (5 x 4 control points, 1 m elements) and
  5-6 s instead of 26-27 s (4 x 4 control points, 3 m elements). In 29 model setups compared, the 10 that give a mesh, the barges and
  the floating tripod among them, give the same mesh, and the 19 that are refused are refused with the same text.
  **Measure (Inspect menu) gives other areas and centroids for many plates**: of the plate as it is trimmed, with holes taken out.
  Before, a trim could be ignored: the plates of some half pipes measured 2-3 times too much, and a tripod plate of 372.8 m2 measured 1.
  Of 1195 plates compared, 249 change by more than 1 %. A plate whose area cannot be determined is refused. Meshing and solving in ANYfem
  do not use these values. A script that selects or sorts faces by area with the automation of ANYgeometry or ANYmesher does, and may
  now get other faces.
  Finding the crossings of one flat plate with one NURBS shell is no longer refused because of the size of the model. In the nine
  setups tried where the plate ends inside the shell, the mesh is still refused, now after 20-150 s instead of about 1 s.
  After an edit, unchanged crossings on cones and extruded faces are reused as well. The first calculation of a model after the update is
  a full one. Lines of the Intersections view saved with a project by an earlier version are shown until they are calculated again; with
  automatic calculation off, press Calculate now. The meshes of saved projects stay valid (353 project files compared), except where a
  script gave the quadric of a cut curve in whole numbers: such a model has to be meshed, and its saved lines calculated, again.
- Pin ANYmesher 64f9b57 (ANYmesher #60-#62). In a model with a curved free-form (NURBS or extruded) face, every mesh job now generates
  the mesh with its own cancel signal instead of a progress callback; before, only linear Automatic without beams did. Quad-first, and
  Native with frontal point placement, are then 5-10 times faster on such a face up to the final check of the mesh, which takes as
  long as before; a stretched panel that was refused may now be meshed. **The meshes of free-form faces change** (a 12 x 6 m panel
  with 5 x 4 control points from 128 to 132 nodes) and are now those a script gets without a cancel button.
  A recovery policy with a time limit, and jobs that take the parallel route (no recovery policy), keep the callback and its speed;
  so do Quad-first and Native in a model whose only splines are edges of flat plates. While the mesh is generated with the signal, the
  status stays at "generating mesh elements"; a job cancelled then still ends as cancelled.
  A free-form plate with a beam on it is still refused after meshing ("no current authenticated immediate source/clone lineage").
- Pin ANYmesher e779d9f (ANYmesher #49-#59). Quad-first and triangle meshes are made faster; nodes, elements and reports are unchanged.
- Pin ANYgeometry 81512e2 (ANYgeometry #137-#149). The material area of uncut pipe and cone faces is found faster. Some answers change:
  a curve that ends on or within tolerance of a side of a flat plate, and a spline that ends on, touches or follows a pipe, now has its
  contact found where it was missed before; a curve too close to the tolerance to decide is refused. Faces with a loop across the seam
  of a full-turn pipe and faces with a very narrow part are answered instead of refused.
  A contact beside a flat plate now gives its distance to the plate's material, not to its plane. Connecting a plate to a member that
  meets it only within tolerance no longer stops with a `ValueError`, and a loose attachment of a member is no longer hidden.
  A flat plate now ends at its round sides for a beam or edge that meets it, not at 16 chords per side: a member that ends or passes
  just inside a round hole (up to 0.5 % of the radius) is no longer found to touch the plate, and one as close to a round outer side
  is now found. Meshing pipes that are cut by plates is faster.
- The plate and beam crossings of a model are found once and shared by its meshes and the Intersections view, until the geometry
  changes. A second mesh of the floating tripod is prepared in 14 s instead of 245 s (CPU), a second mesh job of the large barge takes
  11 s instead of 15 s; meshes are unchanged. ANYgeometry checks a saved result before it is used, and otherwise the crossings are
  calculated as before. The Intersections view can calculate automatically (as before) or only when asked: see Calculate automatically
  and Calculate now in Visualization > Intersections view. A line setting changed before a colour mode was chosen is now saved. A
  mesh record says in its execution summary whether they were `calculated` or `reused`.
- After an edit, the Intersections view and the next mesh calculate little more than the crossings that the edit can change. After adding one
  small plate, finding the crossings of the floating tripod takes 5 s instead of 230 s (CPU), and the view of the 60 m barge 2.6 s
  instead of 9.4 s. Lines and meshes are those of a full calculation. A mesh record then says
  `calculated (n of m steps reused)`. After deleting a plate made early in the model nearly everything is calculated once more.
- Intersections view: one plate that cannot be calculated no longer hides all other crossings. The view shows every crossing that can
  be found, outlines the plates concerned in orange and names them, for example two plates that overlap in one plane. Meshing refuses such
  a model as before.
- The crossings appear sooner after an edit: a worker process waits ready for the next one (about 250 MB; given up after ten minutes and
  while a mesh, solve or submodel job runs, and not used with manual calculation), and a calculation that an edit stops hands on what
  it had found. On the large barge the lines follow an edit after about 1.6 s instead of 4.6 s.
- A project or example that is opened again finds its crossings sooner, for the Intersections view and for meshing: the steps of the
  calculation are kept on the computer (about 300 MB at most, in the user cache folder; `ANYFEM_CACHE_DIR` names another place). The large
  barge takes 0.7 s instead of 4.0 s and the 60 m barge 2.5 s instead of 9.7 s (CPU). Lines and meshes are unchanged; a mesh record then
  says `calculated (n of m steps reused)`, also for the first mesh after opening.
- The first intersection calculation of a large model with pipes uses up to four processor cores (at most a quarter of the computer's, at low
  priority): the lines of the floating tripod take about 100 s instead of more than four minutes. Models whose crossings take only
  some seconds, such as our barges of flat plates, stay with one process. Lines are unchanged.
- Fixed: the Intersections view of a plate that crosses a NURBS plate could show no line and still call the result complete. It
  now names the two plates and outlines them in orange, and the finished steps of a model that cannot be planned are kept as well.
- Editing is faster while the Drawings panel is out of sight: its thickness sides are resolved when the panel is shown, not at every edit.
  One edit of the large barge takes about 0.9 s instead of 3.5 s.
- Geometry cleaner: when the model changes during a diagnosis, the message about it is no longer overwritten by the running clock.
- Modal analysis and attaching imported results work when a load series is named `default`. Before, they were refused with
  "'default' is a load series definition". Neither uses the loads. Projects with an ordinary `default` case are unaffected.
- Long structural preparations use planner threads by themselves. The ordinary planner starts as before; if it is still planning after 10 seconds and the free-threaded Python is installed (`runtime-314t` beside the application, or `ANYGEOMETRY_THREAD_RUNTIME`), a second planner with up to 4 threads starts beside it, the first plan ready is used and the other planner is stopped. The result is the same. Without that Python, on fewer than 8 logical processors and outside Windows nothing changes. `ANYFEM_THREAD_ROUTE=0` switches it off, `ANYFEM_THREAD_ROUTE=1` plans with threads from the start as before, `ANYFEM_THREAD_LATE_START` sets the delay in seconds.
- Floating wave loads: the restoring-force check uses the relative waterline actually reached during the prepared time interval,
  with a certified error bound, instead of the sum of all wave amplitudes. Some cases that were refused are now accepted, and the
  accepted ones are valid only inside that interval: evaluating the load at any other time is refused. The summary shows the reached
  minimum and maximum and their times; the amplitude sum is shown for information only.
- Floating load cases and records saved before this change must be revalidated before Apply or Solve. Choose "Revalidate saved
  response (no BEM)" in the wave-load dialog; the hydrodynamic source is not solved again. Newly prepared histories get new identities
  because they carry their interval; the loads of ordinary hulls are bit-identical.
- Floating wave loads: Inspect, the pressure view and the floating transient window work when a load series is named `default`. Before,
  they were refused with "'default' is a load series definition".
- Optional floating source settings `source_profile` (refined or faceted quad hull source) and `direct_lid_profile` (internal lid). They
  are used only when set; ordinary settings keep the standard source. With them, the source and the clearance check follow
  every corner of a plate whose edge is divided by a neighbouring plate. Needs ANYfeSolver 2a1016f and ANYloads 1fad22f.
- Require ANYfeSolver 0.5.1 and pin fba5483. Its reaction recovery works for supports in a rotated coordinate system (solver commits between ANYfeSolver #114 and #118 raised an error there). The solver's constraint-force diagnostics give total support forces, including stiffener couplings that end on a support, for models without rotated supports and connections; for others they say that they are unavailable. The inertia-relief mechanism check confirms a pass with a second search, so a model with a hidden extra zero-stiffness mode is now refused. Large shell and beam-shell models solve faster.
- Intersections view in Model and Mesh: a wireframe of plate edges, other plates inside a plate and beams inside a plate, each with its own thickness slider and colour under Visualization.
- Faster result display. Barge example, median of 3 interleaved runs before and after: first contour 1177 -> 504 ms, component
  switch 476-726 -> 40-46 ms (longest GUI stall 123-202 -> 10-31 ms), frame step 572-640 -> 158-177 ms once stepping (first step
  369 ms), loading stresses for fatigue 672 -> 591 ms and shell stresses of all elements 1402 -> 136 ms. Opening a project,
  opening the fatigue window and the fatigue calculation itself take as long as before. Complete drawings are unchanged.
  Changed on a component switch: software colours in engineering units and the colour of elements without a value are now those of
  a complete drawing (values differ by at most one shade); Show all after a switch shows the current component, not the previous
  one; a saved result too large for the quick switch is drawn anew instead of refused. A redraw that fails midway clears the view
  instead of leaving two contours. Pin ANYpostFE 23000b3 (ANYpostFE #3) and ANYfatigue b14ea16 (ANYfatigue #7); both also
  include their new MCP provider.
- ANYfem can be used by any LLM through MCP: `anyfem.automation` registers the domain `fem` for the `anyxmcp` host (entry point group `anyxmcp.providers`; no new dependency). It covers projects, about 60 modelling commands, undo, checks, meshing, solving, results, saving and the report. Nothing changes for the GUI or for scripts.
- Pin ANYmesher 793e946 (ANYmesher #48) for faster mesh quality checks, mapped connectivity and local repair.
- Pin ANYgeometry 8fcff98. The optional planning threads no longer fail now and then (4 of 105 starts with eight threads, now 0 of 140), and the tripod joint whose inclined tube comes first is meshed instead of refused. A member or edge that touches a plate, cylinder or cone within tolerance is found where it could be missed; see the ANYgeometry changelog. The example barge sections give identical geometry and meshes.
- Pin ANYgeometry b3c6b17 for planar spline boundaries and the sector60 support and seam proofs from ANYgeometry #84. Sampling angular pipe intersections very close to a fold endpoint remains unreliable.
- The solve build creates all shells in one batch with `anyfesolver.create_shell_elements` (ANYfeSolver#110, its stated guard limits apply); pin ANYfeSolver bbd9e1f. A solver without the function builds them one at a time, as before. The model is unchanged: on the floating tripod (63,309 Q4 and 972 S3) the shell build took 3.42 s instead of 6.57 s (median of 7, unprofiled), with the same element digest. A refused build reports the same error and leaves the same shells as before.
- ANYfem now requires Python 3.14 or newer; CI, compatibility, Qt and release jobs run on 3.14 only (the free-threaded 3.14t jobs stay; the thread-route jobs and the NumPy canary take the new ANYgeometry pin, the N2c identity job keeps its frozen one).
- Pin ANYfeSolver 103aa92 and ANYmesh 2de5425 (3.14-only; no other change), ANY3dView 9f88d1a (3.14-only, plus ANY3dView #5-#8: ecosystem rename, fixed-step wheel zoom, faster rectangle/lasso selection, viewer CI fixes) and ANYgeometry 82b8e1b (3.14-only, plus ANYgeometry #66, #67, #68: a certified corner witness for an otherwise undecidable cylinder fold contact, and a refusal of batch/pairwise face stations clipped outside an ordinary face).
- Pin ANYfeSolver 4e50aaf (inertia-relief mechanism check with a budgeted sparse route; the optional pypardiso extra makes it fast on large models). The floating tripod example now carries one illustrative 1 kPa upward traction on the arm 1 heave plate and one linear static inertia-relief analysis (selected in the Solve panel on opening). New optional extra `pardiso` (pypardiso>=0.4; it depends on the Intel MKL runtime, which has its own licence terms and is not bundled). Not a floating equilibrium or design load case.
- Pin ANYmesh 12c318d (ANYmesh #33, #34, #35, #36, #37). Changed results (owner decisions 2026-12-04): on the adaptive quad-first route with a uniform size, when every meshed face is quad-first and no beam edges or members are selected, cylinder strips with oblique trims share axial ring positions, so node numbering and mesh hashes of such models change (the tripod example meshes differently; no element-count figure is claimed here). Mapped-face seeding proven infeasible now refuses as `SeedingInfeasible`; eligible non-strict native requests retry once with planar faces released, and eligible non-strict linear Automatic requests try quad-first. Inspection-only meshes are checked against the requested quality policy. The planar parameter-chart fallback is skipped when it would subdivide the boundary. Limits are in the ANYmesh CHANGELOG.
- Pin ANYmesh 7539043 (ANYmesh #30). Native meshing no longer fails with "native point location did not converge" or
  "left the super-triangle" on almost collinear stations: the compiled in-circle and orientation filters bound
  roundoff before cancellation. In the 928-case meshability matrix (ANYmesh 7539043 code against a3a4378) no OK case became non-OK, and the 603 cases OK
  before and after have identical mesh and solve digests. New typed refusal (owner 2026-12-02): the native predicates
  and triangulator raise `CoordinateRangeError` for finite `|x| > 2**200` or `0 < |x| < 2**-200`; zero stays allowed.
- Pin ANYgeometry 601baa9 (ANYgeometry #62, #63, #64). Exact pi, sin/cos and atan enclosures are reused between interval
  engines; meshes of both reference models are identical. Bench job 13 (2+2 runs, identical digests): tripod ring_split 102.1 -> 69.7 s,
  wall 696.3 -> 667.9 s; N2c essentially unchanged (wall 902.4 -> 900.9 s).
  The mesh identity and timings were measured on ab47744. 601baa9 adds the fix that lets qualified Windows installs plan
  intersections in parallel again (ab47744 declined it and fell back to serial) and display-lift test fixes.
- Pin ANYmesh e7262e5 (ANYmesh #29). Qualified-S3 preparation checks quad owner authority after repair: the pass
  before repair evaluates only the triangles' owner normals. Meshes and S3 records are bit-identical for library
  inputs; refusals keep type, message and element but a quad without owner authority is refused after the repair
  request instead of before it (contract P1b, owner 2026-11-28/29; caller hooks not defended). Bench job 12 (quiet
  bench PC, interleaved A/B, identical digests): tripod 603.6 -> 552.9 s (-8.4 %), N2c 798.8 -> 734.1 s (-8.1 %; the
  interleaved pair alone -11.8 %).
- Pin ANYmesh a3a4378 (ANYmesh #28). Generate mesh in the GUI now meshes the floating tripod with the panel defaults
  (method quad_first, size 0.5, method recovery on). Recovery used to put a native frontal recipe in front of the
  explicit quad_first request; on one 0.319 m x 19 m web strip it published zero-area triangles and the job failed
  after about 975 s. ANYmesh now attempts the explicit request first (speculatively; outcomes otherwise unchanged)
  and its frontal refinement refuses near-duplicate points. Tripod GUI route: 470.6 s, quad_first, qualified S3
  ADMITTED, mesh digest identical to the same settings without recovery. Method auto on the tripod still tries
  native frontal first and does not finish within 2 h (stretched-chart refinement; open, separate decision).
  New opt-in test `test_tripod_example_meshes_through_the_gui_route_with_method_recovery_on`
  (ANYFEM_RUN_TRIPOD_MESH=1, machine slot).

- The barge example stress scales are refitted to the CI pins (ANYfeSolver 3bb126075, ANYgeometry 3f1db903f,
  ANYmesh b16ac98d2), with the same method as before: the end moment is scaled so the recovered maximum |von Mises|
  over all elements of the linear run on the example's default mesh is 200 MPa. The shipped constants, fitted on
  ANYsolver 0.4.6 and an older mesh, had drifted to 141.545 MPa (5 m section) and 186.811 MPa (15 m barge).
  Changed results: `BARGE_LINEAR_STRESS_SCALE` 0.548295 to 0.774728 (+41.30 %), so the 5 m end couple goes from
  41.382 to 58.472 MN m and the 5 m example's displacements, stresses and reactions scale by 1.41298 (energies by
  its square, 1.9965) (peak 200.000 MPa on Q4 shell 302; the 700 mm mesh is
  now 846 nodes, 434 shells, 344 beams, where the first fit had a 4,348-node mesh governed by a beam);
  `BARGE_LARGE_STRESS_SCALE` 0.586822 to 0.628254 (+7.06 %), end couple 44.290 to 47.417 MN m (peak 200.000 MPa on
  beam 10381, a side girder near X = 12 m). The rigid-end 5 m variant now peaks at 192.2 MPa with 7.5 mm maximum
  displacement (line loads: 200.0 MPa, 26.0 mm). `floating_barge_seaway()` uses the 5 m couple, so its moment terms
  scale by 1.41298 too; its wave pressure is unchanged. The barge fatigue example keeps its frozen 41.382 MN m reference couple: its loads, bundled
  project and results are unchanged. New tests pin both calibrated peaks (relative tolerance 1e-6).
- Trimmed cylinder and cone faces are drawn from their trim (display tessellation N5). A face on an exact Cylinder or
  Cone support, without an explicit parameterization and with corners, used to be drawn as its support's whole
  parameter box; the floating tripod's skins (full-turn supports with a 7 m overrun) therefore stuck out past their
  ends. Such a face is now drawn from ANYgeometry's certified display mesh
  (`anygeometry.display_tessellation.face_display_mesh`); a typed refusal keeps the old route.
  Contract B (owner): the old route stays only for a face owned by a feature that writes its support as the face's box
  - any `generator.*` feature, `geometry.extrude` or `geometry.sketch.extrude` - AND structurally a box (four sides
  alternating straight and arc, corners (0, 1, 2, 3), no holes); decided without any numeric tolerance.
  One display angle of 22.5 degrees for the full and the interaction scene (owner). Where a skin meets a planar
  neighbour whose old route samples the same arc more finely, the drawn chords can differ by up to about 1.9 % of the
  radius (r (1 - cos 11.25 deg)).
  Changed results: the tripod's 18 skins (36-, 48- and 60-web variants); every face of the barge examples, the saved
  Drawing barge 60 m / Floating barge 15 m / Barge5Fatigue projects, generated cylinders and command-made extrusions is
  drawn bit-identically. A face made by calling `GeometryModel.extrude` directly (scripts) records no feature, so it has
  no provenance and is drawn from its trim: a quarter-turn arc extrusion goes from 64 quads to 8 triangles
  (tests/test_scene.py::test_curved_geometry_keeps_display_tessellation, count changed, setup unchanged).
  The skins are tessellated once per geometry refresh and shared (bound to geometry object, revision and angle) by the
  full and interaction scenes, the wet-surface overlay and result playback; a trimmed wet face's outline is its
  boundary, without the cross.
- Pins ANYgeometry 3f1db90 (ANYgeometry #55, #56, #59: display tessellation N1-N3; #57 cache census; #52 thread
  ident reuse; #53/#60/#61 release tooling). No intended result change for meshing or analysis.

- Pins ANYmesh b16ac98 (ANYmesh #24, #25, #26, #27), all stated as results unchanged: value-safe floating-point build
  options for the native extension (#24); a native port of the finite-hull triangulation fallback (#25); a
  ghost-vertex Delaunay seed that completes most incomplete super-triangle seeds before that fallback runs (#27); CI
  only (#26). Measured on the bench PC against ANYmesh a3458b0 (which already has #24, #26 and #27; ANYgeometry
  5f68177): the floating tripod example meshes 14.0 % faster (729.6 -> 627.7 s) and the N2c owner model 15.9 % faster
  (973.4 -> 818.9 s), with identical mesh digests.

- Pins ANYmesh e889e62 (ANYmesh #23): quad-first planar seeding's Python finite-hull triangulation fallback is faster,
  with results unchanged. Measured on the bench PC, the floating tripod example meshes 9.4 % faster (999.9 -> 906.4 s)
  and the N2c owner model 9.5 % faster (1260.1 -> 1140.9 s), with identical meshes.

- The bundled barge fatigue example is rebuilt once more so its mesh record carries the beam offsets it was generated
  with (#43). The example rebuilt in #41 had none, so its mesh record went stale after the first model edit. Now its
  record stays current (state "completed", not stale) after an edit that changes neither a mesh input nor a beam
  offset, such as adding an unused section. An edit that changes an offset or another mesh input still makes it
  stale. The workbench, as for any generated mesh, drops the loaded mesh after a model edit and asks for a mesh
  before the next solve. Undoing the edit restores it. The example generator records no regional baseline, so
  remeshing this bundle after an edit is Generate mesh (a full rebuild), not Update mesh. Results are
  unchanged from #41: same mesh, same saved fields and the same four governing damages.

- Pins ANYgeometry 5f68177 (ANYgeometry #51): the intersection arrangement no longer splits a transition skin/web contact
  curve where no other path meets it, so the floating tripod's 36- and 60-web variants no longer get a short artificial
  segment at the upper mitre of their transition web roots.
  The bundled 48-web tripod example meshes differently because its transition web roots are no longer split either:
  Q4 83,755 (unchanged), T3 2,535 to 2,553, qualified S3 still admitted.
- Saved shell surface directors are complete on mixed triangle/quad meshes (owner decision A, 2026-11-25). The
  solver reports `physical_director` for Q4 shells but not for the S3 triangle, so the result writer saved a partial
  `shell_surface_directors` table and ANYfatigue refused it ("the saved shell surface directors are incomplete"):
  fatigue on any mixed mesh failed. The writer now fills each shell without a solver director from its built element,
  `director_polarity * reference_normal` (the S3 element's own "top" side). Linear static, linear batch and transient
  results saved with requested global shell surface stresses now carry the table, a single static result included
  (before: batch and transient only, and only when some shell had a solver director); committed nonlinear histories
  do not, and ANYfatigue does not admit those. A shell with neither a solver director nor a valid reference
  normal is left out, and the table is written even when empty, so ANYfatigue refuses instead of guessing the side
  from the corner order. Changed behaviour: fatigue on legacy shell formulations (`legacy` Q4, `legacy-s3`), which
  used the corner order before, is now refused with "the saved shell surface directors are incomplete".
- The bundled barge fatigue example is regenerated with the foot-on-plate-surface offsets and the live 41.382 MN m
  couple, so it opens without stale marks. Same mesh size (6995 nodes, 8147 elements), same governing elements and
  frames. Governing Miner damage for the 25-year illustration, old to new: Port deck toe 75.406 to 76.307 (+1.2 %),
  Starboard deck toe 96.534 to 97.626 (+1.1 %), Port bulkhead toe 0.25469 to 0.30187 (+18.5 %), Starboard bulkhead toe
  0.0052119 to 0.0075067 (+44 %; small damages near the S-N knee magnify the stress-range change, Port bulkhead toe
  range 28.95 to 29.95 MPa, +3.4 %). The saved directors equal the corner-order normals on this mesh (none flipped), so
  these changes come from the model, not the directors. Maximum displacement -0.31 %. `examples/build_barge_fatigue.py`
  runs again: it passed a keyword `Project.generate_mesh` does not take, and it now resolves its output folder.

- Automatic stiffener offset: the profile foot now stands on the attached plate's surface, not on its mid-surface
  (owner decision 2026-11-24). With `offset_mode="automatic"` the neutral-axis offset is the profile centroid plus half
  the plate's thickness along the plate normal at the line, on the stiffener side. The plate is named by topology or a
  declaration only: a face that uses the line as an edge (the face that also sets the default web direction), else a
  `member_on_face` declaration with exact evidence, connect intent and the whole member range (lowest face ID if
  several). A free, undeclared line, or a plate without a section, gets nothing added; declare the attachment to get
  the surface offset. The side follows the web; a web in the plate's plane takes Front (+normal) or Back (-normal);
  with `rotation_deg` the half thickness still goes along the plate normal. A plate normal that cannot be evaluated at
  the line raises an error naming a manual or centerline offset; today that is a NURBS plate reached by a section-trim
  curve or by a declared interior line (ANYgeometry cannot yet locate a point on a NURBS face), where such models need
  a manual offset until ANYgeometry supports it. Manual and centerline offsets are unchanged. This changes results of every model
  with automatic offsets once its mesh is generated again, including saved projects and the examples; there is no switch
  for the old behaviour.
  Example: a T 250x8 + 100x12 on a 10 mm plate moves from 0.17413 m to 0.17913 m and a 5 m strip deflects 3.8 % less,
  now within 0.03 % of transformed-section theory. The 5 m barge example's computed end couple falls 0.18 %
  (41.456941 to 41.382418 MN m), and the barge fatigue example follows it: its reference couple and the magnitude of every
  nonzero end load fall 0.18 % (zero steps stay zero). A fatigue project rebuilt from the example generator therefore has 0.18 % lower nominal stress ranges from the load
  (about 0.54 % less damage at S-N slope 3, 0.90 % at slope 5), on top of the offset change itself; the bundled
  example project keeps its saved loads, mesh and results (41.457 MN m, mid-surface offsets); regenerating only its
  mesh applies the new offsets but keeps its saved 41.457 MN m loads.
  **Regenerate saved meshes.** A mesh carries the offsets it was generated with, and its model hash does not change
  with this rule, so a mesh saved before this change is still shown as current and solves with mid-surface offsets
  until it is regenerated. This applies to every saved project with automatic-offset stiffeners on a plate,
  including the bundled barge fatigue example. Detecting such meshes automatically is a separate follow-up.

- Meshes saved before the foot-on-plate-surface offset rule open as stale (owner decision B, 2026-11-25). The project
  file header now names the rule (`"beam_offset_rule": "foot_on_plate_surface"`), written only when the project defines
  a beam section, so documents without beams keep their exact bytes. A document that defines a beam section and does
  not name this rule opens, in the workbench, a headless `ProjectMeshSession`, `load_project` or a submodel parent, with
  every saved generated mesh marked stale: it is not adopted, not reused by Update mesh (which refuses and asks for a
  full rebuild), not admitted by `build_fe_model`, and a submodel source or run from it is refused or reported stale.
  Generating the mesh again clears it; saving without regenerating keeps the stale marks. Results solved on such a
  mesh normally show as stale in the workbench through its existing job check, which is not part of this guarantee.
  Imported meshes are unchanged.
  Limits (owner decisions B and B1): the check is by document, not by offset values, so it also marks meshes whose
  offsets did not change (for example explicit-only offsets, or a document saved by ANYfem between the offset change
  and this one). It follows the document link: the active published mesh of a numbered document and a mesh read from
  its saved artifact record. Not checked: identifying an untagged mesh copy (a decoded mesh dictionary, a worker
  transport, a read by bare URI string) by its content, which is refused only when its numbered document's active
  published mesh is stale; a direct call of a regional-update backend with a baseline and mesh supplied by the caller, and
  a hand-assembled `BuiltModel`. The workbench does not adopt a stale mesh, so it never hands one to a worker. Legacy
  pressure recovery on open still reads a stale mesh's shell cells, which do not depend on the beam offset rule.
  Opening a document costs one header check and one pass over its mesh records. The
  bundled barge fatigue example now opens with its mesh and results stale (they were made with mid-surface offsets);
  its fatigue assessment still opens from the saved result.

- A quad-first face refusal now names the working face, a location near the failing cell or lost segments, the
  source face(s) through the preparation lineage and their builder groups, for example
  `[quad-first face 794 near (-22.54, 29.57, -16); source face 302; groups: Arm 2 - heave plate]` (rendered at
  ANYfem's outer meshing boundaries only; `source_face_ids` and `builder_groups` on the error; groups read only at the
  revision the lineage came from). Pins ANYmesh bfad0c2, whose exact `orient2d` fallback lets the tripod's 0.7 m variant
  mesh (qualified S3 admitted); ordinary meshes are unchanged.

- Automatic meshing of a linear model with a curved face (any support other than `Plane`, including a geometrically flat
  `CoonsSurface`) reruns the request once as `quad_first` with the model's stored seam policy, but only when Automatic
  refuses with ANYmesh's exact global-seed element-limit refusal (`StructuredElementLimitExceeded`, same number and text).
  Everything that meshes today is unchanged; planar and quadratic models, explicit strategies and
  `MeshAutomationOptions(strict_method=True)` keep the refusal. The rerun takes quad_first's own layout default and only
  the remaining automation time budget, and is recorded in `hybrid_diagnostics['automatic_fallback']`. Pins ANYmesh
  fd0ea76.

- A model can select the owner's intersection seam policy itself: `NativeMeshSettings` parameter `seam_policy`
  (`baseline` or `ring_split`; `ring_split` is an attempt per face, the owner may decline an individual ring seam, and an
  explicit `ring_split` the owner resolves to another policy, for example under decision tracing, is refused once when
  each mesh or update request starts; a budget or diagnostic context that changes in the middle of a request is not
  checked, and ANYmesh's read-only overlap audit places no seams),
  carried to structural preparation on every route (in-process, thread-route child),
  the prepared-model cache and the mesh identity, and saved with the project. No environment variable is used; models
  without it, and old files, are unchanged. The floating tripod example selects `ring_split`, quad-first, 0.5 m, linear.

- Help → Loaded packages… lists the ANY* and key third-party packages loaded in the session with
  version, version source, the import path actually used (and its resolved target through
  `.ecosystem` junctions) and, for ANY* packages, the checkout HEAD commit. Version: a source checkout's static
  `pyproject.toml` version, else installed metadata that owns the loaded copy, else the module's
  `__version__`, else "unknown"; disagreeing sources are flagged (⚠). Collected on a worker thread
  when the dialog opens (GUI thread ~5-8 ms); nothing is imported. Copy to clipboard included.
  Installed metadata counts only for standard layouts (a wheel RECORD listing the loaded file, or an
  editable install whose absolute file: URL is the loaded copy's own project root); symlinked/junctioned
  or case-aliased paths, egg-info and zip-backed metadata,
  malformed RECORD rows (including non-canonical hashes), RECORD file names containing line breaks
  and nested projects are out of scope and shown as not owned.

- Menus: File now holds Import, Export and Examples submenus; the import, export, plate-drawing and
  example actions moved there unchanged (names, shortcuts, behaviour). The top-level Examples menu is gone.

- Use the ANYfeSolver 0.5 package for structural analyses.

- SAT import: two optional reader tolerances (vertex relocation, approximate curve), empty/off by default, recorded on the imported part; a refusal naming one points to its field. Requires ANYfileio 0.3.4.

- License: ANYfem source code moves to GNU GPL version 3 only (`GPL-3.0-only`)
  on 2026-10-27. Previously published releases retain their original licenses;
  narrative documentation remains CC BY 4.0 and dependencies retain their own terms.

- Larger barge example with detail. `floating_barge_large()` (Examples menu: "Floating barge
  section — 15 m with bulkhead openings…") is the barge at three times the length: 15 m, girders
  every 4 m (X = 0, 4, 8, 12), two transverse bulkheads (X = 5 and 10 m), each with three
  1.4 m × 1.1 m openings with 250 mm corner radii trimmed into the plate (on the 700 mm stiffener
  grid: Y = -3.4, 0.1, 3.6 m), a flat bar FB 120×10 along every opening edge (48 beams: straight
  sides and corner arcs, attached to their bulkhead like the stiffeners, standing off along +X) and
  vertical T150×6/75×8 stiffeners on every grid line of the bulkheads between the openings (6 per
  bulkhead, meeting the deck and bottom stiffeners). It is built by `floating_barge_section(...,
  length=, bulkheads=, girders=, openings=, opening_bar=, bulkhead_stiffener=, stress_scale=,
  target_size=)`, whose defaults still build the 5 m example unchanged. Its default mesh target is
  250 mm: at 700 mm the mesher picks 2 divisions per stiffener bay on this longer model (3 on the
  5 m one), so 250 mm keeps the 0.23 m elements (12 100 nodes, 8 916 shells, 3 112 beams; about
  2.1 min to mesh with the compiled mesher (2.4 min on the pure-Python fallback) and 40 s to solve). The end moment is calibrated to a 200 MPa peak (a side girder
  at X = 12 m) on that mesh; the opening flat bars peak near 158 MPa (at the rounded corners, where
  they follow the plate's edge strain) and the bulkhead plates near 50 MPa.

- Fast multi-load solves. `solve_linear_static_many` (Batch linear static) no longer
  solves every step of a long time history: the dominant step-to-step patterns of the steps'
  nodal forces (pressure per element lumped to its nodes, plus nodal loads) are found by singular
  value decomposition, one real load case per pattern is solved (one factorization, all solver
  guards kept) and every step is recombined from them. Accuracy is judged on displacements: two
  real steps are solved in full as a check, and the next tier of patterns is added, reusing what
  is solved, until they agree to max(10 * load_tolerance, 1e-8) of the largest step. `load_tolerance`
  (default 1e-6, `None` or 0 disables) is the first tier's cut-off. Few cases, gravity, follower
  pressure, prescribed non-zero motion, or compression that would not pay solve every case.
  `batch.info["load_compression"]` records what was done. On the 600-step barge seaway: 46 patterns
  in two calls; 185 s against 1933 s for all steps on ANYsolver 1a0ae901, 42 s against 142 s with
  its load-vector guards amortised per lease. Element centroids and
  normals of wet pressures are cached per mesh.

- Load series and load envelopes. `AddLoadSeries(name, duration, step)` (or explicit
  `times`) makes one load case that spans a time history; loads added to it are stored
  once and each derived step (`name_000` ...) evaluates them at its own time, so a
  600-step history is one definition, not 600 copies. Every load type takes an
  `envelope` (ANYloads): a start/stop window by load case number or by time, and a
  factor from an equation of `t`, `number`, `k`, `tau` and the case parameters, or from
  piecewise-linear `(time, factor)` points. Loads add. Series definitions are not
  solvable and say which steps to solve; loads cannot be added to a step; deleting a
  series deletes its steps; `SetLoadSeriesTimes` re-derives them. The model tree groups
  steps under their series (and copy-style `series` cases under the series name); the
  active case in the Loads task never defaults to a definition or template, which is what
  made a seaway "Linear static" fail with "unknown name 't'". Files with series or
  envelopes are format 11. `LinearBatchSolution.connection_history(name)` returns a
  connection's reference motion across the cases. `floating_barge_seaway()` now uses one
  series with two stored loads (wave pressure fading in, a rigid-end moment windowed
  10-50 s).

- Spring connections and a seaway barge example. `AddConnection(kind="spring",
  stiffness=..., tie="rigid"|"distributing")` ties the selection to an inner section
  point and joins the loaded reference point to it with six linear springs (six
  numbers, or translational and rotational); a component without stiffness carries
  no load, and `connection_motion` also returns the section point's motion. The
  spring is ANYfem's own `SpringConnectorElement` (no solver change; elastic, no mass,
  no stress). `floating_barge_seaway()` (and an Examples menu entry) builds the barge
  with a travelling wave on three wet surfaces and a time-varying moment on a rigid
  end connection: 600 load cases over 60 s at 0.1 s, solved as one batch.

- Add connections for moments and forces on several lines, points or plates. A
  `Connection` ties the selection to a reference point (the length-/area-weighted
  centroid by default, or the bounding-box centre, or an explicit point) and a
  `ConnectionLoad` in a load case applies a force and moment there. `rigid`
  (Nastran RBE2 / Abaqus kinematic coupling) moves the tied nodes as one rigid body;
  `distributing` (RBE3 / distributing coupling) spreads the load over them with
  tributary-length or -area weights and adds no stiffness. `dofs` selects the tied
  motions (full, translations, plane section about x/y/z, or a list). The reference
  point is a hidden solver node with chained affine constraint equations; unused
  reference DOFs are held, a load on one is refused, and a moment a distributing
  connection cannot carry (about the axis of a straight line) is refused rather than
  dropped. A rigid connection may not tie a DOF a support holds. New commands
  `AddConnection` and `AddConnectionLoad`, `solution.connection_motion(name)`, Qt
  Loads task forms, a Connections tree group and a viewport marker with spokes and
  load arrows. Barge example: `floating_barge_section("distributing" | "rigid")` and
  two Examples menu entries; the distributing version reproduces the two line loads
  exactly (200.000 MPa). Files using connections are format 10.

- Load definition and evaluation moved to the new ANYloads package (ANYfem now
  depends on `ANYloads>=0.1,<0.2`): the equation evaluator, trusted Python code
  and its per-user trust list, the CSV/Excel `PressureTable`, and the fluid-side
  sign. ANYfem keeps attaching them to wet surfaces, meshes, the project file and
  the viewport, through `PressureField`/`CaseContext` adapters. Nothing changes
  in project files. The trust list moved from ANYfem's config to ANYloads'
  (`ANYLOADS_TRUSTED_CODE_FILE`; `trusted_code.json` under the ANYloads user
  config directory), and `anyfem.model.expressions` remains as an alias.

- Define wet pressure by Python code or from a CSV/Excel table. Code is a
  `def pressure(case, x, y, z)` (optionally `t`, `name`, `parameters`) called per
  element, or once with numpy arrays (`code_vectorized`); it is only parsed when a
  project is opened, validated or drawn and runs only when its SHA-256 is in a
  per-user trust list outside the project (typing code into ANYfem trusts it; code
  from a file asks before a solve, and the Qt solve shows it first). A
  `PressureTable` reads `case, x, y, z, pressure` rows (CSV/TSV/text/.xlsx; case
  identifier by number, time with optional linear time interpolation, or name; or
  one map), maps them to element centres by nearest point or inverse-distance
  weighting with an optional maximum distance, converts units, and stores the
  file's path and SHA-256 so a changed file is refused.
  `Project.add_load_cases_from_table` makes one case per identifier. Load cases now
  have a stable `number` (series steps use step + 1). Qt: a code editor field,
  Add wet pressure table and Add load cases from table. Files using code or tables
  are format 9. Excel needs the optional `openpyxl` (extra `excel`).

- Add wet surfaces and fluid pressure. A plate marked as a `WetSurface` (with the
  side the fluid is on, or a point inside a closed hull) receives a `WetPressure`
  from a load case: a uniform value, an equation of the element centroid, the case
  time and named parameters (`rho * g * max(0, draft - z)`; a restricted, parsed
  vocabulary, never `eval`), or a direct mapping of pressures to plates or mesh
  elements. Pressure is sampled once per element at its centroid. Fail-closed:
  mapping to a dry plate or element, a plate on two wet surfaces, an unknown name
  or a non-finite value stops the build. `Project.add_load_case_series` creates
  one load case per time step from a template and/or builder for quasi-static
  sequences, each carrying its `time`, parameters, `series` and `step`; the cases
  are solved together by `solve_linear_static_many` with one factorization. The
  Qt Loads task gets Add wet surface, Add wet pressure and Add load case series.
  Persistence adds project format 9, written only when a project uses these
  features (other projects stay format 8; an older ANYfem refuses a format-9 file
  rather than dropping its loads). The batch workflow no longer needs a load case
  named "default", batch results are now marked stale when any solved case's
  loading changes (the old definition pointed at "default" and tracked nothing),
  and a result view shows the loads of the case it displays. Wet surfaces are
  listed in the model tree under "Wet surfaces", like Sets: each row shows its
  plates, selecting it highlights them, it can be hidden, edited, renamed in its
  record and deleted (undoably), and wet pressures appear under Loads. The
  viewport outlines every wet plate (with a cross, in blue, never pickable) and
  draws the active case's pressure as arrows pointing into the plate from the
  fluid side, longer where the pressure is higher and absent where it is zero, so
  a waterline is visible. With a mesh the arrows come from the solver's own
  per-element evaluation (a shared function, so the picture cannot disagree with
  the load); before meshing, plates are sampled on a 5 x 5 grid, and a mapping by
  element id waits for a mesh. It follows the Loads display toggle. Not yet done:
  a nodal (non-uniform within an element) pressure representation.

- Run solves and meshing in a separate worker process instead of a thread of the
  GUI process. The numerical code is largely Python, so a worker thread competes
  with Qt for the interpreter lock, and every GUI repaint (hundreds of lock
  hand-offs) is stretched by it. Measured on the floating barge example with the
  software viewer, one full repaint of the mesh view takes 1.4 s idle, 1.4 s while
  a CPU-bound Python process runs, and 92 s while a CPU-bound Python thread runs
  (a worst case: that loop never releases the lock); a camera-moving repaint takes
  0.04 s, 0.04 s and 1.7 s. In a real Capacity run in a thread only 14 % of the
  expected GUI timer ticks fired; with the worker process 98 % did, and pressing
  Generate mesh no longer blocks the first event-loop pass for about 10 s. The
  camera level-of-detail preview (separate change, docs/QT_CONVERSION.md) removes
  the other cost, the repaint itself; the two compound. Inputs cross as the
  existing immutable snapshot, the solver job gets its codec-cloned mesh, and a
  finished mesh returns through ANYmesher's public codec, as in a saved project;
  progress, structured payloads, error diagnostics and cancellation cross a pipe,
  and solver results are pickled (read-only mapping views and thread-local work
  buffers travel on a private pickler only; ANYfem's rule against copying such
  views elsewhere is unchanged). The worker runs at below-normal priority, exits if
  the application disappears or the project is replaced, and a crash in native
  solver code fails the job without taking the GUI down. The library defaults stay
  `thread` (`JobManager(executor="process")` / `MeshTaskManager(executor="process")`
  opt in; a job function must then be a module-level callable, otherwise the job
  fails with an explicit message rather than silently falling back); the Qt
  workbench opts in, and `ANYFEM_JOB_EXECUTOR=thread` runs jobs in-process for
  diagnosis. The Tk frontend is unchanged. Starting a job costs the worker's
  start-up (under two seconds on the barge example), small against a capacity
  run and noticeable on tiny solves. Remaining costs are not job management:
  stationary full-detail repaints in the software viewer, and the solver's
  production validation (preflight), which assembles the stiffness matrix with
  its element guards enabled and took 13 s of an 18 s Linear static run on the
  barge example (ANYsolver owns that).
- Add an optional standard beam-section library to the Sections task. "Browse
  section library..." opens ANYsection's catalogue (T-bars, angles, bulb flats as
  equivalent angles, flat bars), shows the section properties as ANYsolver resolves
  them, and loads the pick into the Add beam section form for review. Nothing is
  applied until the engineer chooses the material and applies, as one undoable
  command; sections are named `designation [series | standard]` because catalogue
  designations repeat. ANYsection is optional (`pip install ANYfem[sections]`): the
  button is disabled with an install hint when it is missing, and the launcher
  uses a sibling `ANYsection` checkout when one is present.
- Accept both the v1 and the v2 (ANYmesher 0.5 and later) qualified S3
  structural-preparation record when building a solver model. v2 adds the
  `quality_policy` and `quality_target` evidence; a record whose members do not
  match its declared schema, or an unknown schema, still stops the build with
  "malformed preparation record". Projects saved with v1 records stay readable.
- Allow quad-first (automatically recovered) application meshes in nonlinear
  static analyses. Linear static already accepted them; every other analysis
  still stops with "requires separate qualification", and that message now names
  both accepted analyses.

## 0.4.1 - 2026-09-17

- Present multi-entity generators as lightweight feature objects: generated
  plates are grouped into one selectable surface, and generated points and
  lines stay hidden until an explicit per-feature Explode action, while exact
  topology remains available to meshing and saved references. Consume
  ANYgeometry's public topology-role and exact feature-owner contract rather
  than maintaining a duplicate feature-kind policy in the UI.
- Qualify the latest-only application graph against ANYgeometry 0.4.3,
  ANYmesher 0.5.0, ANYfileio 0.3.2, and ANYsolver 0.4.6.
- Expose structured/hybrid planning budgets, solver numerics, resource limits,
  and analysis-specific controls in the GUI while preserving the legacy B3
  shell as the default and keeping B3-GE an explicit opt-in.
- Make mapped butterfly-hole decomposition replayable through ANYgeometry's
  public feature-registry extension contract, with atomic regeneration and
  exact materialization checksums.
- Correct adjacent independently extruded plate connectivity, source-to-work
  association remapping, and refinement-aware hybrid mesh generation.
- Keep mesh hashes deterministic while retaining detached-work provenance in
  saved artifacts.

## 0.4.0 - 2026-09-03

- Relicense source releases from 0.4.0 onward under MPL-2.0; earlier releases
  retain their original terms.
- License original narrative documentation under CC BY 4.0 and add a complete
  direct-dependency license inventory and third-party notices.
- Qualify the application against ANYmaterial 0.2, ANYgeometry 0.4.2,
  ANYmesher 0.4, ANYfileio 0.3.1, ANY3dView 0.5.5, ANYtk3D 0.5.5, and
  ANYsolver 0.4.2, including canonical qualified-Q4 plastic-state replay.
- Stabilize semantic mesh hashes against ANYmesher 0.4 runtime provenance and
  timing fields so identical remeshes and exact undo remain deterministic.
- Correct imported multi-point stress reduction and make CalculiX FRD
  round-trip assertions respect the format's fixed numeric precision.
- Add deterministic release checks for licensing metadata and built artifacts.
