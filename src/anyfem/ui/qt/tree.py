"""Qt model/view representation of project records and persistent entity references."""
from PySide6.QtCore import Qt, QTimer, QItemSelection, QItemSelectionModel
from .theme import overlay as _overlay
from PySide6.QtGui import QStandardItem, QStandardItemModel, QColor, QBrush
from PySide6.QtWidgets import QTreeView,QHeaderView,QMenu,QLineEdit,QVBoxLayout,QWidget,QPushButton
from anygeometry import feature_entity_owners,EntityRef
from ...presentation.tree import bounded_entity_ids, bounded_unowned_entity_ids
from ...presentation.points import displayed_geometry_point_ids
from ...opening_loads import lost_line_loads
from .geometry_actions import is_geometry_set,set_references
from ...presentation.sets import is_user_set,set_geometry_references


LOAD_CASE_CHILD_LIMIT=200  # steps listed under a series; the rest are summarised
SEARCH_DEBOUNCE_MS=150
RECORD_ROLE = Qt.ItemDataRole.UserRole
ATTRIBUTE_ROWS = {"supports", "masses", "load", "imperfections"}
LOAD_PANEL_ROWS = ATTRIBUTE_ROWS | {"wet_surfaces", "connections"}
MESH_SIZE_ROWS = {"mesh_size_properties", "mesh_size_new"}


def _record_row(attribute, record, key=None, *, stale=False):
    if key is None:
        key = record.id
    state = getattr(record, "status", "")
    status = str(getattr(state, "value", state))
    if stale:
        status += " (stale)"
    return key, str(getattr(record, "name", key)), status, (attribute, key)


def _sync_children(parent, rows):
    """Keep unchanged Qt items, including their expansion and selection."""
    if parent.rowCount() == len(rows) and all(
        (child := parent.child(i)).text() == text and child.data(RECORD_ROLE) == data
        for i, (text, data) in enumerate(rows)
    ):
        return
    children = []
    for text, data in rows:
        child = QStandardItem(text)
        child.setEditable(False)
        child.setData(data, RECORD_ROLE)
        children.append(child)
    parent.removeRows(0, parent.rowCount())
    if children:
        parent.appendRows(children)


class QtModelTree(QTreeView):
    def __init__(self, app):
        super().__init__(app)
        self.app=app
        self.project=app.project
        self.exploded_feature_ids=frozenset()
        self.query=""
        self._pending_query=None
        self._search_timer=QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(self._apply_pending_search)
        self._model=QStandardItemModel()
        self._model.setHorizontalHeaderLabels(["Model", "State"])
        self.setModel(self._model)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0,QHeaderView.Stretch)
        self.header().setSectionResizeMode(1,QHeaderView.ResizeToContents)
        self.setUniformRowHeights(True);self.setAnimated(False)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setVerticalScrollMode(QTreeView.ScrollPerPixel)
        scrollbar=self.verticalScrollBar()
        scrollbar.setAccessibleName('Model tree vertical scrollbar')
        scrollbar.setObjectName('ModelTreeScrollBar')
        scrollbar.setMinimumWidth(16)
        self.setSelectionMode(self.SelectionMode.ExtendedSelection)
        self.setSelectionBehavior(self.SelectionBehavior.SelectRows)
        self.selectionModel().selectionChanged.connect(self._picked)
        self.doubleClicked.connect(self._activated)
        self.clicked.connect(self._inspect_clicked)
        self._refreshing=False
        self._groups={}
        self._rows={}
        self._ref_rows={}
        self._beam_refs={}
        self._ref_beams={}
        self._visibility_rows={}
        self._visibility_keys={}
        self._hidden_keys=frozenset()
        self._row_order={}
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)

    def beam_references(self, identifier):
        geometry = self.project.geometry
        member = geometry.members.get(identifier)
        if member is None:return ()
        return tuple(geometry.entity_ref("edge", geometry.member_edge_uses[use].edge_id)
                     for use in member.edge_use_ids)

    def generated_entity_owners(self):
        return feature_entity_owners(self.project.geometry)

    def reset_feature_exposure(self):
        self.exploded_feature_ids=frozenset()
        self.app.viewport.reset_visibility()
        self.app.viewport.set_collection_highlight(())
        self.app.viewport.set_feature_highlight(())
        actions=getattr(self.app,"geometry_actions",None)
        if actions is not None:actions.close()

    def dismiss_feature_selection(self):
        collections = {"geometry", "sets", "wet_surfaces", "connections", "members"}
        indices = [index for index in self.selectionModel().selectedRows()
                   if isinstance(value := index.data(RECORD_ROLE), (tuple, list)) and value[0] in collections]
        self._select_rows(indices, QItemSelectionModel.Deselect)

    def _select_rows(self, indices, flag):
        """Submit consecutive siblings as a single Qt selection range."""
        if not indices:
            return
        ordered = iter(sorted(indices, key=lambda index: self._row_order.get(index, -1)))
        first = last = next(ordered)
        changes = QItemSelection()
        for index in ordered:
            if index.row() != last.row() + 1 or index.parent() != last.parent():
                changes.select(first, last)
                first = index
            last = index
        changes.select(first, last)
        prior=self._refreshing;self._refreshing=True
        try:
            self.selectionModel().select(changes, flag | QItemSelectionModel.Rows)
        finally:self._refreshing=prior

    def search(self,text):
        self.cancel_pending_search()
        self.query=text
        self.refresh()

    def schedule_search(self,text):
        self._pending_query=(self.app.session,str(text))
        self._search_timer.start()

    def cancel_pending_search(self):
        self._search_timer.stop()
        self._pending_query=None

    def _apply_pending_search(self):
        pending=self._pending_query
        self.cancel_pending_search()
        if pending is not None and pending[0] is self.app.session and not self.app._closing:
            self.search(pending[1])

    def panel(self):
        panel=QWidget(self.app);layout=QVBoxLayout(panel);layout.setContentsMargins(8,8,8,8);layout.setSpacing(6)
        search=QLineEdit(panel);search.setPlaceholderText("Find topology by entity ID")
        search.textEdited.connect(self.schedule_search)
        self.search_edit=search
        layout.addWidget(search);layout.addWidget(self)
        create=QPushButton("Create set from selection…",panel)
        create.clicked.connect(lambda:self.app.guarded(self.app.geometry_actions.new_set)())
        layout.addWidget(create)
        return panel

    def refresh(self):
        self._refreshing=True
        try:
            self.project=self.app.project
            geometry=self.project.geometry
            owned={kind:set() for kind in ("vertex","edge","face")}
            feature_refs = {}
            for ref,feature_id in self.generated_entity_owners().items():
                owned[ref.kind].add(ref.id)
                feature_refs.setdefault(feature_id, []).append(ref)
            owned["edge"].update(use.edge_id for use in geometry.member_edge_uses.values())
            self._sync_group("Beams", [(identifier, geometry.members[identifier].name or f"Beam {identifier}",
                                       f"{len(geometry.members[identifier].edge_use_ids)} segments", ("members",identifier))
                                      for identifier in bounded_entity_ids(geometry.members,self.query)])
            for label,kind,items in [("Points","vertex",displayed_geometry_point_ids(geometry)),("Lines","edge",geometry.edges),("Plates","face",geometry.faces)]:
                self._sync_group(label,[(identifier,f"{kind.capitalize()} {identifier}","",geometry.entity_ref(kind,identifier)) for identifier in bounded_unowned_entity_ids(items,owned[kind],self.query)])
            self._sync_group("Construction planes",[
                (identifier,system.name,"",("coordinate_systems",identifier))
                for identifier,system in self.project.coordinate_systems.items()
                if identifier!="global" and system.kind=="cartesian"
            ])
            self._sync_group("Sketches",[
                (record.feature_id,record.name,str(getattr(record.state,"value",record.state)),("geometry",record.feature_id))
                for record in geometry.features.records
                if record.kind in {"geometry.sketch.plane","geometry.sketch.extrude"}
            ])
            # Resolve each record once for its children, visibility and highlight.
            # This map lives only for this refresh. Clicks resolve live records.
            collections = {}
            sets = (region for region in self.project.regions if is_user_set(region))
            self._sync_collections("Sets", "sets", sets, collections)
            self._sync_collections("Wet surfaces", "wet_surfaces", self.project.wet_surfaces, collections)
            self._sync_features(feature_refs)
            self._sync_records("Materials", "materials")
            self._sync_records("Plate sections", "plate_sections")
            self._sync_records("Beam sections", "beam_sections")
            self._sync_load_cases()
            self._sync_records("Supports", "supports", collections)
            self._sync_records("Masses", "masses", collections)
            self._sync_records("Connections", "connections", collections)
            self._sync_records("Imperfections", "imperfections", collections)
            self._sync_records("Coordinate systems", "coordinate_systems")
            self._sync_records("Output requests", "output_requests")
            self._sync_group("Meshes", self._mesh_rows())
            self._sync_records("Analyses", "analyses")
            jobs, results = self._job_rows()
            self._sync_group("Jobs", jobs)
            loads=[];lost={item.load_id:item for item in lost_line_loads(self.project)}
            for case in self.project.load_cases.values():
                for collection in ("point_loads","pressures","line_loads","surface_tractions","wet_pressures","connection_loads"):
                    for value in getattr(case,collection,()):
                        label=f"{case.name}: Wet pressure ({value.kind})" if collection=="wet_pressures" else f"{case.name}: Connection load ({value.name})" if collection=="connection_loads" else f"{case.name}: {type(value).__name__}"
                        if value.id in lost:label+=f" — {lost[value.id].length:.4g} of {lost[value.id].whole:.4g} m in an opening, {lost[value.id].force:.4g} N not applied"
                        loads.append((value.id,label,"",("load",value.id)))
                        self._resolve_row(collections, "load", value)
            unit=self.project.units
            mesh_rows=[('new','New mesh size…','',('mesh_size_new',None)),("editor","Define mesh sizes in Mesh…","",("mesh_size_editor",None))]
            mesh_rows.extend((value.id,value.name+' — '+unit.format(value.size,'length'),'Named property',('mesh_size_properties',value.id)) for value in sorted(self.project.mesh_size_properties.values(),key=lambda x:(x.name.casefold(),x.id)))
            mesh_rows.extend((id(value),value.name+" — "+unit.format(value.size,"length"),"radius "+unit.format(value.radius,"length")+", growth "+str(value.growth),("refinements",id(value))) for value in self.project.refinements if not hasattr(value,"property_id"))
            self._sync_group("Mesh sizes",mesh_rows)
            self._sync_group("Loads",loads)
            self._sync_group("Results", results)
            self._index_rows(feature_refs, collections)
            self.refresh_visibility(rebuild=True)
            self.sync_from_selection()
        finally:
            self._refreshing=False
        selected = (index.data(RECORD_ROLE) for index in self.selectionModel().selectedRows())
        self.app.viewport.set_collection_highlight(
            ref for value in selected if isinstance(value, (tuple, list))
            for ref in collections.get(tuple(value), ())
        )

    def _sync_records(self, label, attribute, collections=None):
        records = getattr(self.project, attribute)
        pairs = records.items() if hasattr(records, "items") else enumerate(records)
        rows = []
        for key, record in pairs:
            key = getattr(record, "id", key)
            if attribute == "materials":
                key = self.project.material_ids.get(record.name, key)
            if collections is not None:
                self._resolve_row(collections, attribute, record)
            rows.append(_record_row(attribute, record, key))
        self._sync_group(label, rows)

    def _sync_features(self, feature_refs):
        geometry = self.project.geometry
        self._sync_group("Features", [
            _record_row("geometry", record, record.feature_id) for record in geometry.features.records
        ])
        for feature_id, (item, _) in self._rows["Features"].items():
            generated = {}
            if feature_id in self.exploded_feature_ids:
                for ref in feature_refs.get(feature_id, ()):
                    generated.setdefault(ref.kind, []).append(ref.id)
            _sync_children(item, [(f"Generated {kind}s ({len(ids)})", None)
                                  for kind, ids in generated.items()])
            for i, (kind, ids) in enumerate(generated.items()):
                _sync_children(item.child(i), [
                    (f"{kind.capitalize()} {key}", geometry.entity_ref(kind, key))
                    for key in bounded_entity_ids(sorted(ids), self.query)
                ])

    def _sync_load_cases(self):
        # Derived steps belong to their definition. Copied cases get a named group.
        rows = []
        children = {}
        for case in self.project.load_cases.values():
            if case.parent is not None:
                continue
            if case.times is not None:
                steps = children[case.id] = self.project.series_children(case.name)
                rows.append((case.id, case.name, f"series, {len(steps)} steps", ("load_cases", case.id)))
            elif case.series is not None:
                children.setdefault(f"series:{case.series}", []).append(case)
            else:
                rows.append(_record_row("load_cases", case))
        for key, cases in children.items():
            if key.startswith("series:"):
                name = key.removeprefix("series:")
                rows.append((key, name, f"series, {len(cases)} cases", ("series", name)))
        self._sync_group("Load cases", rows)
        for key, (item, _) in self._rows["Load cases"].items():
            cases = children.get(key, ())
            items = [(case.name, ("load_cases", case.id)) for case in cases[:LOAD_CASE_CHILD_LIMIT]]
            if len(cases) > LOAD_CASE_CHILD_LIMIT:
                items.append((f"... {len(cases) - LOAD_CASE_CHILD_LIMIT} more", None))
            _sync_children(item, items)

    def _resolve_row(self, collections, attribute, record):
        key = (attribute, record.id)
        try:
            refs = self.collection_references(key, record)
        except (ValueError, KeyError):
            return None
        collections[key] = refs
        return refs

    def _sync_collections(self, label, attribute, records, collections):
        rows = []
        for record in records:
            refs = self._resolve_row(collections, attribute, record)
            if refs is None:
                status = "unresolved"
            elif attribute == "sets" and record.domain.value == "mesh":
                status = "Mesh-bound (inspect set)"
            else:
                status = str(len(refs))
            rows.append((record.id, record.name, status, (attribute, record.id)))
        self._sync_group(label, rows)
        for identifier, (item, _) in self._rows[label].items():
            refs = collections.get((attribute, identifier), ())
            if attribute == "sets":
                children = []
                for kind in ("vertex", "edge", "face"):
                    by_id = {ref.id: ref for ref in refs if ref.kind == kind}
                    children.extend((f"{kind.capitalize()} {key}", by_id[key])
                                    for key in bounded_entity_ids(sorted(by_id), self.query))
            else:
                children = [(f"{ref.kind.capitalize()} {ref.id}", ref)
                            for ref in sorted(refs, key=lambda ref: (ref.kind, ref.id))
                            if not self.query or self.query in str(ref.id)]
            _sync_children(item, children)

    def wet_surface_references(self,surface):
        """The plates a wet surface covers, resolved like a set's members."""
        if surface.region is not None:return set_references(self.project,surface.region.id)
        return tuple(self.project.geometry.resolve_ref(surface.ref))

    def collection_references(self, value, record=None):
        """Geometry behind a set or wet-surface row, for highlight and hiding."""
        if not isinstance(value,(tuple,list)):return ()
        if value[0] in ATTRIBUTE_ROWS:
            from ...load_assignment import attribute_targets
            if record is None:
                from ...commands import _attribute_container
                record = _attribute_container(self.project, str(value[1]))[3]
            return attribute_targets(self.project, record)
        if value[0]=="sets":return set_geometry_references(self.project,value[1])
        if value[0]=="wet_surfaces":
            if record is None:
                record = next((item for item in self.project.wet_surfaces if item.id == value[1]), None)
            return () if record is None else self.wet_surface_references(record)
        if value[0]=="connections":
            if record is None:
                record = next((item for item in self.project.connections if item.id == value[1]), None)
            return () if record is None else tuple(self.project.connection_targets(record))
        return ()

    def _index_rows(self, feature_refs, collections):
        """Rebuild indexes after structural edits, including duplicate refs."""
        self._ref_rows={};self._beam_refs={};self._ref_beams={}
        self._visibility_rows={};self._visibility_keys={}
        self._row_order={}
        def visit(parent):
            for row in range(parent.rowCount()):
                item=parent.child(row);value=item.data(RECORD_ROLE);refs=()
                self._row_order[item.index()]=len(self._row_order)
                if hasattr(value,"kind"):
                    refs=(value,)
                    self._ref_rows.setdefault(value,[]).append(item)
                elif isinstance(value,(tuple,list)):
                    if value[0]=="geometry":refs=feature_refs.get(value[1],())
                    elif value[0]=="members":
                        refs=self.beam_references(value[1])
                        collections[tuple(value)] = refs
                        self._beam_refs[value[1]]=frozenset(refs)
                        for ref in refs:self._ref_beams.setdefault(ref,set()).add(value[1])
                    else:
                        refs = collections.get(tuple(value), ())
                keys=frozenset(self.app.viewport.visibility.key(ref) for ref in refs)
                if isinstance(value,(tuple,list)) and value[0]=="coordinate_systems":
                    system=self.project.coordinate_systems.get(value[1])
                    if system is not None and system.kind=="cartesian" and value[1]!="global":
                        keys=frozenset({("plane",value[1])})
                if keys or item.toolTip():
                    token=id(item)
                    self._visibility_rows[token]=(item,keys)
                    for key in keys:self._visibility_keys.setdefault(key,set()).add(token)
                if item.hasChildren():
                    visit(item)
        visit(self._model.invisibleRootItem())

    def refresh_visibility(self,*,rebuild=False):
        """Update only rows affected by visibility changes, in every occurrence."""
        hidden=frozenset(self.app.viewport.visibility.hidden)
        if not hidden and not self._hidden_keys:
            return
        if rebuild:affected=self._visibility_rows
        else:
            affected=set()
            for key in hidden ^ self._hidden_keys:
                affected.update(self._visibility_keys.get(key,()))
        normal, muted = QBrush(), QBrush(QColor(_overlay("muted")))
        for token in affected:
            item,keys=self._visibility_rows[token]
            count=len(keys & hidden)
            fully_hidden=bool(keys) and count==len(keys)
            tooltip="Hidden in viewport" if fully_hidden else "Partly hidden in viewport" if count else ""
            brush = muted if fully_hidden else normal
            if item.foreground()!=brush:item.setForeground(brush)
            if item.toolTip()!=tooltip:item.setToolTip(tooltip)
        self._hidden_keys=hidden

    def _sync_group(self,label,rows):
        parent=self._groups.get(label)
        if parent is None:
            parent=QStandardItem(label);parent.setEditable(False)
            self._model.appendRow(parent);self._groups[label]=parent
            self._rows[label]={}
        existing=self._rows[label];wanted={row[0] for row in rows}
        for key in tuple(existing):
            if key not in wanted:
                parent.removeRow(existing[key][0].row());existing.pop(key)
        for key,text,state,data in rows:
            pair=existing.get(key)
            if pair is None:
                item=QStandardItem(text);item.setEditable(False)
                badge=QStandardItem(state);badge.setEditable(False)
                item.setData(data,RECORD_ROLE);parent.appendRow([item,badge])
                existing[key]=(item,badge)
                if label in {"Construction planes","Sketches"}:self.expand(parent.index())
            else:
                item,badge=pair
                if item.text()!=text:item.setText(text)
                if badge.text()!=state:badge.setText(state)
                if item.data(RECORD_ROLE)!=data:item.setData(data,RECORD_ROLE)

    @staticmethod
    def _property_value(value):
        return isinstance(value,(tuple,list)) and value[0] in {'plate_sections','beam_sections','refinements','mesh_size_properties'}

    def category_name(self,index):
        item=self._model.itemFromIndex(index.siblingAtColumn(0))
        return next((name for name,group in self._groups.items() if item is group),None)

    def open_table(self,category):
        from .record_table import RecordTableDialog
        windows=getattr(self,'_table_windows',None)
        if windows is None:self._table_windows={};windows=self._table_windows
        dialog=windows.get(category)
        if dialog is None or not dialog._active or dialog.model.bound_session is not self.app.session:
            dialog=RecordTableDialog(self.app,category);windows[category]=dialog
        dialog.show();dialog.raise_();dialog.activateWindow();return dialog

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            index = self.indexAt(event.position().toPoint())
            value = index.siblingAtColumn(0).data(RECORD_ROLE)
            is_set = isinstance(value, (tuple, list)) and value[0] == "sets"
            if is_set or self._property_value(value) or self.category_name(index) is not None:
                # Native row focus may change. Keep the current canvas selection.
                previous = self._refreshing
                self._refreshing = True
                try:
                    return super().mousePressEvent(event)
                finally:
                    self._refreshing = previous
        super().mousePressEvent(event)

    def _record_actions(self, menu, value, validate, *, rename=None, delete=None):
        """Keep the record guard live until the chosen action actually runs."""
        def add(label, callback, *, editing=False):
            def run():
                validate(editing)
                callback()

            action = menu.addAction(label, self.app.guarded(run))
            if editing:
                action.setEnabled(not self.app.session.read_only)

        menu.addSeparator()
        menu.addAction(self.app._actions["Hide selected"])
        menu.addAction(self.app._actions["Show selected"])
        add("Edit / inspect", lambda: self.edit_record(value))
        if rename is not None:
            add("Rename set…", rename, editing=True)
        if delete is not None:
            add("Delete", delete, editing=True)
        return menu

    def set_menu(self, identifier):
        from ...presentation.sets import SetMembershipRequest

        project, session = self.app.project, self.app.session
        revision = session.revision.id
        refs = self.app.geometry_actions.references()
        manual = is_geometry_set(project.regions[identifier])
        read_only = session.read_only or project.read_only_reason
        menu = QMenu(self)

        def guard(_editing=False):
            if self.app.session is not session or self.app.project is not project or session.revision.id != revision:
                raise ValueError("The model changed; open the set menu again.")

        for label, remove in (("Add to set", False), ("Remove from set", True)):
            request = SetMembershipRequest.capture(project, identifier, refs, remove=remove)

            def apply(request=request):
                guard()
                command = request.command(self.app.project, read_only=session.read_only)
                if command is None:
                    self.app.set_status("Set membership is unchanged.")
                    return
                self.app.run(command)

            action = menu.addAction(label, self.app.guarded(apply))
            action.setEnabled(manual and bool(request.references) and not read_only)
            action.setToolTip("This project is read-only" if read_only else request.explanation)
        if not manual:
            menu.addAction("Membership is defined by the source scope.").setEnabled(False)
        elif not refs:
            menu.addAction("Select geometry in the canvas or worktree first.").setEnabled(False)
        return self._record_actions(
            menu, ("sets", identifier), guard,
            rename=(lambda: self.app.geometry_actions.rename_set(identifier)) if manual else None,
            delete=lambda: self.app._delete_tree_items((f"region:{identifier}",)),
        )

    def property_menu(self, value):
        from ...property_assignment import SelectionAssignment

        attribute, key = value
        session = self.app.session
        request = SelectionAssignment.capture(self.app.project, attribute, key, self.app.selection.ordered_items)
        menu = QMenu(self)

        def check_session():
            if self.app.session is not session:
                raise ValueError("The project changed; open the menu again")

        def apply():
            check_session()
            self.app.run(request.command(self.app.project, read_only=session.read_only))

        def validate(editing):
            check_session()
            request.validate(self.app.project, read_only=editing and session.read_only, require_selection=False)

        action = menu.addAction("Apply to selection", self.app.guarded(apply))
        action.setEnabled(bool(request.references) and not session.read_only)
        hint = f"Apply to {len(request.references)} selected entities" if request.references else request.explanation
        action.setToolTip("This project is read-only" if session.read_only else hint)
        if not request.references:
            menu.addAction(request.explanation).setEnabled(False)
        delete = None
        if attribute == "mesh_size_properties":
            from ...mesh_sizes import DeleteMeshSizeProperty
            delete = lambda: self.app.run(DeleteMeshSizeProperty(request.record.id))
        elif attribute in {"plate_sections", "beam_sections"}:
            item_key = self.item_key(value)
            delete = lambda: self.app._delete_tree_items((item_key,))
        return self._record_actions(menu, value, validate, delete=delete)

    def _picked(self,*_):
        if self._refreshing:
            return
        selected = self.selectionModel().selectedRows()
        refs, collections, members = [], [], []
        features, planes = [], []
        for index in selected:
            value = index.data(RECORD_ROLE)
            if not isinstance(value, (tuple, list)):
                if hasattr(value, "kind") and hasattr(value, "id"):
                    refs.append(value)
                continue
            attribute, key = value
            if attribute in MESH_SIZE_ROWS and len(selected) == 1:
                return
            if attribute == "coordinate_systems":
                system = self.project.coordinate_systems.get(key)
                if system is not None and system.kind == "cartesian":
                    planes.append(key)
            elif attribute == "geometry":
                features.append(key)
            elif attribute == "members":
                members.append(key)
            elif attribute == "sets" or attribute in LOAD_PANEL_ROWS:
                try:
                    collections.extend(self.collection_references(value))
                except (ValueError, KeyError) as exc:
                    self.app.set_status(str(exc), error=True)
        # Preserve pick priority. Selection.restore removes duplicates in order.
        refs.extend(collections)
        for key in members:
            refs.extend(self.beam_references(key))
        self._tree_driven=True
        try:
            if refs and all(ref.kind == refs[0].kind for ref in refs):
                self.app.selection.set_mode(refs[0].kind)
            self.app.selection.restore(refs)
            self.app.viewport.set_tree_highlight(features, refs)
        finally:self._tree_driven=False
        if (not self.app.viewport.construction_active and any(
                self.project.geometry.features.get(identifier).kind in {"geometry.sketch.plane","geometry.sketch.extrude"}
                for identifier in features)):
            self.app._begin_modelling()
            self.app.show_geometry()
        if len(planes)==1:
            self.app.guarded(lambda:self.app._choose_plane(planes[0]))()

    def _inspect_clicked(self,index):
        if self._refreshing:return
        value=index.siblingAtColumn(0).data(RECORD_ROLE)
        if isinstance(value, (tuple, list)) and (value[0] in MESH_SIZE_ROWS or value[0] in LOAD_PANEL_ROWS):
            self.app.guarded(lambda:self.edit_record(value))()

    def _activated(self,index):
        value=index.data(RECORD_ROLE)
        if isinstance(value,(tuple,list)) and value[0]=="jobs":
            self.app.guarded(lambda:self.app.panels["Results"].activate_job(value[1]))()
        elif isinstance(value,(tuple,list)) and value[0]=="result":
            job=next(job for job in self.project.jobs.values() if job.result_artifact_id==value[1])
            self.app.guarded(lambda:self.app.panels["Results"].activate_job(job.id))()
        else:self.app.guarded(lambda:self.edit_record(value))()

    @staticmethod
    def item_key(value):
        if hasattr(value,"kind"):return f"{value.kind}:{value.id}"
        if not isinstance(value,(tuple,list)):return None
        attribute,key=value
        if attribute=="sets":return f"region:{key}"
        prefix={"wet_surfaces":"wet_surface","connections":"connection","geometry":"feature","materials":"material","plate_sections":"plate_section","beam_sections":"beam_section","load_cases":"case","supports":"support","masses":"mass","imperfections":"imperfection","coordinate_systems":"coordinate","regions":"region","mesh_records":"mesh","analyses":"analysis","jobs":"job","output_requests":"output_request"}.get(attribute,attribute)
        return f"{prefix}:{key}"

    def _context_menu(self, position):
        menu = self._menu_at(position)
        if menu is not None:
            try:
                menu.exec(self.viewport().mapToGlobal(position))
            finally:
                menu.deleteLater()

    def _menu_at(self, position):
        index = self.indexAt(position)
        if not index.isValid():
            if self.app.viewport.location_callout.reference is None:
                return None
            menu = QMenu(self)
            self._location_actions(menu)
            return menu
        category = self.category_name(index)
        if category is not None:
            menu = QMenu(self)
            self._location_actions(menu)
            menu.addAction("Open table", lambda: self.open_table(category))
            if category == "Sets":
                def sets_tools():
                    self.app.notebook.select("Definitions")
                    self.app.panels["Definitions"].region_name.setFocus()
                    self.app.set_status("Sets: create from geometry or mesh selection, or combine existing sets.")

                new = menu.addAction("New set…", self.app.guarded(lambda: self.app.geometry_actions.new_set(refs=())))
                new.setEnabled(not self.app.session.read_only)
                menu.addAction("Sets tools…", sets_tools)
            elif category == "Mesh sizes":
                new = menu.addAction("New mesh size…", self.app.guarded(lambda: self.edit_record(("mesh_size_new", None))))
                new.setEnabled(not self.app.session.read_only)
            return menu
        value = index.siblingAtColumn(0).data(RECORD_ROLE)
        if isinstance(value, (tuple, list)) and value[0] == "sets":
            menu = self.set_menu(value[1])
        elif self._property_value(value):
            menu = self.property_menu(value)
        else:
            return self._selection_menu(index, value)
        self._location_actions(menu)
        return menu

    def _selection_menu(self, index, value):
        if isinstance(value, (tuple, list)) and value[0] == "mesh_size_editor":
            self.app.notebook.select("Mesh")
            return None
        if not self.selectionModel().isSelected(index):
            self.setCurrentIndex(index)
        values = (item.data(RECORD_ROLE) for item in self.selectionModel().selectedRows())
        keys = tuple(key for item in values if (key := self.item_key(item)))
        if not keys:
            return None
        refs = self.app.geometry_actions.references()
        menu = self.app.geometry_actions.menu_for(refs, self) if refs else QMenu(self)
        self._location_actions(menu, value)
        menu.addAction(self.app._actions["Hide selected"])
        menu.addAction(self.app._actions["Show selected"])
        menu.addSeparator()
        menu.addAction("Edit / inspect", self.app.guarded(
            lambda: self.edit_record(index.siblingAtColumn(0).data(RECORD_ROLE))))
        if not any(key.startswith("members:") for key in keys):
            menu.addAction("Delete", self.app.guarded(lambda: self.app._delete_tree_items(keys)))
        if all(key.startswith("feature:") for key in keys):
            if len(keys) == 1:
                identifier = int(keys[0].split(":", 1)[1])
                record = self.project.geometry.features.get(identifier)
                if record.kind in {"geometry.sketch.plane", "geometry.sketch.extrude"}:
                    menu.addAction("Cut plate with sketch…", self.app.guarded(
                        lambda: self.app.cut_plate_with_sketch(identifier)))
            for label, action in (("Expose / collapse topology", "explode"), ("Suppress / resume", "suppress"),
                                  ("Rename", "rename"), ("Dependencies", "dependencies")):
                menu.addAction(label, self.app.guarded(lambda action=action: self.app._tree_action(action, keys)))
        return menu

    def _location_actions(self, menu, value=None):
        reference=value if isinstance(value,EntityRef) else None
        caption=None
        if isinstance(value,(tuple,list)) and value[0]=='members':
            refs=self.beam_references(value[1])
            reference=refs[0] if refs else None
            caption=f'Beam {value[1]}'
        if reference is not None and reference.kind in {'vertex','edge','face'}:
            menu.addAction('Show location', lambda checked=False:
                self.app.guarded(lambda:self.app.viewport.show_location(reference,caption=caption))())
        hide=menu.addAction('Hide location', self.app.viewport.hide_location)
        hide.setEnabled(self.app.viewport.location_callout.reference is not None)

    def toggle_feature_topology(self,identifiers):
        identifiers=set(identifiers)
        for identifier in identifiers:self.project.geometry.features.get(identifier)
        exposing=not identifiers.issubset(self.exploded_feature_ids)
        self.exploded_feature_ids=frozenset(set(self.exploded_feature_ids)|identifiers if exposing else set(self.exploded_feature_ids)-identifiers)
        self.refresh()
        return exposing

    def edit_record(self,value):
        if isinstance(value,EntityRef):
            refs=self.app.geometry_actions.references()
            return self.app.geometry_actions.edit(refs if value in refs else (value,)) if value.kind in {'edge','face'} else self.app.geometry_actions.properties((value,))
        if isinstance(value,(tuple,list)) and value[0]=="members":
            refs=self.app.geometry_actions.references();member_refs=self.beam_references(value[1])
            return self.app.geometry_actions.edit(refs if any(ref in refs for ref in member_refs) else member_refs)
        if not isinstance(value,(tuple,list)):return
        attribute,key=value
        if attribute in MESH_SIZE_ROWS:
            from .mesh_size_editor import MeshSizeDialog
            definition=self.project.mesh_size_properties.get(key) if attribute=='mesh_size_properties' else None
            return MeshSizeDialog(self.app,definition).exec()
        if attribute in {"refinements","mesh_size_editor"}:self.app.notebook.select("Mesh");return
        if attribute=="coordinate_systems" and self.project.coordinate_systems[key].kind=="cartesian":
            self.app._choose_plane(key);return
        if attribute=="sets":
            return self.app.geometry_actions.inspect_set(key)
        if attribute=="geometry":
            if self.app.panels["Construction"].edit_sketch(int(key)):return
            record=self.project.geometry.features.get(int(key));panel=self.app.panels["Geometry"]
            panel.load_values("EditFeature",feature_id=record.feature_id,name=record.name,parameters=record.parameters,inputs=record.inputs,dependencies=record.dependencies)
            page="Geometry"
        elif attribute in {"materials","plate_sections","beam_sections"}:
            values=getattr(self.project,attribute)
            record=next(record for name,record in values.items() if getattr(record,"id",self.project.material_ids.get(name,name))==key)
            operation={"materials":"AddMaterial","plate_sections":"AddPlateSection","beam_sections":"AddBeamSection"}[attribute]
            self.app.panels["Sections"].load_values(operation,**{"material" if attribute=="materials" else "section":record});page="Sections"
        elif attribute in LOAD_PANEL_ROWS:
            from ...commands import _attribute_container
            record=_attribute_container(self.project,str(key))[3]
            self.app.panels["Loads & BC"].edit_existing(record);page="Loads & BC"
        elif attribute=="output_requests":
            self.app.panels["Definitions"].load_values("EditOutputRequest",request_id=key,replacement=self.project.output_requests[key]);page="Definitions"
        elif attribute=="analyses":
            record=self.project.analyses[key];panel=self.app.panels["Solve"]
            display={"linear_static":"Linear static","batch_linear_static":"Batch linear static","modal":"Modal","buckling":"Buckling","nonlinear_static":"Nonlinear static","arc_length":"Arc length","transient":"Transient","impact":"Impact","capacity":"Capacity"}.get(record.type,record.type)
            if panel.analysis.findText(display)<0:raise ValueError(f"Analysis type {record.type} is unavailable")
            panel.analysis.setCurrentText(display);panel.load_settings(record.settings);page="Solve"
        else:
            self.app.set_status(f"{attribute.replace('_',' ')}: {key}");return
        self.app.notebook.select(page)

    @staticmethod
    def _shared_refs(index, refs):
        """Refs present in both a reverse index and a selection set.

        Only the smaller container is iterated; the larger one is probed.
        """
        smaller, larger = (index, refs) if len(index) <= len(refs) else (refs, index)
        return [ref for ref in smaller if ref in larger]

    def sync_from_selection(self):
        if getattr(self,"_tree_driven",False):return
        current = set(self.selectionModel().selectedRows())
        wanted = {index for index in current
                  if isinstance(value := index.data(RECORD_ROLE), (tuple, list)) and value[0] != "members"}
        if self._ref_rows or self._ref_beams:
            refs = set(self.app.selection)
            for ref in self._shared_refs(self._ref_rows, refs):
                wanted.update(item.index() for item in self._ref_rows[ref])
            beams = set()
            for ref in self._shared_refs(self._ref_beams, refs):
                beams.update(self._ref_beams[ref])
            for identifier in beams:
                if self._beam_refs[identifier] <= refs:
                    wanted.add(self._rows["Beams"][identifier][0].index())
        self._select_rows(current - wanted, QItemSelectionModel.Deselect)
        self._select_rows(wanted - current, QItemSelectionModel.Select)

    def _job_rows(self):
        jobs, results = [], []
        for job in self.project.jobs.values():
            stale = self.app._job_is_stale(job)
            jobs.append(_record_row("jobs", job, stale=stale))
            if job.result_artifact_id:
                key = job.result_artifact_id
                results.append((key, job.name, "stale" if stale else "", ("result", key)))
        return jobs, results

    def _mesh_rows(self):
        current = self.app.session.revision.model_hash
        return [_record_row("mesh_records", mesh, stale=mesh.source_model_hash != current)
                for mesh in self.project.mesh_records.values()]

    def refresh_job_states(self):
        """Synchronize job/result rows without traversing geometry."""
        self.project = self.app.project
        jobs, results = self._job_rows()
        self._sync_state_groups((("Jobs", jobs), ("Results", results)))

    def refresh_mesh_states(self):
        """Synchronize the small mesh branch without rebuilding topology."""
        self.project = self.app.project
        self._sync_state_groups((("Meshes", self._mesh_rows()),))

    def _sync_state_groups(self,groups):
        prior=self._refreshing;self._refreshing=True
        try:
            for label,rows in groups:self._sync_group(label,rows)
        finally:self._refreshing=prior
