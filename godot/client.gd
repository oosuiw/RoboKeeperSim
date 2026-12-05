extends Node3D
## RoboKeeperSim 앱 화면: 3D(장면·점군·구역·궤적) + UI(시작 화면 · 사이드바 · 재생 바 · 대시보드 · 토스트 · 팔레트).
## 백엔드(rk_sim/server.py)와 TCP 로 연결. 좌표: ROS(x 전방, y 좌, z 상) → Godot(x, z, −y) 는 파이썬이 바꿔 보낸다.

const K = preload("res://ui_kit.gd")
const Sidebar = preload("res://sidebar.gd")
const StartScreen = preload("res://start.gd")
const ResultDialog = preload("res://result_dialog.gd")
const FX = preload("res://fx.gd")
const UX = preload("res://ux.gd")

const VIEW_KEYS := ["lidar1", "lidar2", "ball_pts", "zones", "zone_fill", "trail", "cross", "walls", "ceiling", "body", "kicker", "labels", "legend"]
const LIDAR_COL := {"lidar1": Color(0.35, 0.85, 1.0), "lidar2": Color(1.0, 0.75, 0.3)}
const LABEL_COL := [Color(0.5, 0.5, 0.5), Color(0.45, 0.45, 0.42), Color(0.6, 0.6, 0.65), Color(0.75, 0.78, 0.85), Color(1, 1, 1),
	Color(0.3, 0.5, 1.0), Color(1.0, 0.25, 0.25), Color(0.8, 0.6, 0.2), Color(1.0, 0.45, 0.9)]      # 0 없음, 1 바닥, 2 천장, 3 벽, 4 골대, 5 몸통, 6 공, 7 소품, 8 키커
## 시점 프리셋: yaw 0 = Godot +z = ROS −y, 90 = ROS +x(슈터 쪽), 180 = ROS +y, 270 = ROS −x(골 뒤)
const VIEWS := {"kicker": ["키커 중계", 90.0, 10.0, 4.0], "shooter": ["슈터", 90.0, 14.0, 11.0], "left": ["슈터 좌측", 125.0, 20.0, 10.0], "behind": ["골 뒤", 270.0, 18.0, 6.0],
	"side": ["옆", 180.0, 12.0, 9.0], "top": ["위", 90.0, 80.0, 14.0]}
const VIEW_ORDER := ["kicker", "shooter", "left", "behind", "side", "top"]

var args := {}
var tcp := StreamPeerTCP.new()
var rx := PackedByteArray()
var hello := {}
var st := {}
var mode_msg := {}
var info := {}                         # scene.json
var world_seq := -1
var scene_root: Node3D = null
var body: Node3D = null
var ball: Node3D = null
var lidar_marks := []
var pc := {}                           # lidar → MeshInstance3D
var pc_raw := {}                       # lidar → {xyz, inten, lab, n, ball}
var pc_mat := {}
var zones: MeshInstance3D
var zone_fill_gt: MeshInstance3D
var zone_fill_cmd: MeshInstance3D
var zone_lbls: Array = []
var trail_mesh: MeshInstance3D
var cross_mesh: MeshInstance3D
var kicker_root: Node3D = null
var kicker_parts: Array = []
var kicker_mat: StandardMaterial3D = null
var target_line: MeshInstance3D
var lbl_ball: Label3D
var lbl_keeper: Label3D
var main_cam: Camera3D
var orbit := {"target": Vector3(0.0, 1.0, 0.0), "dist": 11.0, "yaw": deg_to_rad(90.0), "pitch": deg_to_rad(14.0)}
var follow := false
var view_name := "shooter"
var show := {"lidar1": true, "lidar2": true, "ball_pts": true, "zones": true, "zone_fill": true, "trail": true, "cross": true,
	"walls": true, "ceiling": false, "body": true, "kicker": true, "labels": true, "legend": true}
var point_color := 0
var point_size := 3.0
var ui_zoom := 0.0
var last_zone := [-1, -1]

var font_body: FontFile
var font_bold: FontFile
var ui: Control
var sidebar: PanelContainer
var loading: Label
var playbar: PanelContainer
var btn_pause: Button
var speed_btns: Array = []
var lbl_time: Label
var lbl_ros: Label
var lbl_stack: Label
var lbl_src: Label
var btn_series: Button
var toggles := {}
var dash := {}
var dash_panel: PanelContainer
var legend_box: VBoxContainer
var help_layer: Control
var start_ui: Control
var result_dlg: Control
var ux: Control
var live_chip: Label
var apply_btn: Button
var side_btn: Button
var dash_btn: Button
var sidebar_open := true
var auto_collapsed := false
var onb_shown := false
var quick_box: HFlowContainer
var quick_sig := ""
var last_counts := {}
var shot_path := ""
var shot_at := -1.0
var perf_t := 0.0
var _last_btn: Control = null

# ================================================================== 시작
func start(a: Dictionary) -> void:
	args = a
	shot_path = args.get("shot", "")
	DisplayServer.window_set_title("RoboKeeperSim")
	Engine.max_fps = int(args.get("max-fps", "60"))      # Godot 이 GPU 를 다 쓰면 RGL 레이캐스트가 느려진다
	get_window().min_size = Vector2i(1100, 700)
	_build_env()
	_build_overlays()
	if args.has("font-medium"):
		_prepare_fonts({"Medium": args["font-medium"], "Bold": args.get("font-bold", args["font-medium"])}, args.get("font-icons", ""))
	_build_ui()
	if args.has("font-medium"):
		_load_fonts({"Medium": args["font-medium"], "Bold": args.get("font-bold", args["font-medium"])}, args.get("font-icons", ""))
	get_window().size_changed.connect(_on_resize)
	_on_resize()
	tcp.connect_to_host("127.0.0.1", int(args.get("port", "0")))
	if args.has("view") and VIEW_ORDER.has(args["view"]):
		_preset(str(args["view"]))
	elif args.has("view"):
		_preset(VIEW_ORDER[clampi(int(args["view"]), 0, VIEW_ORDER.size() - 1)])
	if args.has("selftest"):
		var t: Node = preload("res://selftest.gd").new()
		add_child(t)
		t.run(self, args["selftest"])

func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		_send({"type": "quit"})
		get_tree().quit()

func _on_resize() -> void:
	var s := get_window().size
	var z := ui_zoom if ui_zoom > 0 else clampf(minf(s.x / 1700.0, s.y / 1000.0), 0.75, 1.6)
	z = snappedf(z, 0.05)
	if absf(get_window().content_scale_factor - z) > 1e-3:
		get_window().content_scale_factor = z

func _build_env() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.09, 0.10, 0.12)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.7, 0.72, 0.8)
	env.ambient_light_energy = 0.9
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-55, 35, 0)
	sun.light_energy = 1.3
	sun.shadow_enabled = true
	add_child(sun)
	main_cam = Camera3D.new()
	main_cam.fov = 60
	main_cam.near = 0.05
	main_cam.far = 200
	main_cam.current = true
	add_child(main_cam)
	_update_cam()
	for k in ["lidar1", "lidar2"]:
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.vertex_color_use_as_albedo = true
		m.use_point_size = true
		m.point_size = point_size
		m.disable_fog = true
		var mi := MultiMeshInstance3D.new()     # 인스턴스 = 점 하나. 버퍼(변환 12 + 색 4 float)는 파이썬이 만들어 보냄
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		var pm := ArrayMesh.new()
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = PackedVector3Array([Vector3.ZERO])
		pm.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arr)
		mm.mesh = pm
		mi.multimesh = mm
		mi.material_override = m
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(mi)
		pc[k] = mi
		pc_mat[k] = m
		pc_raw[k] = {"n": 0, "ball": 0}

# ================================================================== 네트워크
func _send(d: Dictionary) -> void:
	if tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return
	var js := JSON.stringify(d).to_utf8_buffer()
	var h := PackedByteArray()
	h.resize(8)
	h.encode_u32(0, js.size())
	h.encode_u32(4, 0)
	tcp.put_data(h + js)

func _net() -> void:
	tcp.poll()
	var s := tcp.get_status()
	if s == StreamPeerTCP.STATUS_ERROR or (s == StreamPeerTCP.STATUS_NONE and not hello.is_empty()):
		get_tree().quit()
		return
	if s != StreamPeerTCP.STATUS_CONNECTED:
		return
	var n := tcp.get_available_bytes()
	if n > 0:
		rx.append_array(tcp.get_data(n)[1])
	var off := 0
	var latest_state := {}
	var latest_bin := PackedByteArray()
	while rx.size() - off >= 8:
		var jl := rx.decode_u32(off)
		var bl := rx.decode_u32(off + 4)
		if rx.size() - off < 8 + jl + bl:
			break
		var msg = JSON.parse_string(rx.slice(off + 8, off + 8 + jl).get_string_from_utf8())
		var bin := rx.slice(off + 8 + jl, off + 8 + jl + bl)
		off += 8 + jl + bl
		if typeof(msg) != TYPE_DICTIONARY:
			continue
		if msg["type"] == "state":
			latest_state = msg
			latest_bin = bin
		else:
			_handle(msg, bin)
	if off > 0:
		rx = rx.slice(off)
	if not latest_state.is_empty():
		_on_state(latest_state, latest_bin)

func _arr(msg: Dictionary, bin: PackedByteArray, name: String) -> PackedByteArray:
	var d: Array = msg["arrays"][name]
	return bin.slice(int(d[0]), int(d[0]) + int(d[1]))

func _handle(m: Dictionary, bin: PackedByteArray) -> void:
	match m["type"]:
		"hello":
			hello = m
			_load_fonts(m["fonts"], m["icons"])
			sidebar.set_version(str(m["version"]))
			start_ui.set_version(str(m["version"]))
		"ui":
			sidebar.set_tabs(m["tabs"])
			start_ui.set_tabs(m["start_tabs"])
		"values":
			sidebar.set_values(m["values"])
			start_ui.set_values(m["values"])
			_apply_view()
			_apply_ux(m["values"])
		"toast":
			ux.toast(str(m["text"]), str(m.get("kind", "info")), bool(m.get("undo", false)))
			if str(m.get("kind", "")) == "error" and _last_btn != null and is_instance_valid(_last_btn):
				FX.shake(_last_btn)
		"mode":
			_on_mode(m)
		"info":
			sidebar.set_info(m["info"])
		"world":
			_on_world(m)
		"pc":
			_on_pc(m, bin)
		"log":
			for ln in m["lines"]:
				sidebar.add_log(ln)
		"bye":
			get_tree().quit()

# ================================================================== 설정 값 · 동작
func _on_edit(k: String, v: Variant) -> void:
	if k == "view.ui_zoom_auto" and not v:
		var cur := get_window().content_scale_factor
		_send({"type": "set", "k": k, "v": v})
		sidebar.set_widget(k, v)
		k = "view.ui_zoom"
		v = snappedf(cur, 0.05)
	sidebar.set_widget(k, v)
	start_ui.form.set_widget(k, v)
	if k == "view.follow":
		follow = bool(v)
		return
	_send({"type": "set", "k": k, "v": v})
	if k.begins_with("view."):
		_apply_view()

func _apply_ux(v: Dictionary) -> void:
	K.reduce_motion = bool(v.get("view.reduce_motion", false))
	sidebar.set_favs(v.get("view.favorites", []))
	var q: Array = v.get("quick", [])
	if JSON.stringify(q) != quick_sig:
		quick_sig = JSON.stringify(q)
		for c in quick_box.get_children():
			c.queue_free()
		for i in range(q.size()):
			var b := K.btn(str(q[i]), "빠른 프리셋: 조건 묶음을 한 번에 (스낵바로 되돌리기)")
			b.add_theme_font_size_override("font_size", 12)
			b.add_theme_stylebox_override("normal", K.panel_style(Color(K.TEAL, 0.12), 999, 9))
			b.add_theme_stylebox_override("hover", K.panel_style(Color(K.TEAL, 0.24), 999, 9))
			b.add_theme_color_override("font_color", K.TEAL)
			var idx := i
			b.pressed.connect(func(): _on_action("quick", idx))
			quick_box.add_child(b)
	if not bool(v.get("view.onboarded", true)) and not onb_shown and shot_path == "" and not args.has("selftest"):
		onb_shown = true
		ux.show_onboarding()
	elif bool(v.get("view.onboarded", true)):
		onb_shown = false

func _on_action(name: String, arg: Variant = null) -> void:
	var fo := get_viewport().gui_get_focus_owner()
	var hov := get_viewport().gui_get_hovered_control()
	_last_btn = hov if hov is BaseButton else (fo if fo is BaseButton else null)
	if name == "onboarding":
		_send({"type": "action", "name": name, "arg": arg})
		onb_shown = true
		ux.show_onboarding()
		return
	if name == "cam":
		_preset(str(arg))
		return
	if name == "show_result":
		if typeof(mode_msg.get("result")) == TYPE_DICTIONARY:
			result_dlg.show_result(mode_msg["result"])
		return
	_send({"type": "action", "name": name, "arg": arg})

func _on_mode(m: Dictionary) -> void:
	mode_msg = m
	var home: bool = m.get("mode") == null or m.get("mode") == "regress"
	start_ui.visible = home
	sidebar.set_mode(m)
	start_ui.set_mode(m)
	sidebar.set_changed(m.get("changed_keys", []))
	var nch: int = m.get("changed_keys", []).size()
	if apply_btn != null:
		apply_btn.visible = nch > 0 and m.get("mode") in ["dev", "test"]
		apply_btn.text = K.ic(K.I_ROTATE) + "  적용 (%d)" % nch
		FX.pulse(apply_btn, apply_btn.visible, 0.6)
	var bs = m.get("build_stage")
	if m.get("building", false) and not home and typeof(bs) == TYPE_ARRAY:
		loading.visible = false
		if not ux.build_on:
			sidebar.form.set_skeleton()
		ux.set_build(true, int(bs[0]), int(bs[1]))
	if m.get("result_new", false) and typeof(m.get("result")) == TYPE_DICTIONARY:
		result_dlg.show_result(m["result"])

func _apply_view() -> void:
	var vals: Dictionary = sidebar.vals
	for k in VIEW_KEYS:
		if vals.has("view." + k):
			show[k] = bool(vals["view." + k])
	for k in toggles:
		toggles[k].set_pressed_no_signal(show[k])
	var pcm := int(vals.get("view.point_color", 0))
	var ps := float(vals.get("view.point_size", 3.0))
	if pcm != point_color or ps != point_size:
		point_color = pcm
		point_size = ps
		for k in pc_mat:
			pc_mat[k].point_size = point_size
	var z := 0.0 if vals.get("view.ui_zoom_auto", true) else float(vals.get("view.ui_zoom", 0.0))
	if z != ui_zoom:
		ui_zoom = z
		_on_resize()
	if int(vals.get("view.log_filter", 0)) != sidebar.feed_filter:
		sidebar._set_feed_filter(int(vals.get("view.log_filter", 0)), false)
	sidebar.set_widget("view.follow", follow)
	legend_box.visible = show["legend"]
	_set_vis("static_walls", show["walls"])
	_set_vis("static_ceiling", show["ceiling"])
	if body:
		body.visible = show["body"]
	if kicker_root:
		kicker_root.visible = show["kicker"]
	if zones:
		zones.visible = show["zones"]
	trail_mesh.visible = show["trail"]
	cross_mesh.visible = show["cross"] and cross_mesh.get_meta("on", false)
	for l in zone_lbls:
		l.visible = show["labels"] and show["zones"]
	lbl_ball.visible = show["labels"] and lbl_ball.get_meta("on", false)
	lbl_keeper.visible = show["labels"] and body != null

# ================================================================== 장면
func _on_world(m: Dictionary) -> void:
	loading.visible = false
	ux.set_build(true, 4, 5)
	_load_scene(str(m["scene"]))
	world_seq = int(m.get("seq", 0))
	ux.set_build(false)
	_apply_view()

func _load_scene(path: String) -> void:
	info = JSON.parse_string(FileAccess.get_file_as_string(path))
	if scene_root:
		scene_root.queue_free()
		scene_root = null
	body = null
	ball = null
	var doc := GLTFDocument.new()
	var gstate := GLTFState.new()
	if doc.append_from_file(str(info["glb"]), gstate) != OK:
		sidebar.add_log(Time.get_time_string_from_system() + " glb 읽기 실패: " + str(info["glb"]))
		return
	scene_root = doc.generate_scene(gstate) as Node3D
	add_child(scene_root)
	for n in scene_root.get_children():
		var nm := String(n.name)
		if not (n is MeshInstance3D):
			continue
		var mi := n as MeshInstance3D
		if nm == "static_walls":
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color(0.75, 0.78, 0.85, 0.18)
			mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			mat.cull_mode = BaseMaterial3D.CULL_DISABLED
			mi.material_override = mat
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		elif nm == "static_ceiling":
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		elif nm == "dyn_body":
			body = mi
		elif nm == "dyn_ball":
			ball = mi
			ball.visible = false
	for k in info.get("lidars", {}):
		var s := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.04
		sm.height = 0.08
		s.mesh = sm
		var mat := StandardMaterial3D.new()
		mat.albedo_color = LIDAR_COL.get(k, Color.WHITE)
		mat.emission_enabled = true
		mat.emission = mat.albedo_color
		s.material_override = mat
		s.transform = _xf(info["lidars"][k]["T"])
		scene_root.add_child(s)
		var post := MeshInstance3D.new()           # 장착 기둥 (표시용): 바닥 → 센서
		var pm := CylinderMesh.new()
		pm.top_radius = 0.02
		pm.bottom_radius = 0.03
		var fy := float(info["floor_z"])
		pm.height = maxf(s.position.y - fy, 0.01)
		post.mesh = pm
		post.position = Vector3(s.position.x, fy + pm.height / 2.0, s.position.z)
		var pmat := StandardMaterial3D.new()
		pmat.albedo_color = Color(0.3, 0.32, 0.36)
		post.material_override = pmat
		scene_root.add_child(post)
	_build_zones()
	var pv: Array = info["pivot"]
	orbit["target"] = Vector3(pv[0], pv[1] + 0.8, pv[2])
	lbl_keeper.visible = show["labels"]

static func _xf(a: Array) -> Transform3D:
	return Transform3D(Basis(Vector3(a[0], a[4], a[8]), Vector3(a[1], a[5], a[9]), Vector3(a[2], a[6], a[10])),
		Vector3(a[3], a[7], a[11]))

func _set_vis(name: String, v: bool) -> void:
	if scene_root:
		var n := scene_root.find_child(name, false, false)
		if n:
			(n as Node3D).visible = v

## 골문 평면: 피벗에서 각 ang(화면각, + 는 ROS +y = Godot −z)으로 뻗은 선이 골문 틀과 만나는 길이
func _zone_ray(ang_deg: float) -> Array:
	var pv: Array = info["pivot"]
	var gw := float(info["goal_width"])
	var gh := float(info["goal_height"])
	var fy := float(info["floor_z"])
	var piv := Vector3(0.001, pv[1], pv[2])
	var ang := deg_to_rad(ang_deg)
	var dir := Vector3(0.0, cos(ang), -sin(ang))
	var tmax := 1e9
	if abs(dir.z) > 1e-6:
		tmax = minf(tmax, (gw / 2.0) / abs(dir.z))
	if dir.y > 1e-6:
		tmax = minf(tmax, (fy + gh - piv.y) / dir.y)
	elif dir.y < -1e-6:
		tmax = minf(tmax, (piv.y - fy) / -dir.y)
	return [piv, dir, tmax]

func _build_zones() -> void:
	if zones:
		zones.queue_free()
	for l in zone_lbls:
		l.queue_free()
	zone_lbls.clear()
	var gw := float(info["goal_width"])
	var gh := float(info["goal_height"])
	var fy := float(info["floor_z"])
	var p := PackedVector3Array()
	var c := PackedColorArray()
	var col := Color(0.4, 1.0, 0.5, 0.8)
	for k in range(13):
		var r := _zone_ray(90.0 - 15.0 * k)
		if r[2] > 1e8:
			continue
		p.append(r[0])
		p.append(r[0] + r[1] * r[2])
		c.append(col)
		c.append(col)
	var corners := [Vector3(0, fy, -gw / 2), Vector3(0, fy + gh, -gw / 2), Vector3(0, fy + gh, gw / 2), Vector3(0, fy, gw / 2)]
	for i in range(4):
		p.append(corners[i])
		p.append(corners[(i + 1) % 4])
		c.append(Color(1, 1, 1, 0.6))
		c.append(Color(1, 1, 1, 0.6))
	zones = _mi(_line_mat(true), _prim_mesh(Mesh.PRIMITIVE_LINES, p, c))
	zones.visible = show["zones"]
	# 구역 번호 라벨 (각 구역의 기하학적 중앙, 틀 안쪽)
	for k in range(1, 13):
		var r := _zone_ray(90.0 - 15.0 * (k - 0.5))
		var l := _label3d(str(k), Color(0.6, 1.0, 0.7))
		l.position = r[0] + r[1] * minf(r[2] * 0.82, r[2] - 0.12)
		l.font_size = 48
		l.visible = show["labels"] and show["zones"]
		zone_lbls.append(l)
	_show_zone_fill(-1, -1)

## 구역 채움: 정답(초록)·명령(보라) 부채꼴
func _zone_poly(k: int) -> PackedVector3Array:
	var out := PackedVector3Array()
	if k < 1 or k > 12 or info.is_empty():
		return out
	var a0 := 90.0 - 15.0 * (k - 1)
	var a1 := a0 - 15.0
	var piv: Vector3 = _zone_ray(a0)[0]
	var rim := PackedVector3Array()
	for i in range(7):
		var r := _zone_ray(lerpf(a0, a1, i / 6.0))
		rim.append(r[0] + r[1] * r[2] + Vector3(0.002, 0, 0))
	for i in range(rim.size() - 1):
		out.append(piv)
		out.append(rim[i])
		out.append(rim[i + 1])
	return out

func _show_zone_fill(gt: int, cmd: int) -> void:
	if gt == last_zone[0] and cmd == last_zone[1]:
		return
	last_zone = [gt, cmd]
	var pg := _zone_poly(gt)
	var pcm := _zone_poly(cmd)
	zone_fill_gt.mesh = _prim_mesh(Mesh.PRIMITIVE_TRIANGLES, pg, _fill_col(pg.size(), Color(0.3, 1.0, 0.4, 0.28))) if pg.size() else null
	zone_fill_cmd.mesh = _prim_mesh(Mesh.PRIMITIVE_TRIANGLES, pcm, _fill_col(pcm.size(), Color(0.78, 0.49, 1.0, 0.30))) if pcm.size() else null

static func _fill_col(n: int, c: Color) -> PackedColorArray:
	var out := PackedColorArray()
	out.resize(n)
	out.fill(c)
	return out

# ================================================================== 오버레이
func _pt_mat(size: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	m.use_point_size = true
	m.point_size = size
	m.disable_fog = true
	return m

func _line_mat(alpha := false) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	m.disable_fog = true
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	if alpha:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m

func _prim_mesh(prim: int, p: PackedVector3Array, c: PackedColorArray) -> ArrayMesh:
	var mesh := ArrayMesh.new()
	if p.size() == 0:
		return mesh
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = p
	arr[Mesh.ARRAY_COLOR] = c
	mesh.add_surface_from_arrays(prim, arr)
	return mesh

func _mi(mat: Material, mesh: Mesh = null, parent: Node = null) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.material_override = mat
	mi.mesh = mesh
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	(parent if parent else self).add_child(mi)
	return mi

func _label3d(text: String, col: Color) -> Label3D:
	var l := Label3D.new()
	l.text = text
	l.modulate = col
	l.outline_modulate = Color(0, 0, 0, 0.8)
	l.outline_size = 8
	l.font_size = 36
	l.pixel_size = 0.0016
	l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	l.no_depth_test = true
	if font_bold:
		l.font = font_bold
	add_child(l)
	return l

func _build_overlays() -> void:
	# 원점 축: ROS x 빨강(전방), y 초록(좌), z 파랑(상)
	var p := PackedVector3Array([Vector3.ZERO, Vector3(1, 0, 0), Vector3.ZERO, Vector3(0, 0, -1), Vector3.ZERO, Vector3(0, 1, 0)])
	var c := PackedColorArray([Color.RED, Color.RED, Color.GREEN, Color.GREEN, Color(0.3, 0.5, 1), Color(0.3, 0.5, 1)])
	_mi(_line_mat(), _prim_mesh(Mesh.PRIMITIVE_LINES, p, c))
	zone_fill_gt = _mi(_line_mat(true))
	zone_fill_cmd = _mi(_line_mat(true))
	trail_mesh = _mi(_line_mat(true))
	target_line = _mi(_line_mat(true))
	cross_mesh = MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.06
	sm.height = 0.12
	cross_mesh.mesh = sm
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(0.3, 1.0, 0.4)
	m.emission_enabled = true
	m.emission = m.albedo_color
	cross_mesh.material_override = m
	cross_mesh.visible = false
	cross_mesh.set_meta("on", false)
	add_child(cross_mesh)
	kicker_root = Node3D.new()
	add_child(kicker_root)
	kicker_mat = StandardMaterial3D.new()
	kicker_mat.albedo_color = Color(0.85, 0.5, 0.75)
	lbl_ball = _label3d("", Color(1.0, 0.8, 0.3))
	lbl_ball.visible = false
	lbl_ball.set_meta("on", false)
	lbl_keeper = _label3d("", Color(0.6, 0.75, 1.0))
	lbl_keeper.visible = false

func _on_pc(m: Dictionary, bin: PackedByteArray) -> void:
	var k := str(m["name"])
	if not pc.has(k):
		return
	var n := int(m.get("n", 0))
	pc_raw[k] = {"n": n, "ball": int(m.get("ball_pts", 0))}
	var mm: MultiMesh = pc[k].multimesh
	if n == 0:
		mm.instance_count = 0
		return
	if mm.instance_count != n:
		mm.instance_count = n
	mm.buffer = _arr(m, bin, "buf").to_float32_array()

func _on_state(m: Dictionary, bin: PackedByteArray) -> void:
	st = m
	if body and m.has("T_body"):
		body.transform = _xf(m["T_body"])
	if ball:
		ball.visible = bool(m.get("ball_visible", false)) and m.has("ball")
		if ball.visible:
			var b: Array = m["ball"]
			ball.position = Vector3(b[0], b[1], b[2])
			if follow:
				orbit["target"] = ball.position
			lbl_ball.position = ball.position + Vector3(0, 0.25, 0)
			var br: Array = m.get("ball_ros", [0, 0, 0])
			lbl_ball.text = "공  x %.1f  %.1f m/s" % [br[0], float(m.get("ball_speed", 0.0))]
	lbl_ball.set_meta("on", ball != null and ball.visible)
	lbl_ball.visible = show["labels"] and lbl_ball.get_meta("on", false)
	# 키커 캡슐 뼈대
	if m.has("arrays") and m["arrays"].has("kicker"):
		var kf := _arr(m, bin, "kicker").to_float32_array()
		var nk: int = kf.size() / 7
		while kicker_parts.size() < nk:
			var mi := MeshInstance3D.new()
			mi.mesh = CapsuleMesh.new()
			mi.material_override = kicker_mat
			kicker_root.add_child(mi)
			kicker_parts.append(mi)
		for i in range(kicker_parts.size()):
			var mi: MeshInstance3D = kicker_parts[i]
			if i >= nk:
				mi.visible = false
				continue
			var a := Vector3(kf[7 * i], kf[7 * i + 1], kf[7 * i + 2])
			var b := Vector3(kf[7 * i + 3], kf[7 * i + 4], kf[7 * i + 5])
			var r := float(kf[7 * i + 6])
			var d := b - a
			var L := d.length()
			var cm := mi.mesh as CapsuleMesh
			if absf(cm.radius - r) > 1e-4:
				cm.radius = r
			if absf(cm.height - (L + 2.0 * r)) > 1e-3:   # 넣을 때마다 메시를 새로 만듦 → 바뀐 때만 (뼈 길이는 슛 안에서 거의 일정)
				cm.height = L + 2.0 * r
			var yax := d / L if L > 1e-5 else Vector3.UP
			var tmp := Vector3.RIGHT if absf(yax.x) < 0.9 else Vector3.FORWARD
			var xax := tmp.cross(yax).normalized()
			var zax := xax.cross(yax)
			mi.transform = Transform3D(Basis(xax, yax, zax), (a + b) * 0.5)
			mi.visible = true
	else:
		for mi in kicker_parts:
			mi.visible = false
	# 궤적
	if m.has("arrays") and m["arrays"].has("trail"):
		var t := _arr(m, bin, "trail").to_float32_array()
		var p := PackedVector3Array()
		var c := PackedColorArray()
		var n: int = t.size() / 3
		for i in range(n):
			p.append(Vector3(t[3 * i], t[3 * i + 1], t[3 * i + 2]))
			c.append(Color(1.0, 0.6, 0.2, 0.9))
		trail_mesh.mesh = _prim_mesh(Mesh.PRIMITIVE_LINE_STRIP, p, c) if n > 1 else null
	else:
		trail_mesh.mesh = null
	# 통과 예정점 · 구역 채움
	var sh: Dictionary = m.get("shot", {})
	var shot: Dictionary = sh.get("shot", {}) if typeof(sh.get("shot")) == TYPE_DICTIONARY else {}
	var has_cross: bool = m.has("cross") and not shot.is_empty() and not bool(shot.get("done", false))
	cross_mesh.set_meta("on", has_cross)
	cross_mesh.visible = has_cross and show["cross"]
	if has_cross:
		var cr: Array = m["cross"]
		cross_mesh.position = Vector3(cr[0], cr[1], cr[2])
	var gt := int(shot.get("gt_zone", -1)) if not shot.is_empty() and show["zone_fill"] else -1
	var cz = shot.get("zone_cmd") if not shot.is_empty() else null
	var cmd := int(cz) if cz != null and show["zone_fill"] else -1
	if not info.is_empty():
		_show_zone_fill(gt, cmd)
	# 키퍼 목표각 선 (피벗에서 목표 방향)
	if not info.is_empty():
		var r := _zone_ray(float(m.get("keeper_target", 0.0)))
		var p := PackedVector3Array([r[0], r[0] + r[1] * minf(r[2], 2.1)])
		var c := PackedColorArray([Color(0.6, 0.75, 1.0, 0.9), Color(0.6, 0.75, 1.0, 0.0)])
		target_line.mesh = _prim_mesh(Mesh.PRIMITIVE_LINES, p, c)
		if body:
			lbl_keeper.position = r[0] + Vector3(0, 2.3, 0)
			lbl_keeper.text = "키퍼 %+.1f°" % float(m.get("keeper_deg", 0.0))
	_update_ui()

# ================================================================== 카메라 · 입력
var kcam_pos := Vector3.ZERO
var kcam_look := Vector3.ZERO
var kcam_init := false

func _update_cam() -> void:
	if view_name == "kicker" and not st.is_empty() and not info.is_empty():
		_update_kicker_cam()
		return
	var t: Vector3 = orbit["target"]
	var d: float = orbit["dist"]
	var yaw: float = orbit["yaw"]
	var pitch: float = orbit["pitch"]
	var pos := t + Vector3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)) * d
	main_cam.look_at_from_position(pos, t, Vector3.UP)

## 키커 중계 시점: 도움닫기 동안 키커 뒤·위에서 따라가고, 킥 뒤에는 그 자리에서 공을 쫓는다 (TV 리플레이처럼)
func _update_kicker_cam() -> void:
	var dt := get_process_delta_time()
	var pv: Array = info["pivot"]
	var goal := Vector3(pv[0], pv[1] + 0.9, pv[2])
	var ph: String = str((st.get("shot", {}) as Dictionary).get("phase", ""))
	var des_pos := kcam_pos
	var des_look := goal
	if st.has("kicker_head"):
		var h: Array = st["kicker_head"]
		var f: Array = st.get("kicker_fwd", [0, 0, -1])
		var head := Vector3(h[0], h[1], h[2])
		var fwd := Vector3(f[0], 0.0, f[2]).normalized()
		if ph == "hold" or ph == "runup" or ph == "idle" or ph == "wait" or not kcam_init:
			des_pos = head - fwd * 2.8 + Vector3(0, 1.1, 0)
	if ball != null and ball.visible:
		des_look = ball.position
	elif st.has("kicker_head"):
		var h2: Array = st["kicker_head"]
		des_look = (Vector3(h2[0], h2[1], h2[2]) + goal) * 0.5
	if not kcam_init:
		kcam_pos = des_pos
		kcam_look = des_look
		kcam_init = true
	var a := 1.0 - exp(-dt * 6.0)
	kcam_pos = kcam_pos.lerp(des_pos, a)
	kcam_look = kcam_look.lerp(des_look, 1.0 - exp(-dt * 12.0))
	if kcam_pos.distance_to(kcam_look) > 0.2:
		main_cam.look_at_from_position(kcam_pos, kcam_look, Vector3.UP)

func _preset(name: String) -> void:
	if not VIEWS.has(name):
		return
	view_name = name
	kcam_init = false
	var v: Array = VIEWS[name]
	orbit["yaw"] = deg_to_rad(float(v[1]))
	orbit["pitch"] = deg_to_rad(float(v[2]))
	orbit["dist"] = float(v[3])
	if not info.is_empty():
		var pv: Array = info["pivot"]
		orbit["target"] = Vector3(pv[0], pv[1] + 0.8, pv[2])
	_set_follow(false)
	_update_cam()

func _set_follow(on: bool) -> void:
	follow = on
	sidebar.set_widget("view.follow", follow)

func _input(ev: InputEvent) -> void:
	if not (ev is InputEventKey and ev.pressed and not ev.echo):
		return
	var kk := ev as InputEventKey
	if kk.ctrl_pressed and kk.physical_keycode == KEY_K:
		get_viewport().set_input_as_handled()
		if ux.pal.visible:
			ux.close_palette()
		else:
			_open_palette()
	elif kk.ctrl_pressed and kk.physical_keycode == KEY_F and not start_ui.visible:
		get_viewport().set_input_as_handled()
		if not sidebar_open:
			_set_sidebar(true)
		sidebar.focus_search()
	elif kk.ctrl_pressed and kk.physical_keycode == KEY_B and not start_ui.visible:
		get_viewport().set_input_as_handled()
		_set_sidebar(not sidebar_open)
	elif kk.physical_keycode == KEY_ESCAPE and sidebar.search.has_focus():
		sidebar.search.text = ""
		sidebar._on_search("")
		sidebar.search.release_focus()

func _unhandled_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton and ev.pressed:
		get_viewport().gui_release_focus()
	if start_ui.visible or result_dlg.visible:
		if result_dlg.visible and ev is InputEventKey and ev.pressed and (ev as InputEventKey).physical_keycode == KEY_ESCAPE:
			result_dlg.visible = false
		return
	if help_layer.visible:
		if ev is InputEventKey and ev.pressed and (ev as InputEventKey).physical_keycode in [KEY_ESCAPE, KEY_F1]:
			help_layer.visible = false
		return
	if ev is InputEventMouseMotion:
		var mm := ev as InputEventMouseMotion
		var d := mm.relative
		if mm.button_mask & MOUSE_BUTTON_MASK_LEFT:
			orbit["yaw"] -= d.x * 0.006
			orbit["pitch"] = clampf(orbit["pitch"] + d.y * 0.006, deg_to_rad(-80), deg_to_rad(88))
		elif mm.button_mask & (MOUSE_BUTTON_MASK_RIGHT | MOUSE_BUTTON_MASK_MIDDLE):
			_set_follow(false)
			var b := main_cam.global_transform.basis
			orbit["target"] += (-b.x * d.x + b.y * d.y) * 0.0025 * float(orbit["dist"])
	elif ev is InputEventMouseButton and ev.pressed:
		var mb := ev as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			orbit["dist"] = clampf(float(orbit["dist"]) * 0.9, 0.5, 80.0)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			orbit["dist"] = clampf(float(orbit["dist"]) / 0.9, 0.5, 80.0)
	elif ev is InputEventKey and ev.pressed and not ev.echo:
		match (ev as InputEventKey).physical_keycode:
			KEY_SPACE: _toggle_pause()
			KEY_P: _on_action("place")
			KEY_K: _on_action("kick")
			KEY_R: _on_action("restart")
			KEY_X: _on_action("abort")
			KEY_A: _on_action("series")
			KEY_F: _set_follow(not follow)
			KEY_1: _preset("shooter")
			KEY_2: _preset("side")
			KEY_3: _preset("behind")
			KEY_4: _preset("top")
			KEY_V: _preset(VIEW_ORDER[(VIEW_ORDER.find(view_name) + 1) % VIEW_ORDER.size()])
			KEY_LEFT: _send({"type": "keeper", "delta": -15.0})
			KEY_RIGHT: _send({"type": "keeper", "delta": 15.0})
			KEY_DOWN: _send({"type": "keeper", "value": 0.0})
			KEY_BRACKETRIGHT: _send({"type": "rtf", "value": minf(float(st.get("rtf", 1.0)) * 2.0, 8.0)})
			KEY_BRACKETLEFT: _send({"type": "rtf", "value": maxf(float(st.get("rtf", 1.0)) * 0.5, 0.1)})
			KEY_Z: _on_edit("view.zones", not show["zones"])
			KEY_T: _on_edit("view.trail", not show["trail"])
			KEY_C: _on_edit("view.ceiling", not show["ceiling"])
			KEY_W: _on_edit("view.walls", not show["walls"])
			KEY_F1: help_layer.visible = true

func _toggle_pause() -> void:
	_send({"type": "pause", "value": not st.get("paused", false)})

func _set_sidebar(on: bool) -> void:
	sidebar_open = on
	var t := FX.tw(sidebar, true)
	if on:
		sidebar.visible = true
		t.tween_property(sidebar, "position:x", 0.0, FX.d(FX.DUR_L))
		t.tween_property(sidebar, "modulate:a", 1.0, FX.d(FX.DUR_M))
	else:
		t.tween_property(sidebar, "position:x", -Sidebar.WIDTH, FX.d(FX.DUR_L))
		t.tween_property(sidebar, "modulate:a", 0.0, FX.d(FX.DUR_L))
		t.chain().tween_callback(func(): sidebar.visible = false)

func _set_dash(on: bool) -> void:
	if on:
		FX.fade_in(dash_panel, FX.DUR_M)
	else:
		FX.fade_out(dash_panel, FX.DUR_M)

func _palette_items() -> Array:
	var it: Array = []
	var A := func(label: String, hint: String, icon: int, f: Callable): it.append({"label": label, "hint": hint, "icon": icon, "cmd": f})
	A.call("재생 / 일시정지", "Space", K.I_PLAY, _toggle_pause)
	A.call("공 배치 (P1)", "P", K.I_FUTBOL, func(): _on_action("place"))
	A.call("킥", "K", K.I_PLAY, func(): _on_action("kick"))
	A.call("공 치우기", "X", K.I_XMARK, func(): _on_action("abort"))
	A.call("자동 연속 슛 켜기 / 끄기", "A", K.I_ROTATE, func(): _on_action("series"))
	A.call("재시작 (조건 적용)", "R", K.I_ROTATE, func(): _on_action("restart"))
	A.call("키퍼 0°", "↓", K.I_ROBOT, func(): _send({"type": "keeper", "value": 0.0}))
	A.call("실기 스택 시작", "ROS 탭", K.I_TERMINAL, func(): _on_action("stack_start"))
	A.call("실기 스택 종료", "", K.I_STOP, func(): _on_action("stack_stop"))
	for v in VIEW_ORDER:
		var vn: String = v
		A.call("시점: " + VIEWS[v][0], "V", K.I_CAMERA, func(): _preset(vn))
	A.call("공 따라가기", "F", K.I_BULLSEYE, func(): _set_follow(not follow))
	A.call("사이드바 접기 / 펴기", "Ctrl+B", K.I_LIST, func(): _set_sidebar(not sidebar_open))
	A.call("움직임 줄이기 켜기 / 끄기", "보기 탭", K.I_SLIDERS, func(): _on_edit("view.reduce_motion", not K.reduce_motion))
	A.call("처음 사용 안내", "", K.I_INFO, func(): _on_action("onboarding"))
	A.call("조작 도움말", "F1", K.I_QUESTION, func(): help_layer.visible = true)
	A.call("시작 화면 (모드 변경)", "", K.I_HOUSE, func(): _on_action("home"))
	for i in range(sidebar.tab_btns.size()):
		var idx := i
		A.call("탭: " + sidebar.tab_btns[i].text.split("  ")[-1], "사이드바", K.I_CHEV_R, func():
			if not sidebar_open:
				_set_sidebar(true)
			sidebar.select_tab(idx))
	var q: Array = sidebar.vals.get("quick", [])
	for i in range(q.size()):
		var idx := i
		A.call("빠른 프리셋: " + str(q[i]), "되돌리기 가능", K.I_FLAG, func(): _on_action("quick", idx))
	for e in sidebar.form.index:
		var ee: Dictionary = e
		A.call("설정: " + str(e["label"]), str(e["key"]), K.I_SLIDERS, func():
			if not sidebar_open:
				_set_sidebar(true)
			sidebar.form.reveal(ee))
	return it

func _open_palette() -> void:
	ux.open_palette(_palette_items)

# ================================================================== 프레임
func _process(dt: float) -> void:
	_net()
	perf_t += dt
	if perf_t > 2.0:
		perf_t = 0.0
		_send({"type": "perf", "fps": Engine.get_frames_per_second()})
	_layout()
	_update_cam()
	for k in ["lidar1", "lidar2"]:
		pc[k].visible = show[k]
	zone_fill_gt.visible = show["zone_fill"]
	zone_fill_cmd.visible = show["zone_fill"]
	target_line.visible = show["body"] and scene_root != null
	if shot_path != "" and scene_root != null and not st.is_empty():
		if shot_at < 0:
			shot_at = Time.get_ticks_msec() / 1000.0 + float(args.get("shot-delay", "6"))
		elif Time.get_ticks_msec() / 1000.0 > shot_at:
			var path := shot_path
			shot_path = ""
			if args.has("shot-tab"):
				sidebar.select_tab(int(args["shot-tab"]))
			if args.has("shot-help"):
				help_layer.visible = true
			await get_tree().create_timer(0.4).timeout
			await RenderingServer.frame_post_draw
			get_viewport().get_texture().get_image().save_png(path)
			_send({"type": "quit"})
			get_tree().quit()

func _layout() -> void:
	var vs := get_viewport().get_visible_rect().size
	if vs.x < 1250 and not auto_collapsed and sidebar_open:
		auto_collapsed = true
		_set_sidebar(false)
	var sw: float = Sidebar.WIDTH * sidebar.scale.x if sidebar.visible else 0.0
	ux.left = sw
	sidebar.size = Vector2(Sidebar.WIDTH, vs.y)
	playbar.size = Vector2.ZERO
	var avail := vs.x - sw - 24
	var ps := minf(1.0, avail / maxf(playbar.size.x, 1.0))
	playbar.scale = Vector2(ps, ps)
	playbar.position = Vector2(maxf(sw + (vs.x - sw - playbar.size.x * ps) / 2.0, sw + 8), 12)
	dash_panel.size = Vector2(dash_panel.custom_minimum_size.x, 0)
	dash_panel.position = Vector2(vs.x - dash_panel.size.x - 12, playbar.position.y + playbar.size.y * ps + 12)
	loading.position = Vector2(sw + (vs.x - sw - loading.size.x) / 2.0, vs.y / 2.0)

# ================================================================== UI
var fonts_applied := false

## 폰트 리소스만 만든다 (UI 를 만들기 전에 불러야 한다: 기본 폰트엔 한글이 없어 라벨마다 시스템 폰트 대체 검색을 해 위젯 하나에 수십 ms 걸린다)
func _prepare_fonts(fonts: Dictionary, icons: String) -> bool:
	if font_body != null and font_body.get_meta("src", "") == str(fonts.get("Medium", "")):
		return false
	var fa := FontFile.new()
	fa.load_dynamic_font(icons)
	font_body = FontFile.new()
	font_body.load_dynamic_font(fonts["Medium"])
	font_body.set_meta("src", str(fonts["Medium"]))
	font_body.fallbacks = [fa]
	font_bold = FontFile.new()
	font_bold.load_dynamic_font(fonts["Bold"])
	font_bold.fallbacks = [fa]
	for f in [fa, font_body, font_bold]:
		# 한글 수백 자 × 크기 여러 개를 처음 그릴 때 글리프 래스터화가 UI 생성 시간을 지배한다.
		# 서브픽셀 위치(글리프당 변형 4개)와 힌팅을 끄면 수 배 빨라진다.
		f.subpixel_positioning = TextServer.SUBPIXEL_POSITIONING_DISABLED
		f.hinting = TextServer.HINTING_NONE
		f.oversampling = 1.0
	for f in [font_body, font_bold]:
		# Pretendard 의 GSUB/GPOS 스크립트 태그가 DFLT·latn 뿐이라 Godot 이 "Hangul 미지원"으로 보고 대체 폰트 뒤로 밀 수 있다 → 명시
		f.set_script_support_override("Hang", true)
		f.set_language_support_override("ko", true)
	# 시작 지연(UI 생성 8 s)의 원인: 컨테이너를 트리에 붙이면 부모의 THEME_CHANGED → _size_changed 가 자식 라벨의 최소 크기를 먼저
	# 묻는데, 그 시점 자식의 테마 캐시는 아직 Godot 기본 테마 폰트(Open Sans, 한글 없음)다. 한글 단어(스크립트 런)마다 시스템 폰트
	# 검색(fontconfig FcFontMatch ≈ 12 ms)이 돌아 라벨 하나에 35 ms 가 걸렸다(헤드리스는 시스템 폰트 조회가 없어 드러나지 않음).
	# 기본 테마의 폰트를 Pretendard 로 바꾸면 첫 셰이핑부터 한글 글리프가 있어 검색이 사라진다.
	ThemeDB.get_default_theme().default_font = font_body
	return true

func _load_fonts(fonts: Dictionary, icons: String) -> void:
	var changed := _prepare_fonts(fonts, icons)
	if not changed and fonts_applied:
		return
	fonts_applied = true
	ui.theme.default_font = font_body
	for l in [lbl_ball, lbl_keeper] + zone_lbls:
		l.font = font_bold
	for k in dash:
		if dash[k] is Label and dash[k].get_meta("big", false):
			dash[k].add_theme_font_override("font", font_bold)
	sidebar.set_fonts(font_bold)
	start_ui.set_fonts(font_bold)
	result_dlg.font_bold = font_bold
	ux.font_bold = font_bold
	_apply_bold(help_layer)

func _apply_bold(n: Node) -> void:
	for c in n.get_children():
		if c is Label and c.get_meta("bold", false):
			c.add_theme_font_override("font", font_bold)
		_apply_bold(c)

func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	ui = Control.new()
	ui.set_anchors_preset(Control.PRESET_FULL_RECT)
	ui.mouse_filter = Control.MOUSE_FILTER_IGNORE
	layer.add_child(ui)
	ui.theme = K.make_theme()
	if font_body != null:
		ui.theme.default_font = font_body
	sidebar = Sidebar.new()
	sidebar.edited.connect(_on_edit)
	sidebar.action.connect(_on_action)
	ui.add_child(sidebar)
	_build_playbar()
	_build_dashboard()
	loading = K.label("백엔드 연결 중...", K.MUTED, 22)
	ui.add_child(loading)
	_build_help()
	start_ui = StartScreen.new()
	start_ui.visible = false
	start_ui.edited.connect(_on_edit)
	start_ui.action.connect(_on_action)
	ui.add_child(start_ui)
	result_dlg = ResultDialog.new()
	result_dlg.action.connect(_on_action)
	ui.add_child(result_dlg)
	ux = UX.new()
	ux.action.connect(_on_action)
	ui.add_child(ux)
	quick_box = HFlowContainer.new()
	quick_box.add_theme_constant_override("h_separation", 4)
	quick_box.add_theme_constant_override("v_separation", 4)
	var sv: VBoxContainer = sidebar.search.get_parent()
	sv.add_child(quick_box)
	sv.move_child(quick_box, sidebar.search.get_index() + 1)

func _build_playbar() -> void:
	playbar = PanelContainer.new()
	K.eat_mouse(playbar)
	playbar.add_theme_stylebox_override("panel", K.panel_style(K.BG0, 14, 12))
	ui.add_child(playbar)
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 6)
	playbar.add_child(h)
	side_btn = K.btn(K.ic(K.I_LIST), "사이드바 접기 / 펴기 (Ctrl+B)")
	side_btn.pressed.connect(func(): _set_sidebar(not sidebar_open))
	h.add_child(side_btn)
	live_chip = K.chip("", K.OK)
	h.add_child(live_chip)
	btn_pause = K.primary(K.btn(K.ic(K.I_PAUSE), "재생 / 일시정지 (Space)"))
	btn_pause.pressed.connect(_toggle_pause)
	h.add_child(btn_pause)
	for r in [0.25, 0.5, 1.0, 2.0, 4.0]:
		var b := K.btn("%sx" % (str(r) if r < 1 else str(int(r))), "시뮬레이션 배속", true)
		b.pressed.connect(func(): _send({"type": "rtf", "value": r}))
		b.set_meta("rtf", r)
		speed_btns.append(b)
		h.add_child(b)
	var bp := K.btn(K.ic(K.I_FUTBOL) + "  배치", "공을 P1(8.5 m)에 올려 둔다 (P)")
	bp.pressed.connect(func(): _on_action("place"))
	h.add_child(bp)
	var bk := K.btn(K.ic(K.I_PLAY) + "  킥", "슛 (K). 배치가 없으면 배치부터")
	bk.pressed.connect(func(): _on_action("kick"))
	h.add_child(bk)
	btn_series = K.btn(K.ic(K.I_ROTATE) + "  연속", "자동 연속 슛 켜기 / 끄기 (A)", true)
	btn_series.pressed.connect(func(): _on_action("series"))
	h.add_child(btn_series)
	var b1 := K.btn(K.ic(K.I_ROTATE), "재시작 (R): 바뀐 조건으로 장면·센서 다시 만들기")
	b1.pressed.connect(func(): _on_action("restart"))
	h.add_child(b1)
	lbl_time = K.chip("", K.TEXT)
	lbl_src = K.chip("", K.SCC)
	lbl_src.tooltip_text = "키퍼 명령 출처: ROS MLP 토픽 / 이상 응답 / 수동"
	lbl_src.mouse_filter = Control.MOUSE_FILTER_PASS
	lbl_ros = K.chip("", K.MUTED)
	lbl_ros.mouse_filter = Control.MOUSE_FILTER_PASS
	lbl_stack = K.chip("", K.MUTED)
	lbl_stack.mouse_filter = Control.MOUSE_FILTER_PASS
	for l in [lbl_time, lbl_src, lbl_ros, lbl_stack]:
		h.add_child(l)
	h.add_child(VSeparator.new())
	for it in [["lidar1", K.I_DOT, "L1"], ["lidar2", K.I_DOT, "L2"], ["zones", K.I_CROSSHAIRS, "구역"], ["trail", K.I_ROAD, "궤적"]]:
		var key: String = it[0]
		var t := K.btn(K.ic(it[1]) + "  " + it[2], "", true)
		t.button_pressed = show[key]
		t.toggled.connect(func(on): _on_edit("view." + key, on))
		toggles[key] = t
		h.add_child(t)
	apply_btn = K.btn("", "바뀐 조건으로 재시작해서 적용 (R)")
	K.primary(apply_btn)
	apply_btn.visible = false
	apply_btn.pressed.connect(func(): _on_action("restart"))
	h.add_child(apply_btn)
	dash_btn = K.btn(K.ic(K.I_GAUGE), "대시보드 접기 / 펴기", true)
	dash_btn.button_pressed = true
	dash_btn.toggled.connect(func(on): _set_dash(on))
	h.add_child(dash_btn)
	var pb := K.btn(K.ic(K.I_SLIDERS), "명령 팔레트 (Ctrl+K): 모든 명령·설정을 이름으로 찾아 실행")
	pb.pressed.connect(_open_palette)
	h.add_child(pb)
	var hb := K.btn(K.ic(K.I_QUESTION), "조작 도움말 (F1)")
	hb.pressed.connect(func(): help_layer.visible = true)
	h.add_child(hb)

func _kpi(parent: Control, key: String, label: String, col: Color, size := 24) -> void:
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 0)
	v.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var a := K.label(label, K.MUTED, 12)
	var b := K.label("-", col, size)
	b.set_meta("big", true)
	v.add_child(a)
	v.add_child(b)
	parent.add_child(v)
	dash[key] = b

func _build_dashboard() -> void:
	dash_panel = PanelContainer.new()
	dash_panel.custom_minimum_size = Vector2(310, 0)
	ui.add_child(dash_panel)
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 6)
	dash_panel.add_child(v)
	K.section(v, K.I_FUTBOL, "공 · 슛", K.WARN)
	var r1 := HBoxContainer.new()
	v.add_child(r1)
	_kpi(r1, "ball_x", "공 x", K.TEXT)
	_kpi(r1, "ball_v", "속도", K.TEXT)
	_kpi(r1, "t_cross", "통과까지", K.AMBER)
	var sc := K.chip("", K.OK)
	dash["shot"] = sc
	v.add_child(sc)
	var res := K.chip("", K.OK)
	dash["result"] = res
	res.visible = false
	v.add_child(res)
	v.add_child(HSeparator.new())
	K.section(v, K.I_ROBOT, "키퍼", K.ACCENT)
	var r2 := HBoxContainer.new()
	v.add_child(r2)
	_kpi(r2, "k_deg", "화면각", K.ACCENT, 28)
	_kpi(r2, "k_tgt", "목표", K.TEXT)
	_kpi(r2, "k_first", "첫 명령", K.SCC)
	var kc := K.chip("", K.MUTED)
	dash["k_src"] = kc
	v.add_child(kc)
	v.add_child(HSeparator.new())
	K.section(v, K.I_FLAG, "집계", K.TEAL)
	var gr := GridContainer.new()
	gr.columns = 4
	v.add_child(gr)
	for it in [["n", "슛", K.TEXT], ["blocked", "차단", K.OK], ["zone_ok", "구역 일치", K.TEAL], ["cmd", "명령", K.SCC]]:
		_kpi(gr, it[0], it[1], it[2], 22)
	v.add_child(HSeparator.new())
	K.section(v, K.I_TERMINAL, "실기 스택", K.SCC)
	var sb := VBoxContainer.new()
	sb.add_theme_constant_override("separation", 4)
	v.add_child(sb)
	for k in ["timing", "perception", "recorder", "mlp"]:
		var c := K.chip("", K.MUTED)
		dash["st_" + k] = c
		sb.add_child(c)
	v.add_child(HSeparator.new())
	K.section(v, K.I_WIFI, "점군", K.TEXT)
	var pr := K.label("", K.MUTED, 12)
	dash["pc"] = pr
	v.add_child(pr)
	legend_box = VBoxContainer.new()
	legend_box.add_theme_constant_override("separation", 2)
	v.add_child(legend_box)
	legend_box.add_child(HSeparator.new())
	legend_box.add_child(K.label(K.ic(K.I_INFO) + "  범례", K.MUTED, 13))
	for it in [[LIDAR_COL["lidar1"], "lidar1 점군 (세기)"], [LIDAR_COL["lidar2"], "lidar2 점군 (세기)"], [Color(1, 0.2, 0.2), "공에 맞은 점"],
			[Color(0.3, 1.0, 0.4), "정답 구역 · 통과 예정점"], [K.SCC, "명령 구역 (MLP / 이상 응답)"], [Color(0.6, 0.75, 1.0), "키퍼 목표각 선"],
			[Color(1.0, 0.6, 0.2), "공 궤적"], [Color(1.0, 0.45, 0.9), "키커 (모션캡처)"]]:
		var h := HBoxContainer.new()
		h.add_child(K.label(K.ic(K.I_CIRCLE), it[0], 10))
		h.add_child(K.label(it[1], K.TEXT, 12))
		legend_box.add_child(h)
	_ignore_mouse(dash_panel)

func _ignore_mouse(n: Node) -> void:
	if n is Control:
		(n as Control).mouse_filter = Control.MOUSE_FILTER_IGNORE
	for c in n.get_children():
		_ignore_mouse(c)

func _build_help() -> void:
	help_layer = Control.new()
	help_layer.set_anchors_preset(Control.PRESET_FULL_RECT)
	help_layer.visible = false
	ui.add_child(help_layer)
	var dim := ColorRect.new()
	dim.color = Color(0, 0, 0, 0.45)
	dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	dim.gui_input.connect(func(e): if e is InputEventMouseButton and e.pressed: help_layer.visible = false)
	help_layer.add_child(dim)
	var cc := CenterContainer.new()
	cc.set_anchors_preset(Control.PRESET_FULL_RECT)
	cc.mouse_filter = Control.MOUSE_FILTER_IGNORE
	help_layer.add_child(cc)
	var pc_ := PanelContainer.new()
	pc_.add_theme_stylebox_override("panel", K.panel_style(K.BG1, 14, 20, K.BORDER))
	pc_.custom_minimum_size = Vector2(560, 0)
	K.eat_mouse(pc_)
	cc.add_child(pc_)
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 10)
	pc_.add_child(v)
	var t := K.label(K.ic(K.I_QUESTION) + "  조작 도움말", K.TEXT, 20)
	t.set_meta("bold", true)
	v.add_child(t)
	var gr := GridContainer.new()
	gr.columns = 2
	gr.add_theme_constant_override("h_separation", 16)
	gr.add_theme_constant_override("v_separation", 6)
	v.add_child(gr)
	for it in [["P", "공을 P1(8.5 m)에 배치"], ["K", "킥 (표적은 슛 탭 설정)"], ["X", "공 치우기"], ["A", "자동 연속 슛 켜기 / 끄기"],
			["← / →", "키퍼 ±15° (수동 개입으로 기록)"], ["↓", "키퍼 0°"], ["Space", "일시정지 / 재생"], ["[ / ]", "배속 ½ / ×2"],
			["R", "재시작 (바뀐 조건 적용)"], ["좌클릭 드래그", "시점 회전"], ["우클릭 드래그", "시점 이동"], ["휠", "확대 / 축소"],
			["1 2 3 4 · V", "슈터 / 옆 / 골 뒤 / 위 · 다음 시점"], ["F", "공 따라가기"], ["Z · T · C · W", "구역 · 궤적 · 천장 · 벽 표시"],
			["Ctrl+K", "명령 팔레트"], ["Ctrl+F", "설정 검색"], ["Ctrl+B", "사이드바 접기 / 펴기"], ["F1", "도움말"]]:
		var c := K.chip(it[0], K.ACCENT)
		c.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		c.custom_minimum_size = Vector2(130, 0)
		gr.add_child(c)
		gr.add_child(K.label(it[1]))
	v.add_child(K.label("골문 평면의 초록 부채꼴 = 정답 구역, 보라 = 명령 구역, 하늘색 선 = 키퍼 목표각. 공에 맞은 점은 빨강.", K.MUTED, 13))
	var b := K.primary(K.btn("닫기"))
	b.pressed.connect(func(): help_layer.visible = false)
	v.add_child(b)

func _update_ui() -> void:
	var paused: bool = st.get("paused", false)
	btn_pause.text = K.ic(K.I_PLAY if paused else K.I_PAUSE)
	for b in speed_btns:
		b.set_pressed_no_signal(absf(float(b.get_meta("rtf")) - float(st.get("rtf", 1.0))) < 1e-3)
	lbl_time.text = "%s  %.1f s · RTF %.2f · %.0f ms/프레임" % [K.ic(K.I_CLOCK), float(st.get("t", 0.0)), float(st.get("rtf_meas", 1.0)), float(st.get("frame_ms", 0.0))]
	live_chip.text = (K.ic(K.I_CIRCLE) + "  실행") if not paused else (K.ic(K.I_PAUSE) + "  정지")
	K.set_chip_color(live_chip, K.OK if not paused else K.MUTED)
	FX.pulse(live_chip, not paused, 0.55, 1.6)
	var sh: Dictionary = st.get("shot", {})
	var src: String = str(sh.get("source", "-"))
	lbl_src.text = K.ic(K.I_GAUGE) + "  " + {"ros": "MLP (ROS)", "ideal": "이상 응답", "manual": "수동", "none": "명령 없음"}.get(src, src)
	K.set_chip_color(lbl_src, {"ros": K.SCC, "ideal": K.TEAL, "manual": K.WARN}.get(src, K.MUTED))
	var ros: bool = st.get("ros", false)
	lbl_ros.text = K.ic(K.I_LINK) + (("  ROS2 · %s" % str(hello.get("ros_domain"))) if ros else "")
	lbl_ros.tooltip_text = ("ROS2 연동 · 도메인 %s · /lidar1,/lidar2 발행 중" % str(hello.get("ros_domain"))) if ros else "ROS2 발행 없음 (단독 실행)"
	K.set_chip_color(lbl_ros, K.ACCENT if ros else K.MUTED)
	var stk = st.get("stack")
	if typeof(stk) == TYPE_DICTIONARY:
		var tm = stk.get("timing")
		lbl_stack.text = K.ic(K.I_TERMINAL) + "  " + ("타이밍 %s" % str(tm) if tm != null else "스택 대기")
		K.set_chip_color(lbl_stack, K.OK if tm == "OK" else (K.DANGER if tm == "ERROR" else K.MUTED))
		lbl_stack.visible = true
	else:
		lbl_stack.visible = false
	btn_series.set_pressed_no_signal(bool(sh.get("auto", false)))
	# 공 · 슛
	var br = st.get("ball_ros")
	if typeof(br) == TYPE_ARRAY:
		FX.roll(dash["ball_x"], float(br[0]), "%.2f m", 0.1)
		FX.roll(dash["ball_v"], float(st.get("ball_speed", 0.0)), "%.1f m/s", 0.1)
	else:
		dash["ball_x"].text = "-"
		dash["ball_v"].text = "-"
	var shot: Dictionary = sh.get("shot", {}) if typeof(sh.get("shot")) == TYPE_DICTIONARY else {}
	if not shot.is_empty() and shot.get("t_cross") != null and not bool(shot.get("done", false)):
		var rem := float(shot["t_cross"]) - float(st.get("t", 0.0))
		dash["t_cross"].text = ("%.2f s" % maxf(rem, 0.0)) if rem > -0.05 else "통과"
	else:
		dash["t_cross"].text = "-"
	var ph: String = str(sh.get("phase_ko", "대기"))
	if not shot.is_empty():
		dash["shot"].text = "%s  #%d %s · 정답 구역 %d (%+.1f°) · y %+.2f h %.2f\n      %s · %.1f m/s" % [K.ic(K.I_BULLSEYE), int(shot["id"]), ph,
			int(shot["gt_zone"]), float(shot["gt_angle"]), float(shot["y"]), float(shot["h"]), str(shot.get("label", "")), float(shot["speed"])]
		K.set_chip_color(dash["shot"], K.WARN if ph == "비행" else K.MUTED)
		var kc = shot.get("keeper_at_cross")
		if kc != null:
			var blk: bool = shot.get("blocked", false)
			var clr := float(shot.get("clearance", 0.0))
			dash["result"].text = "%s  통과 시 키퍼 %+.1f° → %s (%s %.3f m)%s" % [K.ic(K.I_CHECK if blk else K.I_BURST), float(kc),
				"차단" if blk else "실점", "겹침" if blk else "빗나감", absf(clr), " · 몸에 맞고 튕김" if bool(shot.get("contact", false)) else ""]
			K.set_chip_color(dash["result"], K.OK if blk else K.DANGER)
			if not dash["result"].visible:
				dash["result"].visible = true
				FX.pop(dash["result"], 1.15)
		else:
			dash["result"].visible = false
	else:
		var hint := "  —  배치(P) → 킥(K), 연속은 A" if ph == "대기" and not bool(sh.get("auto", false)) else ""
		var kk = sh.get("kicker")
		if kk != null and ph != "대기":
			hint += "  ·  키커 %s %s %.2f m (몸 %+.0f°)" % [str(kk["clip"]), "왼발" if str(kk["foot"]) == "left" else "오른발", float(kk["height"]), float(kk["deceive_deg"])]
		dash["shot"].text = K.ic(K.I_BULLSEYE) + "  " + ph + hint + ("  ·  완료 %d" % int(sh.get("n_done", 0)) if int(sh.get("n_done", 0)) > 0 else "")
		K.set_chip_color(dash["shot"], K.MUTED)
		dash["result"].visible = false
	# 키퍼
	FX.roll(dash["k_deg"], float(st.get("keeper_deg", 0.0)), "%+.1f°", 0.1)
	FX.roll(dash["k_tgt"], float(st.get("keeper_target", 0.0)), "%+.1f°", 0.1)
	var fc = shot.get("first_cmd_s") if not shot.is_empty() else null
	dash["k_first"].text = ("%.3f s" % float(fc)) if fc != null else "-"
	var lc = sh.get("last_cmd")
	var ks: String = str(sh.get("keeper_state", ""))
	var ks_ko: String = {"IDLE": "대기", "DEFEND": "방어", "RECOVERY": "복귀 중", "FAULT": "FAULT"}.get(ks, ks)
	if typeof(lc) == TYPE_DICTIONARY:
		dash["k_src"].text = "%s  %s · 최근 명령 %+.1f° (%s) · 구역 %s" % [K.ic(K.I_GAUGE), ks_ko, float(lc["deg"]), str(lc["src"]), str(shot.get("zone_cmd", "-"))]
		K.set_chip_color(dash["k_src"], K.DANGER if ks == "FAULT" else {"ros": K.SCC, "ideal": K.TEAL, "manual": K.WARN}.get(str(lc["src"]), K.MUTED))
	else:
		dash["k_src"].text = K.ic(K.I_GAUGE) + "  " + ks_ko + " · 명령 없음"
		K.set_chip_color(dash["k_src"], K.DANGER if ks == "FAULT" else K.MUTED)
	# 집계
	var c: Dictionary = st.get("counts", {})
	for k in ["n", "blocked", "zone_ok", "cmd"]:
		FX.roll(dash[k], float(c.get(k, 0)), "%d")
	if int(c.get("n", 0)) > int(last_counts.get("n", 0)):
		FX.pop(dash["blocked"] if int(c.get("blocked", 0)) > int(last_counts.get("blocked", 0)) else dash["n"], 1.25)
	last_counts = c
	# 실기 스택
	if typeof(stk) == TYPE_DICTIONARY:
		var tm = stk.get("timing")
		dash["st_timing"].text = "%s  타이밍 모니터 %s" % [K.ic(K.I_STOPWATCH), str(tm) if tm != null else "-"]
		K.set_chip_color(dash["st_timing"], K.OK if tm == "OK" else (K.DANGER if tm == "ERROR" else K.MUTED))
		var pe = stk.get("perception")
		dash["st_perception"].text = "%s  인지 %s %s" % [K.ic(K.I_EYE), str(pe) if pe != null else "-", str(stk.get("track", ""))]
		K.set_chip_color(dash["st_perception"], K.OK if pe == "OK" else (K.WARN if pe != null else K.MUTED))
		var rd: bool = stk.get("ready", false)
		dash["st_recorder"].text = "%s  레코더 P1 %s · 기록점 %d · 목표각 %d건" % [K.ic(K.I_HAND), "포착" if rd else "-", int(stk.get("record_n", 0)), int(stk.get("target_n", 0))]
		K.set_chip_color(dash["st_recorder"], K.OK if rd else K.MUTED)
		var mz = stk.get("mlp")
		var age = stk.get("mlp_age")
		dash["st_mlp"].text = "%s  MLP 구역 %s · %s%s" % [K.ic(K.I_GAUGE), str(mz) if mz != null else "-", str(stk.get("mlp_reason", "")),
			(" · %.0f s 전" % float(age)) if age != null else ""]
		K.set_chip_color(dash["st_mlp"], K.SCC if mz != null else K.MUTED)
		var pr = stk.get("proc")
		for k in ["timing", "perception", "recorder", "mlp"]:
			dash["st_" + k].visible = true
	else:
		for k in ["timing", "perception", "recorder", "mlp"]:
			dash["st_" + k].visible = false
	dash["pc"].text = "lidar1 %d점 (공 %d)   lidar2 %d점 (공 %d)   화면 %d fps" % [int(pc_raw["lidar1"]["n"]), int(pc_raw["lidar1"]["ball"]),
		int(pc_raw["lidar2"]["n"]), int(pc_raw["lidar2"]["ball"]), Engine.get_frames_per_second()]
	var ses = st.get("session")
	if typeof(ses) == TYPE_DICTIONARY:
		sidebar.set_time(float(ses.get("progress", 0)))
