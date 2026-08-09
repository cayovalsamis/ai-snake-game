extends Node

# --- RL <-> Python bridge -----------------------------------------------------
# This script's only job is plumbing: it exposes the game (our parent node,
# game.gd) to an external Python process over a plain TCP socket, so a
# PyTorch training loop running in a totally separate process can play the
# game. It knows nothing about snake rules — it just forwards commands to
# game.reset_episode() / game.step() and ships the results back as JSON.
#
# Wire protocol (intentionally as simple as possible, not a "real" protocol
# like WebSockets or gRPC, so the whole exchange is easy to read end-to-end):
#   - One JSON object per line, newline (`\n`) delimited, in both directions.
#   - Client -> Godot:  {"cmd": "reset"}
#                       {"cmd": "step", "action": 0|1|2}
#   - Godot -> Client:  {"state": [...]}                                  (reset)
#                       {"state": [...], "reward": f, "done": b,
#                        "score": i, "moves": i}                          (step)

const PORT := 9999

var tcp_server: TCPServer
var client: StreamPeerTCP
var read_buffer := ""

# game.gd checks this to decide whether keyboard input should still move the
# snake (only true once a Python client is actively connected).
var client_connected: bool = false

@onready var game: Node = get_parent()

func _ready() -> void:
	tcp_server = TCPServer.new()
	var err := tcp_server.listen(PORT, "127.0.0.1")
	if err != OK:
		push_error("RLBridge: failed to listen on port %d (error code %d)" % [PORT, err])
	else:
		print("RLBridge: listening on 127.0.0.1:%d for a Python RL client" % PORT)

	# A headless run (`godot --headless`, used for fast training) has no
	# window to draw or vsync against, so uncapping the frame rate lets us
	# blast through as many game steps per second as the CPU can manage.
	# A normal windowed run (manual play, or watching a trained agent via
	# play.py) keeps the default frame rate so it's actually watchable.
	if DisplayServer.get_name() == "headless":
		Engine.max_fps = 0

func _process(_delta: float) -> void:
	_accept_pending_connection()
	if client == null:
		return

	# StreamPeerTCP needs an explicit poll() each frame to update its status
	# and pull in newly-arrived bytes before we can read them.
	client.poll()
	if client.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		print("RLBridge: client disconnected")
		client = null
		client_connected = false
		read_buffer = ""
		return

	var available := client.get_available_bytes()
	if available > 0:
		read_buffer += client.get_utf8_string(available)

	# A single TCP read can contain zero, one, or several complete lines (or
	# even a partial one) — drain every full line currently buffered.
	var newline_index := read_buffer.find("\n")
	while newline_index != -1:
		var line := read_buffer.substr(0, newline_index)
		read_buffer = read_buffer.substr(newline_index + 1)
		_handle_message(line)
		newline_index = read_buffer.find("\n")

func _accept_pending_connection() -> void:
	if client != null:
		return
	if tcp_server.is_connection_available():
		client = tcp_server.take_connection()
		client_connected = true
		print("RLBridge: Python RL client connected")

func _handle_message(line: String) -> void:
	if line.strip_edges() == "":
		return

	var parsed = JSON.parse_string(line)
	if not (parsed is Dictionary):
		push_warning("RLBridge: ignoring malformed message: %s" % line)
		return

	var cmd: String = parsed.get("cmd", "")
	var response: Dictionary

	match cmd:
		"reset":
			response = {"state": game.reset_episode()}
		"step":
			var action: int = int(parsed.get("action", 0))
			response = game.step(action)
		_:
			response = {"error": "unknown command: %s" % cmd}

	_send(response)

func _send(data: Dictionary) -> void:
	if client == null:
		return
	var text := JSON.stringify(data) + "\n"
	client.put_data(text.to_utf8_buffer())
