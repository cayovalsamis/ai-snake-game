extends Node2D

# Grid configuration                                                                                                                                        
const GRID_SIZE := 16
const CELL_SIZE := 64
const BODY_TEXTURE := preload("res://images/rectangle.png")

# References to scene nodes
@onready var player: Node2D = $Player
@onready var food: Node2D = $Food
@onready var camera: Camera2D = $Camera2D
@onready var rl_bridge: Node = $RLBridge

# --- Reinforcement learning reward shaping -----------------------------------
# These constants define the reward signal handed back to the RL agent (see
# step() below). They are picked to encode BOTH halves of the training goal at
# once: reach food (+) and do it in as few moves as possible (small - per move
# so wasted wandering is never free).
const FOOD_REWARD := 10.0
const DEATH_REWARD := -10.0
const STEP_PENALTY := -0.01

# Tracks the player's current position in grid coordinates
var player_grid_pos: Vector2i
var food_grid_pos: Vector2i
var player_score: int
var player_moves: int
var game_over := false

# Counts moves since the snake last ate, used only by the RL step() path as a
# "timeout" safety net: an untrained agent can wander in circles forever, and
# without a cutoff a single bad episode would stall training indefinitely.
var moves_since_food := 0

# Snake body: grid positions and facing rotations (head at index 0), and their matching visual nodes
var body_segments: Array[Vector2i] = []
var body_rotations: Array[float] = []
var body_nodes: Array[Node2D] = []

# Tracks the player's current facing direction, to block reversing into itself
var player_direction := Vector2i(0, -1)

# Called when the node enters the scene tree for the first time.
func _ready():
	 # Initial spawn when the game starts
	spawn_player()
	spawn_food()
	setup_camera()
	print("Game initialized. Grid: %dx%d, Cell size: %d" % [GRID_SIZE, GRID_SIZE, CELL_SIZE])

# Centers the camera on the grid and zooms out to fit the whole grid in view
func setup_camera():
	var world_size := GRID_SIZE * CELL_SIZE
	camera.position = Vector2(world_size / 2.0, world_size / 2.0)
	var viewport_size := get_viewport_rect().size
	var zoom_factor: float = min(viewport_size.x, viewport_size.y) / float(world_size)
	camera.zoom = Vector2(zoom_factor, zoom_factor)

# Returns a random grid coordinate within bounds (0 to 63)
func get_random_grid_position() -> Vector2i:
	return Vector2i(randi_range(0, GRID_SIZE - 1), randi_range(0, GRID_SIZE - 1))
	
# Converts grid coordinates to world space (centers the position in the cell)
func grid_to_world(grid_pos: Vector2i) -> Vector2:
	return Vector2(
		grid_pos.x * CELL_SIZE + CELL_SIZE/2.0,
		grid_pos.y * CELL_SIZE + CELL_SIZE/2.0
	)

# Converts a world/canvas position back into grid coordinates
func world_to_grid(world_pos: Vector2) -> Vector2i:
	return Vector2i(
		floori(world_pos.x / CELL_SIZE),
		floori(world_pos.y / CELL_SIZE)
	)

# Places the player at a random grid position
func spawn_player():
	if $Player.has_node("Sprite2D"):
		$Player/Sprite2D.scale = Vector2(CELL_SIZE/128.0, CELL_SIZE/128.0)
	player_grid_pos = get_random_grid_position()
	player.position = grid_to_world(player_grid_pos)
	print("Player spawned at grid: ", player.position)
	# Default rotation: pointing up (W direction)
	player_direction = Vector2i(0, -1)
	update_player_rotation(player_direction)

	# Reset the body (the head itself isn't stored in body_segments)
	for node in body_nodes:
		node.queue_free()
	body_nodes.clear()
	body_segments = []
	body_rotations = []
	
# Places food at rando grid position
func spawn_food():
	food.position = grid_to_world(get_random_grid_position())
	food_grid_pos = world_to_grid(food.position)

# Creates one visual body segment sprite
func create_segment_node() -> Sprite2D:
	var segment := Sprite2D.new()
	segment.texture = BODY_TEXTURE
	segment.scale = Vector2(CELL_SIZE/128.0, CELL_SIZE/128.0)
	add_child(segment)
	return segment

# Grows body_nodes to match body_segments, then repositions/rotates every segment node
func sync_body_visuals():
	while body_nodes.size() < body_segments.size():
		body_nodes.append(create_segment_node())
	for i in body_segments.size():
		body_nodes[i].position = grid_to_world(body_segments[i])
		body_nodes[i].rotation = body_rotations[i]

func _unhandled_input(event):
	if not event is InputEventKey:
		return
	if game_over:
		return
	# While an RL agent is connected over the network, it owns the controls
	# (see rl_bridge.gd / step() below) — ignore keyboard input so the two
	# control paths can never fight over the same move.
	if rl_bridge and rl_bridge.client_connected:
		return

	var direction := Vector2i.ZERO

	if event.is_action_pressed("ui_up"):
		direction = Vector2i(0,-1)
	elif event.is_action_pressed("ui_down"):
		direction = Vector2i(0,1)
	elif event.is_action_pressed("ui_left"):
		direction = Vector2i(-1,0)
	elif event.is_action_pressed("ui_right"):
		direction = Vector2i(1,0)
	else:
		return

	# Ignore attempts to reverse directly into the player's own trailing direction
	if direction == -player_direction:
		return

	_apply_move(direction)

# Moves the snake one cell in `direction` and applies every game rule that
# follows from that (collision, growth, scoring). This is the single place
# both the human input handler above and the RL step() function funnel
# through, so the rules only exist in one place no matter who is playing.
# Returns whether the move ended the game and whether it landed on food.
func _apply_move(direction: Vector2i) -> Dictionary:
	player_direction = direction

	# Calculate new grid position
	var new_pos := player_grid_pos + direction

	# End the game if the head would leave the grid
	if new_pos.x < 0 or new_pos.x >= GRID_SIZE or new_pos.y < 0 or new_pos.y >= GRID_SIZE:
		trigger_game_over("hit the wall")
		return {"done": true, "ate_food": false}

	# End the game if the head runs into its own body. The tail is excluded when
	# it isn't growing this move, since that cell is vacated as part of the move.
	var will_grow := new_pos == food_grid_pos
	var collision_zone := body_segments
	if not will_grow and body_segments.size() > 0:
		collision_zone = body_segments.slice(0, body_segments.size() - 1)
	if new_pos in collision_zone:
		trigger_game_over("hit itself")
		return {"done": true, "ate_food": false}

	# The old head's position AND facing become the nearest body segment, so each
	# segment's turn is delayed by exactly one move relative to the one ahead of it
	body_segments.push_front(player_grid_pos)
	body_rotations.push_front($Player/Sprite2D.rotation)

	# Update state and visual position
	player_grid_pos = new_pos
	player.position = grid_to_world(player_grid_pos)
	print("Player grid position: ", player_grid_pos)
	update_player_rotation(direction)

	# Grow the body by keeping the tail when the new head lands on food
	if will_grow:
		player_score += 1
		print("player score: ", player_score)
		spawn_food()
	else:
		body_segments.pop_back()
		body_rotations.pop_back()
	sync_body_visuals()

	player_moves += 1
	print("Total player moves: ", player_moves)

	return {"done": false, "ate_food": will_grow}

# --- Reinforcement learning API ----------------------------------------------
# Everything below is called by rl_bridge.gd on behalf of the Python trainer.
# It deliberately mirrors the reset()/step() shape of a Gymnasium environment,
# the standard Python interface for RL environments, so the concepts transfer.

# Rotates a direction vector 90 degrees clockwise (a "turn right" relative to
# whichever way the snake is currently facing). Godot's Y axis points down,
# so e.g. facing up (0,-1) rotated right becomes facing right (1,0).
func _rotate_right(v: Vector2i) -> Vector2i:
	return Vector2i(-v.y, v.x)

# The counter-clockwise counterpart of _rotate_right (a "turn left").
func _rotate_left(v: Vector2i) -> Vector2i:
	return Vector2i(v.y, -v.x)

# Converts a relative RL action into an absolute grid direction.
# 0 = keep going straight, 1 = turn right, 2 = turn left. Using relative
# actions (instead of absolute up/down/left/right) makes "reverse directly
# into yourself" structurally impossible, so the agent never has to learn to
# avoid an action that was never a valid choice in the first place.
func _action_to_direction(action: int) -> Vector2i:
	match action:
		1:
			return _rotate_right(player_direction)
		2:
			return _rotate_left(player_direction)
		_:
			return player_direction

# The environment's "step" function: applies one RL action and reports back
# what happened, in exactly the shape a DQN training loop expects.
func step(action: int) -> Dictionary:
	var direction := _action_to_direction(action)
	var result := _apply_move(direction)
	var done: bool = result["done"]
	var reward := STEP_PENALTY

	if result["ate_food"]:
		reward = FOOD_REWARD
		moves_since_food = 0
	elif done:
		reward = DEATH_REWARD
	else:
		moves_since_food += 1
		# Timeout guard: if the snake wanders for a long time without eating,
		# end the episode as if it had died. The limit scales with the
		# snake's length since a longer snake legitimately needs more moves
		# to safely reach the food.
		var timeout_limit := 100 + 10 * body_segments.size()
		if moves_since_food >= timeout_limit:
			trigger_game_over("timed out without eating")
			reward = DEATH_REWARD
			done = true

	return {
		"state": get_state(),
		"reward": reward,
		"done": done,
		"score": player_score,
		"moves": player_moves,
	}

# Starts a fresh episode and returns the initial state, mirroring
# Gymnasium's Env.reset(). Called by the Python trainer at the start of every
# episode (including the very first one).
func reset_episode() -> Array:
	spawn_player()
	spawn_food()
	player_score = 0
	player_moves = 0
	game_over = false
	moves_since_food = 0
	return get_state()

# Builds the 11-value feature vector the neural network sees. Kept small and
# hand-interpretable on purpose: every value is a single boolean fact about
# the snake's immediate surroundings, so a state vector can be read at a
# glance while debugging (e.g. print(get_state())).
func get_state() -> Array:
	var straight_dir := player_direction
	var right_dir := _rotate_right(player_direction)
	var left_dir := _rotate_left(player_direction)

	return [
		# Would moving this way (relative to current heading) kill the snake?
		1.0 if _is_dangerous(player_grid_pos + straight_dir) else 0.0,
		1.0 if _is_dangerous(player_grid_pos + right_dir) else 0.0,
		1.0 if _is_dangerous(player_grid_pos + left_dir) else 0.0,
		# Which absolute direction is the snake currently facing? (one-hot)
		1.0 if player_direction == Vector2i(0, -1) else 0.0,
		1.0 if player_direction == Vector2i(0, 1) else 0.0,
		1.0 if player_direction == Vector2i(-1, 0) else 0.0,
		1.0 if player_direction == Vector2i(1, 0) else 0.0,
		# Where is the food relative to the head? (independent booleans —
		# food can be e.g. both "up" and "left" at once)
		1.0 if food_grid_pos.y < player_grid_pos.y else 0.0,
		1.0 if food_grid_pos.y > player_grid_pos.y else 0.0,
		1.0 if food_grid_pos.x < player_grid_pos.x else 0.0,
		1.0 if food_grid_pos.x > player_grid_pos.x else 0.0,
	]

# Simplified collision check used only for the state features above: treats
# every current body cell (including the tail) as unsafe. This is a slightly
# more cautious approximation than the exact rule in _apply_move (which frees
# the tail cell on moves that don't grow the snake) — good enough to answer
# "should the agent be wary here?" without duplicating that nuance.
func _is_dangerous(pos: Vector2i) -> bool:
	if pos.x < 0 or pos.x >= GRID_SIZE or pos.y < 0 or pos.y >= GRID_SIZE:
		return true
	return pos in body_segments

# Stops the game and reports the reason and final stats
func trigger_game_over(reason: String) -> void:
	game_over = true
	print("Game over: ", reason, ". Final score: ", player_score, ", moves: ", player_moves)
	
# Rotates the player sprite to face the movement direction
func update_player_rotation(dir: Vector2i):
	# Convert direction vector to radians for rotation  
	var angle := Vector2(dir).angle() 
	# Apply rotation to the child sprite 
	if $Player.has_node("Sprite2D"):
		$Player/Sprite2D.rotation = angle

# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	pass
