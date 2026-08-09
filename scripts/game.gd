extends Node2D

# Grid configuration                                                                                                                                        
const GRID_SIZE := 32
const CELL_SIZE := 32
const BODY_TEXTURE := preload("res://images/rectangle.png")

# References to scene nodes
@onready var player: Node2D = $Player
@onready var food: Node2D = $Food
@onready var camera: Camera2D = $Camera2D

# Tracks the player's current position in grid coordinates
var player_grid_pos: Vector2i
var food_grid_pos: Vector2i
var player_score: int
var player_moves: int
var game_over := false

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

	player_direction = direction

	# Calculate new grid position
	var new_pos := player_grid_pos + direction

	# End the game if the head would leave the grid
	if new_pos.x < 0 or new_pos.x >= GRID_SIZE or new_pos.y < 0 or new_pos.y >= GRID_SIZE:
		trigger_game_over("hit the wall")
		return

	# End the game if the head runs into its own body. The tail is excluded when
	# it isn't growing this move, since that cell is vacated as part of the move.
	var will_grow := new_pos == food_grid_pos
	var collision_zone := body_segments
	if not will_grow and body_segments.size() > 0:
		collision_zone = body_segments.slice(0, body_segments.size() - 1)
	if new_pos in collision_zone:
		trigger_game_over("hit itself")
		return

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
