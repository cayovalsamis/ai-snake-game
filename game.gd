extends Node2D

const GRID_SIZE := 64
const CELL_SIZE := 16

@onready var player: Node2D = $Player
@onready var food: Node2D = $Food

# Tracks the player's current position in grid coordinates
var player_grid_pos: Vector2i

func _ready():
	spawn_player()
	spawn_food()

# Returns a random grid coordinate within bounds (0 to 63)
func get_random_grid_position() -> Vector2i:
	return Vector2i(randi_range(0, GRID_SIZE - 1), randi_range(0, GRID_SIZE - 1))

# Converts grid coordinates to world space (centers the position in the cell)
func grid_to_world(grid_pos: Vector2i) -> Vector2:
	return Vector2(
		grid_pos.x * CELL_SIZE + CELL_SIZE / 2.0,
		grid_pos.y * CELL_SIZE + CELL_SIZE / 2.0
	)

# Places the player at a random grid position
func spawn_player():
	player_grid_pos = get_random_grid_position()
	player.position = grid_to_world(player_grid_pos)
	update_player_rotation(Vector2i(0, -1)) # Default facing up

# Places food at a random grid position
func spawn_food():
	food.position = grid_to_world(get_random_grid_position())

# Handles discrete input events. Only triggers on the initial key press.
func _unhandled_input(event):
	# Godot passes raw InputEventKey objects here, not InputEventAction
	if not event is InputEventKey:
		return
	# Ignore key releases to prevent double-movement or sliding
	if not event.pressed:
		return
		
	var direction := Vector2i.ZERO
	
	# Check against Godot's standard UI actions (ensure these are mapped in Project Settings!)
	if event.is_action_pressed("ui_up"):
		direction = Vector2i(0, -1)
	elif event.is_action_pressed("ui_down"):
		direction = Vector2i(0, 1)
	elif event.is_action_pressed("ui_left"):
		direction = Vector2i(-1, 0)
	elif event.is_action_pressed("ui_right"):
		direction = Vector2i(1, 0)
	else:
		return # Ignore keys that aren't mapped to movement
		
	# Calculate new grid position
	var new_pos := player_grid_pos + direction
	
	# Clamp to keep player within the 64x64 grid boundaries
	new_pos.x = clamp(new_pos.x, 0, GRID_SIZE - 1)
	new_pos.y = clamp(new_pos.y, 0, GRID_SIZE - 1)
	
	# Update state and visual position
	player_grid_pos = new_pos
	player.position = grid_to_world(player_grid_pos)
	update_player_rotation(direction)

# Rotates the player sprite to face the movement direction
func update_player_rotation(dir: Vector2i):
	var angle := Vector2(dir).angle()
	if $Player.has_node("TextureRect"):
		$Player/TextureRect.rotation = angle
