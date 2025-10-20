import pygame
import math
import random
import json
import numpy as np
from typing import List, Tuple, Optional
import os

# Initialize Pygame
pygame.init()

# Constants
SCREEN_WIDTH = 650
SCREEN_HEIGHT = 600
CAR_CANVAS_WIDTH = 200
NETWORK_CANVAS_WIDTH = 350
BUTTON_WIDTH = 80
BUTTON_HEIGHT = 50
FPS = 60

# Updated Colors with a modern palette
BG_COLOR = (40, 44, 52)  # Dark slate background
ROAD_COLOR = (80, 80, 80)  # Softer road gray
LANE_COLOR = (200, 200, 200)  # Light gray lanes
BORDER_COLOR = (255, 215, 0)  # Gold borders
CAR_COLOR = (0, 120, 255)  # Vibrant blue for AI car
DAMAGED_COLOR = (100, 100, 100)  # Gray for damaged cars
SENSOR_COLOR = (255, 255, 0)  # Yellow for sensors (original)
SENSOR_HIT_COLOR = (0, 0, 0)  # Black for sensor hit segments (original)
BUTTON_BG = (52, 152, 219)  # Modern blue button
BUTTON_HOVER = (116, 179, 255)  # Lighter blue hover
BUTTON_TEXT = (255, 255, 255)  # White button text
NETWORK_BG = (30, 50, 30)  # Dark gray-green for network background
TEXT_COLOR = (220, 220, 220)  # Soft white for text
NETWORK_NODE_ACTIVE = (0, 255, 0)  # Bright green for active nodes
NETWORK_NODE_INACTIVE = (100, 0, 100)  # Dark magenta for inactive nodes
NETWORK_LINE_POSITIVE = (0, 150, 0)  # Green for positive weights
NETWORK_LINE_NEGATIVE = (150, 0, 150)  # Magenta for negative weights
NETWORK_BIAS_COLOR = (0, 200, 200)  # Cyan for biases
NETWORK_NODE_BORDER = (150, 200, 150)  # Pale green for node borders

# Font initialization
FONT = pygame.font.Font(None, 25) # Modern font size for buttons and text
TITLE_FONT = pygame.font.Font(None, 48)  # Larger font for title

def lerp(a, b, t):
    """Linear interpolation"""
    return a + (b - a) * t

def get_intersection(A, B, C, D):
    """Get intersection point between two line segments"""
    t_top = (D['x'] - C['x']) * (A['y'] - C['y']) - (D['y'] - C['y']) * (A['x'] - C['x'])
    u_top = (C['y'] - A['y']) * (A['x'] - B['x']) - (C['x'] - A['x']) * (A['y'] - B['y'])
    bottom = (D['y'] - C['y']) * (B['x'] - A['x']) - (D['x'] - C['x']) * (B['y'] - A['y'])
    
    if bottom != 0:
        t = t_top / bottom
        u = u_top / bottom
        if 0 <= t <= 1 and 0 <= u <= 1:
            return {
                'x': lerp(A['x'], B['x'], t),
                'y': lerp(A['y'], B['y'], t),
                'offset': t
            }
    return None

def polys_intersect(poly1, poly2):
    """Check if two polygons intersect"""
    for i in range(len(poly1)):
        for j in range(len(poly2)):
            touch = get_intersection(
                poly1[i],
                poly1[(i + 1) % len(poly1)],
                poly2[j],
                poly2[(j + 1) % len(poly2)]
            )
            if touch:
                return True
    return False

def get_rgba(value):
    """Convert neural network value to color with green/magenta palette"""
    alpha = abs(value)
    r, g, b = NETWORK_LINE_POSITIVE if value > 0 else NETWORK_LINE_NEGATIVE
    return (r, g, b, int(alpha * 255))

def get_random_color():
    """Generate vibrant random color for traffic cars"""
    hue = random.random() * 360
    h = hue / 360
    s = 0.8  # High saturation for vibrancy
    l = 0.5  # Medium lightness
    
    def hue_to_rgb(p, q, t):
        if t < 0: t += 1
        if t > 1: t -= 1
        if t < 1/6: return p + (q - p) * 6 * t
        if t < 1/2: return q
        if t < 2/3: return p + (q - p) * (2/3 - t) * 6
        return p
    
    q = l + s - l * s if l < 0.5 else l + s * (1 - l * s)
    p = 2 * l - q
    r = hue_to_rgb(p, q, h + 1/3)
    g = hue_to_rgb(p, q, h)
    b = hue_to_rgb(p, q, h - 1/3)
    
    return (int(r * 255), int(g * 255), int(b * 255))

class Level:
    """Neural network level"""
    def __init__(self, input_count, output_count):
        self.inputs = [0] * input_count
        self.outputs = [0] * output_count
        self.biases = [random.random() * 2 - 1 for _ in range(output_count)]
        self.weights = [[random.random() * 2 - 1 for _ in range(output_count)] 
                       for _ in range(input_count)]
    
    @staticmethod
    def feed_forward(given_inputs, level):
        """Feed forward through the level"""
        for i in range(len(level.inputs)):
            level.inputs[i] = given_inputs[i]
        
        for i in range(len(level.outputs)):
            sum_val = 0
            for j in range(len(level.inputs)):
                sum_val += level.inputs[j] * level.weights[j][i]
            
            level.outputs[i] = 1 if sum_val > level.biases[i] else 0
        
        return level.outputs

class NeuralNetwork:
    """Neural network for car brain"""
    def __init__(self, neuron_counts):
        self.levels = []
        for i in range(len(neuron_counts) - 1):
            self.levels.append(Level(neuron_counts[i], neuron_counts[i + 1]))
    
    @staticmethod
    def feed_forward(given_inputs, network):
        """Feed forward through the entire network"""
        outputs = Level.feed_forward(given_inputs, network.levels[0])
        for i in range(1, len(network.levels)):
            outputs = Level.feed_forward(outputs, network.levels[i])
        return outputs
    
    @staticmethod
    def mutate(network, amount=1):
        """Mutate network weights and biases"""
        for level in network.levels:
            for i in range(len(level.biases)):
                level.biases[i] = lerp(level.biases[i], random.random() * 2 - 1, amount)
            
            for i in range(len(level.weights)):
                for j in range(len(level.weights[i])):
                    level.weights[i][j] = lerp(
                        level.weights[i][j], 
                        random.random() * 2 - 1, 
                        amount
                    )

class Controls:
    """Car controls"""
    def __init__(self, control_type):
        self.forward = False
        self.left = False
        self.right = False
        self.reverse = False
        self.type = control_type
        
        if control_type == "DUMMY":
            self.forward = True

class Sensor:
    """Car sensor for detecting obstacles"""
    def __init__(self, car):
        self.car = car
        self.ray_count = 5
        self.ray_length = 150
        self.ray_spread = math.pi / 2
        self.rays = []
        self.readings = []
    
    def update(self, road_borders, traffic):
        """Update sensor readings"""
        self._cast_rays()
        self.readings = []
        for ray in self.rays:
            self.readings.append(self._get_reading(ray, road_borders, traffic))
    
    def _get_reading(self, ray, road_borders, traffic):
        """Get sensor reading for a single ray"""
        touches = []
        
        for border in road_borders:
            touch = get_intersection(ray[0], ray[1], border[0], border[1])
            if touch:
                touches.append(touch)
        
        for car in traffic:
            poly = car.polygon
            for j in range(len(poly)):
                value = get_intersection(
                    ray[0], ray[1],
                    poly[j], poly[(j + 1) % len(poly)]
                )
                if value:
                    touches.append(value)
        
        if len(touches) == 0:
            return None
        else:
            offsets = [e['offset'] for e in touches]
            min_offset = min(offsets)
            return next(e for e in touches if e['offset'] == min_offset)
    
    def _cast_rays(self):
        """Cast sensor rays"""
        self.rays = []
        for i in range(self.ray_count):
            ray_angle = lerp(
                self.ray_spread / 2,
                -self.ray_spread / 2,
                0.5 if self.ray_count == 1 else i / (self.ray_count - 1)
            ) + self.car.angle
            
            start = {'x': self.car.x, 'y': self.car.y}
            end = {
                'x': self.car.x - math.sin(ray_angle) * self.ray_length,
                'y': self.car.y - math.cos(ray_angle) * self.ray_length
            }
            self.rays.append([start, end])
    
    def draw(self, screen, offset_y):
        """Draw sensor rays (original style)"""
        if not self.rays: # Skip drawing if rays are not initialized
            return
        for i in range(self.ray_count):
            end = self.rays[i][1]
            if self.readings[i]:
                end = self.readings[i]
            
            pygame.draw.line(screen, SENSOR_COLOR,
                           (self.rays[i][0]['x'], self.rays[i][0]['y'] + offset_y),
                           (end['x'], end['y'] + offset_y), 2)
            pygame.draw.line(screen, SENSOR_HIT_COLOR,
                           (self.rays[i][1]['x'], self.rays[i][1]['y'] + offset_y),
                           (end['x'], end['y'] + offset_y), 2)

class Road:
    """Road class"""
    def __init__(self, x, width, lane_count=3):
        self.x = x
        self.width = width
        self.lane_count = lane_count
        
        self.left = x - width / 2
        self.right = x + width / 2
        
        infinity = 1000000
        self.top = -infinity
        self.bottom = infinity
        
        top_left = {'x': self.left, 'y': self.top}
        top_right = {'x': self.right, 'y': self.top}
        bottom_left = {'x': self.left, 'y': self.bottom}
        bottom_right = {'x': self.right, 'y': self.bottom}
        
        self.borders = [
            [top_left, bottom_left],
            [top_right, bottom_right]
        ]
    
    def get_lane_center(self, lane_index):
        """Get center x position of a lane"""
        lane_width = self.width / self.lane_count
        return self.left + lane_width / 2 + min(lane_index, self.lane_count - 1) * lane_width
    
    def draw(self, screen, offset_y):
        """Draw road with enhanced visuals"""
        # Draw road background
        pygame.draw.rect(screen, ROAD_COLOR,
                        (self.left, self.top + offset_y,
                         self.width, self.bottom - self.top))
        
        # Draw dashed lane lines
        for i in range(1, self.lane_count):
            x = lerp(self.left, self.right, i / self.lane_count)
            dash_length = 20
            gap_length = 20
            y = self.top + offset_y
            while y < self.bottom + offset_y:
                pygame.draw.line(screen, LANE_COLOR, (x, y),
                               (x, min(y + dash_length, self.bottom + offset_y)), 4)
                y += dash_length + gap_length
        
        # Draw road borders
        for border in self.borders:
            pygame.draw.line(screen, BORDER_COLOR,
                           (border[0]['x'], border[0]['y'] + offset_y),
                           (border[1]['x'], border[1]['y'] + offset_y), 6)

class Car:
    """Car class"""
    def __init__(self, x, y, width, height, control_type, max_speed=5, color=CAR_COLOR):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        
        self.speed = 0
        self.acceleration = 0.4
        self.max_speed = max_speed
        self.friction = 0.05
        self.angle = 0
        self.damaged = False
        
        self.use_brain = control_type == "AI"
        
        self.sensor = None
        self.brain = None
        if control_type != "DUMMY":
            self.sensor = Sensor(self)
            self.brain = NeuralNetwork([self.sensor.ray_count, 6, 4])
        
        self.controls = Controls(control_type)
        self.color = color
        self.polygon = []
    
    def update(self, road_borders, traffic):
        """Update car state"""
        was_damaged = self.damaged
        if not self.damaged:
            self._move()
            self.polygon = self._create_polygon()
            self.damaged = self._assess_damage(road_borders, traffic)
        
        if self.sensor:
            self.sensor.update(road_borders, traffic)
            offsets = [0 if s is None else 1 - s['offset'] for s in self.sensor.readings]
            outputs = NeuralNetwork.feed_forward(offsets, self.brain)
            
            if self.use_brain:
                self.controls.forward = outputs[0] == 1
                self.controls.left = outputs[1] == 1
                self.controls.right = outputs[2] == 1
                self.controls.reverse = outputs[3] == 1
        
        return not was_damaged and self.damaged
    
    def _assess_damage(self, road_borders, traffic):
        """Check if car is damaged"""
        for border in road_borders:
            if polys_intersect(self.polygon, [border[0], border[1]]):
                return True
        
        for car in traffic:
            if polys_intersect(self.polygon, car.polygon):
                return True
        
        return False
    
    def _create_polygon(self):
        """Create car polygon for collision detection"""
        points = []
        rad = math.hypot(self.width, self.height) / 2
        alpha = math.atan2(self.width, self.height)
        
        points.append({
            'x': self.x - math.sin(self.angle - alpha) * rad,
            'y': self.y - math.cos(self.angle - alpha) * rad
        })
        points.append({
            'x': self.x - math.sin(self.angle + alpha) * rad,
            'y': self.y - math.cos(self.angle + alpha) * rad
        })
        points.append({
            'x': self.x - math.sin(math.pi + self.angle - alpha) * rad,
            'y': self.y - math.cos(math.pi + self.angle - alpha) * rad
        })
        points.append({
            'x': self.x - math.sin(math.pi + self.angle + alpha) * rad,
            'y': self.y - math.cos(math.pi + self.angle + alpha) * rad
        })
        
        return points
    
    def _move(self):
        """Move car based on controls"""
        if self.controls.forward:
            self.speed += self.acceleration
        if self.controls.reverse:
            self.speed -= self.acceleration
        
        if self.speed > self.max_speed:
            self.speed = self.max_speed
        if self.speed < -self.max_speed / 2:
            self.speed = -self.max_speed / 2
        
        if self.speed > 0:
            self.speed -= self.friction
        if self.speed < 0:
            self.speed += self.friction
        if abs(self.speed) < self.friction:
            self.speed = 0
        
        if self.speed != 0:
            flip = 1 if self.speed > 0 else -1
            if self.controls.left:
                self.angle += 0.03 * flip
            if self.controls.right:
                self.angle -= 0.03 * flip
        
        self.x -= math.sin(self.angle) * self.speed
        self.y -= math.cos(self.angle) * self.speed
    
    def draw(self, screen, offset_y, draw_sensor=False):
        """Draw car with enhanced visuals"""
        if self.sensor and draw_sensor:
            self.sensor.draw(screen, offset_y)
        
        if len(self.polygon) > 0:
            points = [(p['x'], p['y'] + offset_y) for p in self.polygon]
            
            if self.damaged:
                color = DAMAGED_COLOR
            else:
                color = self.color
            
            # Draw car with slight gradient effect
            pygame.draw.polygon(screen, color, points)
            pygame.draw.polygon(screen, (color[0]//2, color[1]//2, color[2]//2), points, 2)

class Button:
    """Button class for UI with modern design"""
    def __init__(self, x, y, width, height, text, font_size=32):
        self.rect = pygame.Rect(x, y, width, height)
        self._text = text
        self.font = FONT
        self.hovered = False
    
    @property
    def text(self):
        return self._text
    
    @text.setter
    def text(self, value):
        self._text = value
    
    def draw(self, screen):
        """Draw button with shadow and hover effect"""
        # Draw shadow
        shadow_rect = self.rect.move(3, 3)
        pygame.draw.rect(screen, (20, 20, 20), shadow_rect, border_radius=10)
        
        # Draw button
        color = BUTTON_HOVER if self.hovered else BUTTON_BG
        pygame.draw.rect(screen, color, self.rect, border_radius=10)
        pygame.draw.rect(screen, BUTTON_TEXT, self.rect, 2, border_radius=10)
        
        text_surface = self.font.render(self.text, True, BUTTON_TEXT)
        text_rect = text_surface.get_rect(center=self.rect.center)
        screen.blit(text_surface, text_rect)
    
    def handle_event(self, event):
        """Handle mouse events"""
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if self.rect.collidepoint(event.pos):
                return True
        return False

class Visualizer:
    """Visualize neural network with green/magenta palette"""
    @staticmethod
    def draw_network(screen, network):
        margin = 40
        left = margin
        top = margin
        width = screen.get_width() - margin * 2
        height = screen.get_height() - margin * 2
        
        level_height = height / len(network.levels)
        
        for i in range(len(network.levels) - 1, -1, -1):
            level_top = top + lerp(
                height - level_height, 0,
                0.5 if len(network.levels) == 1 else i / (len(network.levels) - 1)
            )
            
            output_labels = ['Up', 'Left', 'Right', 'Down'] if i == len(network.levels) - 1 else []
            Visualizer.draw_level(screen, network.levels[i], left, level_top, 
                                width, level_height, output_labels)
    
    @staticmethod
    def draw_level(screen, level, left, top, width, height, output_labels):
        right = left + width
        bottom = top + height
        
        # Draw connections
        for i in range(len(level.inputs)):
            for j in range(len(level.outputs)):
                x1 = Visualizer._get_node_x(level.inputs, i, left, right)
                x2 = Visualizer._get_node_x(level.outputs, j, left, right)
                
                color = get_rgba(level.weights[i][j])
                pygame.draw.line(screen, color, (x1, bottom), (x2, top), 3)
        
        # Draw input nodes
        node_radius = 20
        for i in range(len(level.inputs)):
            x = Visualizer._get_node_x(level.inputs, i, left, right)
            pygame.draw.circle(screen, NETWORK_NODE_BORDER, (int(x), int(bottom)), node_radius)
            color = NETWORK_NODE_ACTIVE if level.inputs[i] > 0 else NETWORK_NODE_INACTIVE
            pygame.draw.circle(screen, color, (int(x), int(bottom)), int(node_radius * 0.7))
        
        # Draw output nodes
        for i in range(len(level.outputs)):
            x = Visualizer._get_node_x(level.outputs, i, left, right)
            pygame.draw.circle(screen, NETWORK_NODE_BORDER, (int(x), int(top)), node_radius)
            color = NETWORK_NODE_ACTIVE if level.outputs[i] > 0 else NETWORK_NODE_INACTIVE
            pygame.draw.circle(screen, color, (int(x), int(top)), int(node_radius * 0.7))
            
            pygame.draw.circle(screen, NETWORK_BIAS_COLOR, (int(x), int(top)), 
                             int(node_radius * 0.9), 3)
            
            if i < len(output_labels):
                font = FONT
                text = font.render(output_labels[i], True, TEXT_COLOR)
                text_rect = text.get_rect(center=(int(x), int(top + node_radius + 15)))
                screen.blit(text, text_rect)
    
    @staticmethod
    def _get_node_x(nodes, index, left, right):
        return lerp(left, right, 
                   0.5 if len(nodes) == 1 else index / (len(nodes) - 1))

def save_brain(car):
    """Save best brain to file"""
    if car.brain:
        brain_data = {
            'levels': []
        }
        for level in car.brain.levels:
            brain_data['levels'].append({
                'biases': level.biases,
                'weights': level.weights
            })
        
        with open('best_brain.json', 'w') as f:
            json.dump(brain_data, f)
        return True
    return False

def load_brain():
    """Load brain from file"""
    try:
        with open('best_brain.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

def discard_brain():
    """Delete saved brain"""
    try:
        os.remove('best_brain.json')
        return True
    except FileNotFoundError:
        return False

def generate_cars(n, road, single_car_mode=False):
    """Generate AI cars"""
    cars = []
    brain_data = load_brain()
    
    if single_car_mode and brain_data:
        car = Car(road.get_lane_center(1), 100, 30, 50, "AI")
        for j, level in enumerate(car.brain.levels):
            level.biases = brain_data['levels'][j]['biases'][:]
            level.weights = [w[:] for w in brain_data['levels'][j]['weights']]
        cars.append(car)
    else:
        for i in range(n):
            car = Car(road.get_lane_center(1), 100, 30, 50, "AI")
            if brain_data:
                for j, level in enumerate(car.brain.levels):
                    level.biases = brain_data['levels'][j]['biases'][:]
                    level.weights = [w[:] for w in brain_data['levels'][j]['weights']]
                if i != 0:
                    NeuralNetwork.mutate(car.brain, 0.1)
            cars.append(car)
    return cars

def generate_traffic(road):
    """Generate traffic cars"""
    return [
        Car(road.get_lane_center(1), -100, 30, 50, "DUMMY", 2, get_random_color()),
        Car(road.get_lane_center(0), -300, 30, 50, "DUMMY", 2, get_random_color()),
        Car(road.get_lane_center(2), -300, 30, 50, "DUMMY", 2, get_random_color()),
        Car(road.get_lane_center(0), -500, 30, 50, "DUMMY", 2, get_random_color()),
        Car(road.get_lane_center(1), -500, 30, 50, "DUMMY", 2, get_random_color()),
        Car(road.get_lane_center(1), -700, 30, 50, "DUMMY", 2, get_random_color()),
        Car(road.get_lane_center(2), -700, 30, 50, "DUMMY", 2, get_random_color()),
    ]

def main():
    """Main game loop with enhanced visuals"""
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Self-Driving Car Simulation")
    clock = pygame.time.Clock()
    
    # Create buttons with adjusted position to prevent cropping
    button_x = CAR_CANVAS_WIDTH + NETWORK_CANVAS_WIDTH + 10
    button_y_start = 120
    save_button = Button(button_x, button_y_start, BUTTON_WIDTH, BUTTON_HEIGHT, "Save")
    discard_button = Button(button_x, button_y_start + 70, BUTTON_WIDTH, BUTTON_HEIGHT, "Discard")
    restart_button = Button(button_x, button_y_start + 140, BUTTON_WIDTH, BUTTON_HEIGHT, "Restart")
    single_button = Button(button_x, button_y_start + 210, BUTTON_WIDTH, BUTTON_HEIGHT, "Single")
    
    # Initialize game state
    single_car_mode = False
    def init_game(single_mode=False):
        nonlocal single_car_mode, single_button
        single_car_mode = single_mode
        single_button.text = "Multi" if single_car_mode else "Single"
        road = Road(CAR_CANVAS_WIDTH / 2, CAR_CANVAS_WIDTH * 0.9)
        N = 1 if single_mode else 1000
        cars = generate_cars(N, road, single_mode)
        best_car = cars[0]
        traffic = generate_traffic(road)
        return road, cars, best_car, traffic
    
    road, cars, best_car, traffic = init_game()
    previous_best_car_id = id(best_car)
    
    running = True
    message = ""
    message_time = 0
    
    while running:
        current_time = pygame.time.get_ticks()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                save_brain(best_car)
                running = False
            
            if save_button.handle_event(event):
                if save_brain(best_car):
                    message = "Brain Saved!"
                    message_time = current_time
            
            if discard_button.handle_event(event):
                if discard_brain():
                    message = "Brain Discarded!"
                else:
                    message = "No Brain to Discard!"
                message_time = current_time
            
            if restart_button.handle_event(event):
                road, cars, best_car, traffic = init_game(single_car_mode)
                previous_best_car_id = id(best_car)
                message = "Restarted!"
                message_time = current_time
            
            if single_button.handle_event(event):
                single_car_mode = not single_car_mode
                single_button.text = "Multi" if single_car_mode else "Single"
                road, cars, best_car, traffic = init_game(single_car_mode)
                previous_best_car_id = id(best_car)
                message = "Single Car Mode!" if single_car_mode else "Multi Car Mode!"
                message_time = current_time
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    if save_brain(best_car):
                        message = "Brain Saved!"
                        message_time = current_time
                elif event.key == pygame.K_d:
                    if discard_brain():
                        message = "Brain Discarded!"
                    else:
                        message = "No Brain to Discard!"
                        message_time = current_time
                elif event.key == pygame.K_r:
                    road, cars, best_car, traffic = init_game(single_car_mode)
                    previous_best_car_id = id(best_car)
                    message = "Restarted!"
                    message_time = current_time
                elif event.key == pygame.K_t:
                    single_car_mode = not single_car_mode
                    single_button.text = "Multi" if single_car_mode else "Single"
                    road, cars, best_car, traffic = init_game(single_car_mode)
                    previous_best_car_id = id(best_car)
                    message = "Single Car Mode!" if single_car_mode else "Multi Car Mode!"
                    message_time = current_time
        
        for car in traffic:
            car.update(road.borders, [])
        
        for car in cars:
            if car.update(road.borders, traffic) and car == best_car:
                save_brain(best_car)
                message = "Best Car Crashed! Brain Saved!"
                message_time = current_time
        
        non_damaged_cars = [car for car in cars if not car.damaged]
        if non_damaged_cars:
            best_car = min(non_damaged_cars, key=lambda c: c.y)
        else:
            message = "All Cars Crashed!"
            message_time = current_time
        
        if id(best_car) != previous_best_car_id:
            previous_best_car_id = id(best_car)
            message = "New Best Car Selected!"
            message_time = current_time
        
        offset_y = -best_car.y + SCREEN_HEIGHT * 0.7
        
        # Draw background
        screen.fill(BG_COLOR)
        
        # Draw title
        title = TITLE_FONT.render("Self-Driving Car", True, TEXT_COLOR)
        title_rect = title.get_rect(center=(CAR_CANVAS_WIDTH + NETWORK_CANVAS_WIDTH // 2, 50))
        screen.blit(title, title_rect)
        
        # Draw car canvas
        car_surface = pygame.Surface((CAR_CANVAS_WIDTH, SCREEN_HEIGHT))
        car_surface.fill(ROAD_COLOR)
        road.draw(car_surface, offset_y)
        for car in traffic:
            car.draw(car_surface, offset_y)
        
        for car in cars:
            car.draw(car_surface, offset_y, single_car_mode)
        
        best_car.draw(car_surface, offset_y, True)
        
        # Draw network canvas
        network_surface = pygame.Surface((NETWORK_CANVAS_WIDTH, SCREEN_HEIGHT))
        network_surface.fill(NETWORK_BG)
        Visualizer.draw_network(network_surface, best_car.brain)
        
        # Blit surfaces
        screen.blit(car_surface, (0, 0))
        screen.blit(network_surface, (CAR_CANVAS_WIDTH, 0))
        
        # Draw buttons
        save_button.draw(screen)
        discard_button.draw(screen)
        restart_button.draw(screen)
        single_button.draw(screen)
        
        # Draw message with modern styling
        if current_time - message_time < 2000:
            text = FONT.render(message, True, TEXT_COLOR)
            text_rect = text.get_rect(center=(CAR_CANVAS_WIDTH + NETWORK_CANVAS_WIDTH // 2, 300))
            padding = 15
            bg_rect = text_rect.inflate(padding * 2, padding * 2)
            pygame.draw.rect(screen, (20, 20, 20, 200), bg_rect, border_radius=10)
            pygame.draw.rect(screen, TEXT_COLOR, bg_rect, 2, border_radius=10)
            screen.blit(text, text_rect)
        
        pygame.display.flip()
        clock.tick(FPS)
    
    pygame.quit()

if __name__ == "__main__":
    main()